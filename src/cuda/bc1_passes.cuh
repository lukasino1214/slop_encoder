#pragma once

// The passes of the colour encoder on CUDA: src/bc1_kernel.hpp, with the same bytes. For BC1 (bc1_cuda.cu) and for the colour
// half of BC2 and BC3 (bc23_cuda.cu); Kind says which.
//
// Where the CPU has one block per SIMD lane, a kernel has one block per thread. The stages of the slower tiers run as
// passes, each over a list of just the blocks that need it, which the pass before has written:
//
//   front              every block: Realtime, Fast, the first part of Balanced. The only pass of Realtime and Fast.
//   near scan, refine  Balanced's cluster fit near the best solution: the best split, then that split refined.
//   high scan, refine  High's cluster fit over every split.
//   production scan    the scans of both rounds, and the one for 3 colours, which only depend on the block's pixels;
//                      then candidates refines the splits they found, one per thread, and climb takes the best of a
//                      block's solutions and climbs from it.
//
// The pass after which a block is done stores it. The lists' lengths stay on the device: a pass is launched for as many
// blocks as there could be, and threads past the end of the list return at once, so nothing waits for the host. The
// order of the lists varies from run to run; a block's bytes do not depend on it.

#include "bc1_block.cuh"
#include "bc1_scan.cuh"
#include "common.cuh"

#include <cmath>
#include <type_traits>

namespace slop::detail::bc1::gpu {
    using namespace slop::detail::gpu;

    // ---- Lists of blocks between the passes ----

    enum List : u32 { list_near4, list_near3, list_high, list_production, list_candidates, list_count };
    struct Header {
        u32 count[list_count];  // the lists' lengths
        u32 next[list_count];   // where the scans that share a list out go on
    };

    // The working memory. A block is named by its number in the run.
    struct Work {
        Header* header;
        u32 capacity;          // of near_list: the blocks of the run
        uint4* state;          // per block: the best solution (save, restore)
        float4* axis;          // per block: the principal axis
        u32* near_list;        // list_near4 from the front, list_near3 from the back (empty for Kind::half)
        u32* found;            // per entry of near_list, then of high_list: the indices of the best split, 0 for none
        float4* along;         // High. Per block: the direction to sort its points along
        u32* high_list;
        u32* production_list;  // Production
        uint2* candidates;     // the splits to refine: block | order << 28 and indices; then the refined ends and indices
        u64* winner;           // per block: the least error << 32 | order << 28 | candidate
    };

    // Production's candidates of a block, in the order the CPU encoder tries them: the first of equals wins.
    constexpr u32 three_color_candidate = 8;  // after those of round 1 and round 2
    static_assert(production_rounds * production_splits == three_color_candidate);
    constexpr auto candidates_per_block(Kind kind) -> u32 { return kind == Kind::half ? three_color_candidate : three_color_candidate + 1; }

    // (The numbers of blocks and candidates have 28 bits above.)
    static_assert(run_blocks * candidates_per_block(Kind::opaque) < (1u << 28));

    SLOP_GPU auto pack_ends(const Solution& s) -> u32 { return pack565(s.q0) | (pack565(s.q1) << 16); }
    SLOP_GPU void unpack_ends(u32 ends, Solution& s) {
        for(u32 k = 0; k < 2; ++k) {
            const u32 v = ends >> (16 * k);
            i32(&q)[3] = k == 0 ? s.q0 : s.q1;
            q[0] = static_cast<i32>((v >> 11) & 31u);
            q[1] = static_cast<i32>((v >> 5) & 63u);
            q[2] = static_cast<i32>(v & 31u);
        }
    }
    SLOP_GPU auto save(const Solution& s) -> uint4 { return make_uint4(pack_ends(s), __float_as_uint(s.error), s.index, static_cast<u32>(s.colors)); }
    SLOP_GPU void restore(const uint4& v, Solution& s) {
        unpack_ends(v.x, s);
        s.error = __uint_as_float(v.y);
        s.index = v.z;
        s.colors = static_cast<i32>(v.w);
    }

    // Block b of the run in the output: 8 bytes, or the second 8 of 16.
    template<Kind K>
    SLOP_GPU void store_colours(u8* out, u32 b, uint2 words) {
        store_block(out, K == Kind::half ? 2 * b + 1 : b, words);
    }

    // ---- The passes ----

    // The front pass. Depth: 0 Realtime, 1 Fast, 2 the slower tiers.
    template<u32 Depth, bool Integer, Kind K>
    SLOP_GPU void front(Block<Integer, K>& block) {
        block.realtime();
        if constexpr(Depth >= 1) {
            if(block.alive()) { block.fast(); }
        }
        if constexpr(Depth >= 2) {
            if(block.alive()) { block.balanced_front(); }
        }
    }
    // Its end for the slower tiers: stores the block if it is done, and lists it if not.
    template<bool Integer, Kind K>
    SLOP_GPU void store_or_list(const Block<Integer, K>& block, const Params& params, const Work& work, u32 b, u8* out) {
        const bool near = block.gated();
        const bool production = params.tier >= Quality::Production && block.alive();
        if(near || production) {
            work.state[b] = save(block.best);
            work.axis[b] = make_float4(block.axis[0], block.axis[1], block.axis[2], 0.0f);
            if(params.tier >= Quality::Production) { work.winner[b] = ~u64{0}; }
        } else {
            store_colours<K>(out, b, block.store());
        }
        if constexpr(K == Kind::half) {
            const u32 at = append(&work.header->count[list_near4], near);
            if(near) { work.near_list[at] = b; }
        } else {
            const bool four = block.best.colors == 4;
            const u32 at4 = append(&work.header->count[list_near4], near && four);
            const u32 at3 = append(&work.header->count[list_near3], near && !four);
            if(near) { work.near_list[four ? at4 : work.capacity - 1 - at3] = b; }
        }
        const u32 at = append(&work.header->count[list_production], production);
        if(production) { work.production_list[at] = b; }
    }

    template<bool Integer, Kind K, u32 Depth>
    __global__ void front_kernel(Source source, Params params, Work work, u8* out) {
        const u32 b = blockIdx.x * blockDim.x + threadIdx.x;
        if(b >= source.blocks) { return; }
        u32 pixels[16];
        load_block(source, b, pixels);
        Block<Integer, K> block{params, pixels};
        front<Depth>(block);
        if constexpr(Depth < 2) {
            store_colours<K>(out, b, block.store());
        } else {
            store_or_list(block, params, work, b, out);
        }
    }

    // Balanced's scan, over the splits near the best solution's clusters. A warp takes 32 blocks whose best solutions have the
    // same number of colours.
    template<Kind K>
    __global__ void near_scan_kernel(Source source, Params params, Work work) {
        __shared__ Pool<1> pool;
        const u32 lane = threadIdx.x & 31u;
        const auto run = [&]<u32 Colors>(std::integral_constant<u32, Colors>) {
            constexpr u32 list = Colors == 4 ? list_near4 : list_near3;
            const u32 count = work.header->count[list];
            for(u32 at = take(&work.header->next[list], 32); at < count; at = take(&work.header->next[list], 32)) {
                const bool on = at + lane < count;
                const u32 entry = on ? at + lane : at;
                const u32 slot = Colors == 4 ? entry : work.capacity - 1 - entry;
                const u32 b = work.near_list[slot];
                Solution best;
                restore(work.state[b], best);
                const float4 axis = work.axis[b];
                f32 along[3] = {axis.x, axis.y, axis.z};
                best_direction(params, best, along);
                u32 pixels[16];
                load_block(source, b, pixels);
                Scan<1> scan{params, pool, lane, pixels};
                (void)scan.sort(along);
                i32 near[3];
                scan.clusters_of(best.index, near);
                u64 found[1];
                scan.template scan<Colors, 1, true>(near, on && best.colors == static_cast<i32>(Colors), found);
                const u32 index = scan.template split_indices<Colors>(found[0]);
                if(on) { work.found[slot] = index; }
                __syncwarp();
            }
        };
        run(std::integral_constant<u32, 4>{});
        if constexpr(K != Kind::half) { run(std::integral_constant<u32, 3>{}); }
    }

    // High's scan, over every split of the points sorted along the best endpoints.
    template<Kind K>
    __global__ void high_scan_kernel(Source source, Params params, Work work) {
        __shared__ Pool<1> pool;
        const u32 lane = threadIdx.x & 31u;
        const u32 count = work.header->count[list_high];
        for(u32 at = take(&work.header->next[list_high], 32); at < count; at = take(&work.header->next[list_high], 32)) {
            const bool on = at + lane < count;
            const u32 slot = on ? at + lane : at;
            const u32 b = work.high_list[slot];
            u32 pixels[16];
            load_block(source, b, pixels);
            Scan<1> scan{params, pool, lane, pixels};
            const float4 along = work.along[b];
            const f32 direction[3] = {along.x, along.y, along.z};
            (void)scan.sort(direction);
            i32 near[3];
            scan.clusters_of(work.state[b].z, near);
            const bool four = K != Kind::transparent || scan.opaque == 0xFFFFu;
            u64 found[1];
            scan.template scan<4, 1, false>(near, on && four, found);
            u32 index = scan.template split_indices<4>(found[0]);
            if constexpr(K == Kind::transparent) {
                scan.template scan<3, 1, false>(near, on && !four, found);
                if(!four) { index = scan.template split_indices<3>(found[0]); }
            }
            if(on) { work.found[slot] = index; }
            __syncwarp();
        }
    }

    // Refines what near_scan_kernel (Near) or high_scan_kernel found. Near also lists the blocks for High.
    template<bool Integer, Kind K, bool Near>
    __global__ void refine_kernel(Source source, Params params, Work work, u8* out) {
        const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
        const bool front = at < work.header->count[Near ? list_near4 : list_high];
        const bool back = Near && K != Kind::half && !front && at < work.capacity && work.capacity - 1 - at < work.header->count[list_near3];
        bool high = false;
        u32 b = 0;
        if(front || back) {
            b = (Near ? work.near_list : work.high_list)[at];
            u32 pixels[16];
            load_block(source, b, pixels);
            Block<Integer, K> block{params, pixels};
            block.load_totals();
            restore(work.state[b], block.best);
            if(const u32 index = work.found[at]; index != 0) {
                if(back) {
                    block.template refine_index_as<3>(index);
                } else {
                    block.refine_index(index);
                }
            }
            high = Near && params.tier >= Quality::High && block.gated();
            if(high || params.tier >= Quality::Production) {
                work.state[b] = save(block.best);
            } else {
                store_colours<K>(out, b, block.store());
            }
            if(high) {
                const float4 axis = work.axis[b];
                f32 along[3] = {axis.x, axis.y, axis.z};
                best_direction(params, block.best, along);
                work.along[b] = make_float4(along[0], along[1], along[2], 0.0f);
            }
        }
        if constexpr(Near) {
            const u32 slot = append(&work.header->count[list_high], high);
            if(high) { work.high_list[slot] = b; }
        }
    }

    // Production's scans: along the principal axis, for 4 colours and for 3, then along the axis of the best split. None of
    // them depends on what becomes of the splits they find, so all are done before the first split is refined.
    // (The launch bounds hold it to 144 registers, so that a processor has room for 14 warps at least.)
    template<Kind K>
    __global__ __launch_bounds__(32, 14) void production_scan_kernel(Source source, Params params, Work work) {
        __shared__ Pool<8> pool;
        const u32 lane = threadIdx.x & 31u;
        const u32 count = work.header->count[list_production];
        for(u32 at = take(&work.header->next[list_production], 32); at < count; at = take(&work.header->next[list_production], 32)) {
            const u32 b = work.production_list[at + lane < count ? at + lane : at];
            const uint4 state = work.state[b];
            const bool on = at + lane < count && !(__uint_as_float(state.y) <= 0.0f);
            const float4 principal = work.axis[b];
            const f32 axis[3] = {principal.x, principal.y, principal.z};
            f32 direction[3] = {principal.x, principal.y, principal.z};
            u32 candidate[candidates_per_block(K)] = {};
            u64 order = 0;
            bool active = on;
            for(u32 round = 0; round < production_rounds; ++round) {
                u32 pixels[16];
                load_block(source, b, pixels);
                Scan<8> scan{params, pool, lane, pixels};
                if(round > 0) {
                    // Another round where it has another order.
                    active = on && candidate[0] != 0;
                    if(active) { split_axis(params, pixels, scan.opaque, candidate[0], scan.opaque == 0xFFFFu ? 4 : 3, axis, direction); }
                    scan.order = order;
                }
                active = scan.sort(direction) && active;
                order = scan.order;
                if(!__any_sync(all_lanes, active)) { break; }
                i32 near[3];
                scan.clusters_of(state.z, near);
                const bool four = K != Kind::transparent || scan.opaque == 0xFFFFu;
                const auto run = [&]<u32 Colors>(std::integral_constant<u32, Colors>, bool mode) {
                    u64 found[production_splits];
                    scan.template scan<Colors, production_splits, false>(near, mode, found);
                    for(u32 k = 0; k < production_splits; ++k) {
                        const u32 index = scan.template split_indices<Colors>(found[k]);
                        if(mode) { candidate[round * production_splits + k] = index; }
                    }
                };
                run(std::integral_constant<u32, 4>{}, active && four);
                if constexpr(K == Kind::transparent) { run(std::integral_constant<u32, 3>{}, active && !four); }
                if constexpr(K != Kind::half) {
                    if(round == 0 && params.allow_three_color) {
                        u64 found[1];
                        scan.template scan<3, 1, false>(near, on && four, found);
                        if(on && four) { candidate[three_color_candidate] = scan.template split_indices<3>(found[0]); }
                    }
                }
                __syncwarp();
            }
            // What round 1 found too gives nothing new.
            u32 wanted = 0;
            for(u32 k = 0; k < candidates_per_block(K); ++k) {
                bool is_new = candidate[k] != 0;
                if(k >= production_splits && k < three_color_candidate) {
                    for(u32 n = 0; n < production_splits; ++n) { is_new = is_new && candidate[k] != candidate[n]; }
                }
                if(is_new) { wanted |= 1u << k; }
            }
            while(__any_sync(all_lanes, wanted != 0)) {
                const bool has = wanted != 0;
                const u32 slot = append(&work.header->count[list_candidates], has);
                if(has) {
                    const u32 k = static_cast<u32>(__ffs(static_cast<int>(wanted)) - 1);
                    wanted &= wanted - 1;
                    work.candidates[slot] = make_uint2(b | (k << 28), candidate[k]);
                }
            }
            __syncwarp();
        }
    }

    // Refines the splits production_scan_kernel found, one per thread.
    template<bool Integer, Kind K>
    __global__ void candidate_kernel(Source source, Params params, Work work) {
        const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
        if(at >= work.header->count[list_candidates]) { return; }
        const uint2 candidate = work.candidates[at];
        const u32 b = candidate.x & 0x0FFFFFFFu;
        const u32 order = candidate.x >> 28;
        u32 pixels[16];
        load_block(source, b, pixels);
        Block<Integer, K> block{params, pixels};
        block.load_totals();
        if(K != Kind::half && order == three_color_candidate) {
            block.template refine_index_as<3>(candidate.y);
        } else {
            block.refine_index(candidate.y);
        }
        if(block.best.error < infinity) {
            work.candidates[at] = make_uint2(pack_ends(block.best), block.best.index);
            atomicMin(&work.winner[b], (static_cast<u64>(__float_as_uint(block.best.error)) << 32) | (order << 28) | at);
        }
    }

    // Takes the best of a block's solutions and climbs from it.
    template<bool Integer, Kind K>
    __global__ void climb_kernel(Source source, Params params, Work work, u8* out) {
        const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
        if(at >= work.header->count[list_production]) { return; }
        const u32 b = work.production_list[at];
        u32 pixels[16];
        load_block(source, b, pixels);
        Block<Integer, K> block{params, pixels};
        restore(work.state[b], block.best);
        const u64 winner = work.winner[b];
        const f32 error = __uint_as_float(static_cast<u32>(winner >> 32));
        if(winner != ~u64{0} && error < block.best.error) {
            const uint2 refined = work.candidates[static_cast<u32>(winner) & 0x0FFFFFFFu];
            const u32 order = (static_cast<u32>(winner) >> 28) & 15u;
            unpack_ends(refined.x, block.best);
            block.best.index = refined.y;
            block.best.error = error;
            block.best.colors = 4;
            if constexpr(K != Kind::half) {
                if(order == three_color_candidate || !block.four) { block.best.colors = 3; }
                if(block.best.colors == 4 && (refined.x & 0xFFFFu) == (refined.x >> 16)) { block.best.colors = block.three ? 3 : 1; }
            }
        }
        block.hill_climb();
        store_colours<K>(out, b, block.store());
    }

    // ---- On the host ----

    // Work's arrays for n blocks: those the front pass writes, and those only the later passes use.
    inline void place_front(Arena& arena, Quality tier, std::size_t n, Work& work) {
        if(tier < Quality::Balanced) { return; }
        arena.place(work.header, 1);
        arena.place(work.state, n);
        arena.place(work.axis, n);
        arena.place(work.near_list, n);
        if(tier >= Quality::Production) {
            arena.place(work.production_list, n);
            arena.place(work.winner, n);
        }
    }
    inline void place_later(Arena& arena, Quality tier, std::size_t n, Kind kind, Work& work) {
        if(tier < Quality::Balanced) { return; }
        arena.place(work.found, n);
        if(tier >= Quality::High) {
            arena.place(work.along, n);
            arena.place(work.high_list, n);
        }
        if(tier >= Quality::Production) { arena.place(work.candidates, n * candidates_per_block(kind)); }
    }

    // The options for the kernels; half: of a colour half, whatever BC1's own options are.
    [[nodiscard]] inline auto make_gpu_params(const EncodeOptions& options, bool half) -> Params {
        Params p{bc1::make_params(make_settings(options), half)};
        if(half) {
            p.allow_three_color = false;
            p.alpha_threshold = 0;
        }
        int exponent = 0;
        (void)std::frexp(std::max({p.w[0], p.w[1], p.w[2]}), &exponent);
        const int unit_exponent = std::max(exponent / 2, -63);  // so that unit is finite
        p.unit = std::ldexp(1.0f, -2 * unit_exponent);
        for(u32 c = 0; c < 3; ++c) {
            p.unit_w[c] = p.w[c] * p.unit;
            p.unit_scale[c] = std::ldexp(p.scale[c], -unit_exponent);
        }
        return p;
    }

    // The passes after the front pass, for Balanced and up.
    template<bool Integer, Kind K>
    void launch_later(const Source& source, const Params& params, const Work& work, u8* out, int processors, cudaStream_t stream) {
        const u32 blocks = source.blocks;
        // One block (or candidate) per thread.
        const dim3 group{thread_group};
        // The scans: warps that take 32 blocks at a time until the list is empty.
        const dim3 warp{32};
        const dim3 warps{std::min((blocks + 31) / 32, warp_slots(processors))};

        const Quality tier = params.tier;
        near_scan_kernel<K><<<warps, warp, 0, stream>>>(source, params, work);
        refine_kernel<Integer, K, true><<<thread_groups(blocks), group, 0, stream>>>(source, params, work, out);
        if(tier == Quality::Balanced) { return; }
        high_scan_kernel<K><<<warps, warp, 0, stream>>>(source, params, work);
        refine_kernel<Integer, K, false><<<thread_groups(blocks), group, 0, stream>>>(source, params, work, out);
        if(tier == Quality::High) { return; }
        production_scan_kernel<K><<<warps, warp, 0, stream>>>(source, params, work);
        candidate_kernel<Integer, K><<<thread_groups(static_cast<std::size_t>(blocks) * candidates_per_block(K)), group, 0, stream>>>(source, params, work);
        climb_kernel<Integer, K><<<thread_groups(blocks), group, 0, stream>>>(source, params, work, out);
    }
}
