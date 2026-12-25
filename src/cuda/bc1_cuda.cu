// The BC1 encoder on CUDA (include/slop/bc1_cuda.hpp): the colour encoder of src/bc1_kernel.hpp, with the same bytes.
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

#include <slop/bc1_cuda.hpp>

#include "bc1_block.cuh"
#include "bc1_scan.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

namespace slop::gpu {
    namespace {
        using namespace detail;
        using namespace bc1::gpu;
        using bc1::KernelParams;

        // ---- Pixels and blocks ----

        // The blocks of one launch: a run of blocks of the surface, in raster order.
        struct Source {
            const u8* pixels;  // from the block row of the first block on
            std::size_t pitch;
            u32 width;
            u32 height;
            u32 columns;    // blocks per block row
            u32 first;      // the column of the first block
            u32 blocks;
            u32 alignment;  // of every pixel row: 16, 4 or 1 bytes
        };

        // Block b of the run, edge-clamped, R in the low byte of each pixel.
        SLOP_GPU void load_block(const Source& s, u32 b, u32 (&out)[16]) {
            const u32 x = (s.first + b) % s.columns * 4;
            const u32 y = (s.first + b) / s.columns * 4;
#pragma unroll
            for(u32 i = 0; i < 4; ++i) {
                const u8* row = s.pixels + static_cast<std::size_t>(min(y + i, s.height - 1)) * s.pitch;
                if(s.alignment == 16 && s.width - x >= 4) {
                    const uint4 v = *reinterpret_cast<const uint4*>(row + static_cast<std::size_t>(x) * 4);
                    out[i * 4] = v.x;
                    out[i * 4 + 1] = v.y;
                    out[i * 4 + 2] = v.z;
                    out[i * 4 + 3] = v.w;
                    continue;
                }
#pragma unroll
                for(u32 c = 0; c < 4; ++c) {
                    const u8* q = row + static_cast<std::size_t>(min(x + c, s.width - 1)) * 4;
                    if(s.alignment >= 4) {
                        out[i * 4 + c] = *reinterpret_cast<const u32*>(q);
                    } else {
                        out[i * 4 + c] = static_cast<u32>(q[0]) | (static_cast<u32>(q[1]) << 8) | (static_cast<u32>(q[2]) << 16) | (static_cast<u32>(q[3]) << 24);
                    }
                }
            }
        }

        SLOP_GPU void store_block(u8* out, u32 b, uint2 words) {
            if((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0) {
                reinterpret_cast<uint2*>(out)[b] = words;
                return;
            }
            for(u32 k = 0; k < 4; ++k) {
                out[static_cast<std::size_t>(b) * 8 + k] = static_cast<u8>(words.x >> (8 * k));
                out[static_cast<std::size_t>(b) * 8 + 4 + k] = static_cast<u8>(words.y >> (8 * k));
            }
        }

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
            u32* near_list;        // list_near4 from the front, list_near3 from the back
            u32* found;            // per entry of near_list, then of high_list: the indices of the best split, 0 for none
            float4* along;         // High. Per block: the direction to sort its points along
            u32* high_list;
            u32* production_list;  // Production
            uint2* candidates;     // the splits to refine: block | order << 28 and indices; then the refined ends and indices
            u64* winner;           // per block: the least error << 32 | order << 28 | candidate
        };

        // Production's candidates of a block, in the order the CPU encoder tries them: the first of equals wins.
        constexpr u32 candidates_per_block = 9;    // round 1, round 2, 3 colours
        constexpr u32 three_color_candidate = 8;
        static_assert(production_rounds * production_splits == three_color_candidate);

        // Larger surfaces are encoded in runs of this many blocks (16 Mpix), which bounds the working memory: 151 MB for
        // Production. (The numbers of blocks and candidates have 28 bits above.)
        constexpr u32 run_blocks = 1u << 20;
        static_assert(run_blocks * candidates_per_block < (1u << 28));

        // Room in a list for the calling lanes that want it, with one atomic per warp.
        SLOP_GPU auto append(u32* count, bool wanted) -> u32 {
            const u32 active = __activemask();
            const u32 mask = __ballot_sync(active, wanted);
            const u32 lane = threadIdx.x & 31u;
            const auto first = static_cast<u32>(__ffs(static_cast<int>(active)) - 1);
            u32 base = 0;
            if(lane == first && mask != 0) { base = atomicAdd(count, __popc(mask)); }
            base = __shfl_sync(active, base, first);
            return base + __popc(mask & ((1u << lane) - 1u));
        }
        // Takes the next `items` entries of a list for the calling warp (all 32 lanes).
        SLOP_GPU auto take(u32* next, u32 items) -> u32 {
            u32 base = 0;
            if((threadIdx.x & 31u) == 0) { base = atomicAdd(next, items); }
            return __shfl_sync(0xFFFFFFFFu, base, 0);
        }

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

        // ---- The passes ----

        // Depth: 0 Realtime, 1 Fast, 2 the slower tiers, which store the blocks that are done and list the others.
        template<bool Integer, bool Alpha, u32 Depth>
        __global__ void front_kernel(Source source, Params params, Work work, u8* out) {
            const u32 b = blockIdx.x * blockDim.x + threadIdx.x;
            if(b >= source.blocks) { return; }
            u32 pixels[16];
            load_block(source, b, pixels);
            Block<Integer, Alpha> block{params, pixels};
            block.realtime();
            if constexpr(Depth >= 1) {
                if(block.alive()) { block.fast(); }
            }
            if constexpr(Depth < 2) {
                store_block(out, b, block.store());
            } else {
                if(block.alive()) { block.balanced_front(); }
                const bool near = block.gated();
                const bool production = params.tier >= Tier::Production && block.alive();
                if(near || production) {
                    work.state[b] = save(block.best);
                    work.axis[b] = make_float4(block.axis[0], block.axis[1], block.axis[2], 0.0f);
                    if(params.tier >= Tier::Production) { work.winner[b] = ~u64{0}; }
                } else {
                    store_block(out, b, block.store());
                }
                const bool four = block.best.colors == 4;
                const u32 at4 = append(&work.header->count[list_near4], near && four);
                const u32 at3 = append(&work.header->count[list_near3], near && !four);
                const u32 at = append(&work.header->count[list_production], production);
                if(near) { work.near_list[four ? at4 : work.capacity - 1 - at3] = b; }
                if(production) { work.production_list[at] = b; }
            }
        }

        // Balanced's scan, over the splits near the best solution's clusters. A warp takes 32 blocks whose best solutions have the
        // same number of colours.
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
            run(std::integral_constant<u32, 3>{});
        }

        // High's scan, over every split of the points sorted along the best endpoints.
        template<bool Alpha>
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
                const bool four = !Alpha || scan.opaque == 0xFFFFu;
                u64 found[1];
                scan.template scan<4, 1, false>(near, on && four, found);
                u32 index = scan.template split_indices<4>(found[0]);
                if constexpr(Alpha) {
                    scan.template scan<3, 1, false>(near, on && !four, found);
                    if(!four) { index = scan.template split_indices<3>(found[0]); }
                }
                if(on) { work.found[slot] = index; }
                __syncwarp();
            }
        }

        // Refines what near_scan_kernel (Near) or high_scan_kernel found. Near also lists the blocks for High.
        template<bool Integer, bool Alpha, bool Near>
        __global__ void refine_kernel(Source source, Params params, Work work, u8* out) {
            const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
            const bool front = at < work.header->count[Near ? list_near4 : list_high];
            const bool back = Near && !front && at < work.capacity && work.capacity - 1 - at < work.header->count[list_near3];
            bool high = false;
            u32 b = 0;
            if(front || back) {
                b = (Near ? work.near_list : work.high_list)[at];
                u32 pixels[16];
                load_block(source, b, pixels);
                Block<Integer, Alpha> block{params, pixels};
                block.load_totals();
                restore(work.state[b], block.best);
                if(const u32 index = work.found[at]; index != 0) {
                    if(back) {
                        block.template refine_index_as<3>(index);
                    } else {
                        block.refine_index(index);
                    }
                }
                high = Near && params.tier >= Tier::High && block.gated();
                if(high || params.tier >= Tier::Production) {
                    work.state[b] = save(block.best);
                } else {
                    store_block(out, b, block.store());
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
        template<bool Alpha>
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
                u32 candidate[candidates_per_block] = {};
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
                    const bool four = !Alpha || scan.opaque == 0xFFFFu;
                    const auto run = [&]<u32 Colors>(std::integral_constant<u32, Colors>, bool mode) {
                        u64 found[production_splits];
                        scan.template scan<Colors, production_splits, false>(near, mode, found);
                        for(u32 k = 0; k < production_splits; ++k) {
                            const u32 index = scan.template split_indices<Colors>(found[k]);
                            if(mode) { candidate[round * production_splits + k] = index; }
                        }
                    };
                    run(std::integral_constant<u32, 4>{}, active && four);
                    if constexpr(Alpha) { run(std::integral_constant<u32, 3>{}, active && !four); }
                    if(round == 0 && params.allow_three_color) {
                        u64 found[1];
                        scan.template scan<3, 1, false>(near, on && four, found);
                        if(on && four) { candidate[three_color_candidate] = scan.template split_indices<3>(found[0]); }
                    }
                    __syncwarp();
                }
                // What round 1 found too gives nothing new.
                u32 wanted = 0;
                for(u32 k = 0; k < candidates_per_block; ++k) {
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
        template<bool Integer, bool Alpha>
        __global__ void candidate_kernel(Source source, Params params, Work work) {
            const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
            if(at >= work.header->count[list_candidates]) { return; }
            const uint2 candidate = work.candidates[at];
            const u32 b = candidate.x & 0x0FFFFFFFu;
            const u32 order = candidate.x >> 28;
            u32 pixels[16];
            load_block(source, b, pixels);
            Block<Integer, Alpha> block{params, pixels};
            block.load_totals();
            if(order == three_color_candidate) {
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
        template<bool Integer, bool Alpha>
        __global__ void climb_kernel(Source source, Params params, Work work, u8* out) {
            const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
            if(at >= work.header->count[list_production]) { return; }
            const u32 b = work.production_list[at];
            u32 pixels[16];
            load_block(source, b, pixels);
            Block<Integer, Alpha> block{params, pixels};
            restore(work.state[b], block.best);
            const u64 winner = work.winner[b];
            const f32 error = __uint_as_float(static_cast<u32>(winner >> 32));
            if(winner != ~u64{0} && error < block.best.error) {
                const uint2 refined = work.candidates[static_cast<u32>(winner) & 0x0FFFFFFFu];
                const u32 order = (static_cast<u32>(winner) >> 28) & 15u;
                unpack_ends(refined.x, block.best);
                block.best.index = refined.y;
                block.best.error = error;
                block.best.colors = order == three_color_candidate || !block.four ? 3 : 4;
                if(block.best.colors == 4 && (refined.x & 0xFFFFu) == (refined.x >> 16)) { block.best.colors = block.three ? 3 : 1; }
            }
            block.hill_climb();
            store_block(out, b, block.store());
        }
    }

    auto available() noexcept -> bool {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    Bc1Encoder::~Bc1Encoder() { release(); }
    Bc1Encoder::Bc1Encoder(Bc1Encoder&& other) noexcept { *this = std::move(other); }
    auto Bc1Encoder::operator=(Bc1Encoder&& other) noexcept -> Bc1Encoder& {
        std::swap(scratch_, other.scratch_);
        std::swap(pixels_, other.pixels_);
        std::swap(blocks_, other.blocks_);
        std::swap(stream_, other.stream_);
        std::swap(processors_, other.processors_);
        std::swap(error_, other.error_);
        return *this;
    }

    void Bc1Encoder::release() noexcept {
        for(Buffer* b : {&scratch_, &pixels_, &blocks_}) {
            if(b->data != nullptr) { (void)cudaFree(b->data); }
            *b = {};
        }
        if(stream_ != nullptr) { (void)cudaStreamDestroy(stream_); }
        stream_ = nullptr;
    }

    auto Bc1Encoder::failed(int error) noexcept -> bool {
        if(error != 0) { error_ = error; }
        return error != 0;
    }

    auto Bc1Encoder::last_error_text() const noexcept -> const char* { return cudaGetErrorString(static_cast<cudaError_t>(error_)); }

    auto Bc1Encoder::grow(Buffer& buffer, std::size_t bytes) noexcept -> bool {
        if(buffer.bytes >= bytes) { return true; }
        if(buffer.data != nullptr) {
            if(failed(cudaDeviceSynchronize()) || failed(cudaFree(buffer.data))) { return false; }
            buffer = {};
        }
        if(failed(cudaMalloc(&buffer.data, bytes))) { return false; }
        buffer.bytes = bytes;
        return true;
    }

    namespace {
        // The scratch memory for n blocks: Work's arrays one after the other from base (null: only the size).
        [[nodiscard]] auto lay_out(Tier tier, std::size_t n, u8* base, Work& work) -> std::size_t {
            std::size_t bytes = 0;
            const auto place = [&]<typename T>(T*& array, Tier from, std::size_t count) {
                if(tier < from) { return; }
                if(base != nullptr) { array = reinterpret_cast<T*>(base + bytes); }
                bytes += (count * sizeof(T) + 255) / 256 * 256;
            };
            place(work.header, Tier::Balanced, 1);
            place(work.state, Tier::Balanced, n);
            place(work.axis, Tier::Balanced, n);
            place(work.near_list, Tier::Balanced, n);
            place(work.found, Tier::Balanced, n);
            place(work.along, Tier::High, n);
            place(work.high_list, Tier::High, n);
            place(work.production_list, Tier::Production, n);
            place(work.candidates, Tier::Production, n * candidates_per_block);
            place(work.winner, Tier::Production, n);
            return bytes;
        }

        // The blocks of a surface, and the longest run of them.
        [[nodiscard]] auto block_count(u32 width, u32 height) -> u64 { return static_cast<u64>(blocks_for(width)) * blocks_for(height); }
        [[nodiscard]] auto run_length(u64 blocks) -> std::size_t { return static_cast<std::size_t>(std::min<u64>(blocks, run_blocks)); }

        // encode()'s copy of the surface on the device: the pitch of its rows, a multiple of 256 bytes, and its size (too large to
        // allocate rather than overflowing).
        [[nodiscard]] auto device_pitch(u32 width) -> std::size_t { return (static_cast<std::size_t>(width) * 4 + 255) / 256 * 256; }
        [[nodiscard]] auto device_bytes(u32 width, u32 height) -> std::size_t {
            constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
            return height > max / device_pitch(width) ? max : device_pitch(width) * height;
        }

        [[nodiscard]] auto make_gpu_params(const EncodeOptions& options) -> Params {
            Params p{bc1::make_params(make_settings(options), false)};
            int exponent = 0;
            (void)std::frexp(std::max({p.w[0], p.w[1], p.w[2]}), &exponent);
            const int half = std::max(exponent / 2, -63);  // so that unit is finite
            p.unit = std::ldexp(1.0f, -2 * half);
            for(u32 c = 0; c < 3; ++c) {
                p.unit_w[c] = p.w[c] * p.unit;
                p.unit_scale[c] = std::ldexp(p.scale[c], -half);
            }
            return p;
        }

        // What slop::encode returns for these arguments, short of encoding.
        [[nodiscard]] auto check(const Surface& surface, std::size_t out_bytes) -> Status {
            if(static_cast<u32>(surface.type) > static_cast<u32>(PixelType::RGBA32_FLOAT)) { return Status::UnsupportedPixelType; }
            const std::size_t row = static_cast<std::size_t>(surface.width) * pixel_bytes(surface.type);
            if(surface.pixels == nullptr || row == 0 || surface.height == 0 || (surface.row_pitch != 0 && surface.row_pitch < row)) { return Status::InvalidSurface; }
            if(!accepts(Format::BC1, surface.type)) { return Status::UnsupportedPixelType; }
            return out_bytes < compressed_size(Format::BC1, surface.width, surface.height) ? Status::OutputTooSmall : Status::Ok;
        }

        template<bool Integer, bool Alpha>
        void launch(const Source& source, const Params& params, const Work& work, u8* out, int processors, cudaStream_t stream) {
            const u32 blocks = source.blocks;
            // One block (or candidate) per thread.
            const dim3 group{128};
            const auto groups = [](std::size_t threads) { return dim3{static_cast<u32>((threads + 127) / 128)}; };
            // The scans: warps that take 32 blocks at a time until the list is empty, as many as the processors have slots for. (How
            // many run at once depends on their registers and shared memory; the others find what is left.)
            constexpr u32 warp_slots = 48;
            const dim3 warp{32};
            const dim3 warps{std::min((blocks + 31) / 32, static_cast<u32>(processors) * warp_slots)};

            const Tier tier = params.tier;
            if(tier == Tier::Realtime) {
                front_kernel<Integer, Alpha, 0><<<groups(blocks), group, 0, stream>>>(source, params, work, out);
                return;
            }
            if(tier == Tier::Fast) {
                front_kernel<Integer, Alpha, 1><<<groups(blocks), group, 0, stream>>>(source, params, work, out);
                return;
            }
            front_kernel<Integer, Alpha, 2><<<groups(blocks), group, 0, stream>>>(source, params, work, out);
            near_scan_kernel<<<warps, warp, 0, stream>>>(source, params, work);
            refine_kernel<Integer, Alpha, true><<<groups(blocks), group, 0, stream>>>(source, params, work, out);
            if(tier == Tier::Balanced) { return; }
            high_scan_kernel<Alpha><<<warps, warp, 0, stream>>>(source, params, work);
            refine_kernel<Integer, Alpha, false><<<groups(blocks), group, 0, stream>>>(source, params, work, out);
            if(tier == Tier::High) { return; }
            production_scan_kernel<Alpha><<<warps, warp, 0, stream>>>(source, params, work);
            candidate_kernel<Integer, Alpha><<<groups(static_cast<std::size_t>(blocks) * candidates_per_block), group, 0, stream>>>(source, params, work);
            climb_kernel<Integer, Alpha><<<groups(blocks), group, 0, stream>>>(source, params, work, out);
        }
    }

    auto Bc1Encoder::reserve(std::uint32_t width, std::uint32_t height, Tier tier, bool host) noexcept -> Status {
        const u64 blocks = block_count(width, height);
        if(blocks == 0) { return Status::Ok; }
        Work work{};
        if(!grow(scratch_, lay_out(tier, run_length(blocks), nullptr, work))) { return Status::GpuError; }
        if(host && (!grow(pixels_, device_bytes(width, height)) || !grow(blocks_, compressed_size(Format::BC1, width, height)))) { return Status::GpuError; }
        return Status::Ok;
    }

    auto Bc1Encoder::encode_device(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status {
        if(const Status s = check(surface, out.size()); s != Status::Ok) { return s; }
        if(processors_ == 0) {
            int device = 0;
            if(failed(cudaGetDevice(&device)) || failed(cudaDeviceGetAttribute(&processors_, cudaDevAttrMultiProcessorCount, device))) { return Status::GpuError; }
        }
        const Params params = make_gpu_params(options);
        const std::size_t pitch = surface.row_pitch != 0 ? surface.row_pitch : static_cast<std::size_t>(surface.width) * 4;
        const std::uintptr_t alignment = reinterpret_cast<std::uintptr_t>(surface.pixels) | pitch;
        const u32 columns = blocks_for(surface.width);
        const u64 blocks = block_count(surface.width, surface.height);
        const std::size_t run = run_length(blocks);
        Work work{};
        if(const std::size_t bytes = lay_out(params.tier, run, nullptr, work); bytes != 0) {
            if(!grow(scratch_, bytes)) { return Status::GpuError; }
            (void)lay_out(params.tier, run, static_cast<u8*>(scratch_.data), work);
        }

        (void)cudaGetLastError();  // only a launch's own error counts below
        for(u64 first = 0; first < blocks; first += run) {
            const auto row = static_cast<u32>(first / columns);
            const Source source{.pixels = static_cast<const u8*>(surface.pixels) + static_cast<std::size_t>(row) * 4 * pitch,
                .pitch = pitch,
                .width = surface.width,
                .height = surface.height - row * 4,
                .columns = columns,
                .first = static_cast<u32>(first % columns),
                .blocks = static_cast<u32>(std::min<u64>(run, blocks - first)),
                .alignment = (alignment & 15u) == 0 ? 16u : ((alignment & 3u) == 0 ? 4u : 1u)};
            u8* dst = out.data() + static_cast<std::size_t>(first) * 8;
            work.capacity = source.blocks;
            if(work.header != nullptr && failed(cudaMemsetAsync(work.header, 0, sizeof(Header), stream))) { return Status::GpuError; }
            const auto start = [&]<bool Integer>(std::bool_constant<Integer>) {
                if(params.alpha_threshold > 0) {
                    launch<Integer, true>(source, params, work, dst, processors_, stream);
                } else {
                    launch<Integer, false>(source, params, work, dst, processors_, stream);
                }
            };
            if(params.integer_weights) {
                start(std::true_type{});
            } else {
                start(std::false_type{});
            }
            if(failed(cudaGetLastError())) { return Status::GpuError; }
        }
        return Status::Ok;
    }

    auto Bc1Encoder::encode(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options) noexcept -> Status {
        if(const Status s = check(surface, out.size()); s != Status::Ok) { return s; }
        const std::size_t row = static_cast<std::size_t>(surface.width) * 4;
        const std::size_t size = compressed_size(Format::BC1, surface.width, surface.height);
        Surface device = surface;
        device.row_pitch = device_pitch(surface.width);
        if(!grow(pixels_, device_bytes(surface.width, surface.height)) || !grow(blocks_, size)) { return Status::GpuError; }
        if(stream_ == nullptr && failed(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking))) { return Status::GpuError; }
        device.pixels = pixels_.data;

        Status status = Status::Ok;
        if(failed(cudaMemcpy2DAsync(pixels_.data, device.row_pitch, surface.pixels, surface.row_pitch != 0 ? surface.row_pitch : row, row, surface.height, cudaMemcpyHostToDevice, stream_))) {
            status = Status::GpuError;
        }
        if(status == Status::Ok) { status = encode_device(device, {static_cast<std::uint8_t*>(blocks_.data), size}, options, stream_); }
        if(status == Status::Ok && failed(cudaMemcpyAsync(out.data(), blocks_.data, size, cudaMemcpyDeviceToHost, stream_))) { status = Status::GpuError; }
        // Also after an error: the caller's memory must not be in use any more.
        if(failed(cudaStreamSynchronize(stream_))) { status = Status::GpuError; }
        return status;
    }
}
