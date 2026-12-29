#pragma once

// The passes of the BC6H encoder on CUDA: the encoder of src/bc6h.cpp, with the same bytes. A thread works on a block unless
// said otherwise:
//
//   front     every block: Realtime and Fast. The only pass of these tiers. For the slower ones it stores the blocks that have no
//             error left and lists the others, with their best candidates and the ranking of their shapes.
//   one       Balanced and up, and Production once more: the one-region modes.
//   two       Balanced and up: the two-region modes, and High's least squares. For Balanced it stores the blocks.
//   climb     High and up, and Production once more: the hill climbs. A thread takes one candidate after another from a list.
//   shape     Production: the shapes, one of a block per thread; then the widened lines of the best three, and least squares on
//             the best four.
//   select    Production, after each of these: which shapes are the best, and at the end what to climb.
//   store     High and Production: the blocks.
//
// The lists' lengths stay on the device: a pass is launched for as many entries as there could be, and threads past the end
// return at once, so nothing waits for the host. The order of the lists varies from run to run; the bytes do not depend on
// it.
//
// bc6h_cuda.cu is the host's side. The kernels of each variant of the format, with and without channel weights, are compiled in
// a file of their own (bc6h_uf16.cu, ...), at the same time.

#include "bc6h_climb.cuh"

namespace slop::detail::bc6h::gpu {
    static_assert(balanced_shapes == 4 && balanced_tweak_shapes == 1 && balanced_refine == 1 && high_refine == 1);
    static_assert(high_climbs == 2 && production_climbs == 2 && production_tweak_shapes < 5 && production_refine < 5);
    static_assert(production_shapes >= balanced_shapes && production_shapes <= 12);
    static_assert(((balanced_tweaks | balanced_tweaks1 | production_tweaks) & 0x11u) == 0);  // (tweaks 0 and 4 are none)

    // The hill climbs come in two rounds, High's and Production's, each with these lists: of the one-region candidates those
    // with exact errors and those with rounded ones; of the others those with exact errors by whether their shape has two
    // halves, and those with rounded ones.
    enum List : u32 { one_exact, one_rounded, two_halves, two_uneven, two_rounded, list_count };
    struct Header {
        u32 count;                   // blocks in the list
        u32 climbs[2][list_count];   // [round]
        u32 next[2][list_count];     // where they go on
    };

    // The working memory: the list of the blocks that still have an error, up to `entries` of them.
    struct Work {
        Header* header;
        u32* id;        // the block's number in the run
        uint2* order;   // the best shapes, best first, 5 bits each, 6 in a word
        uint4* one;     // the best one-region candidate: pack(), meta_of()
        u32* one_meta;
        uint4* two;     // the best candidates of the shapes, two words of pack() each, in slots of `entries`. Production: slot r
                        // is the shape of rank r. High: the best two. Balanced: Fast's.
        f32* error;     // Production: the errors of the slots once more, close together
        u32* picks;     // Production: the ranks of the best shapes, best first, 4 bits each; the top bit: the block is done
        u32* climb1;    // the lists of climbs: entry | slot << 20 | whether it is the second one << 24. one_exact from the front
                        // and one_rounded from the back,
        u32* climb2;    // two_halves and two_uneven likewise,
        u32* climb3;    // two_rounded
        u32 entries;
    };
    constexpr u32 done_bit = 1u << 31;

    // The most registers of a thread with which 12 or 16 warps run at a time on a processor. Without a limit the compiler
    // takes up to 255 for these kernels, which leaves 8: not enough to fill the waits. Where it says so below, more warps gain
    // more than what the registers' overflow into memory costs.
    constexpr int warps12 = 168;
    constexpr int warps16 = 128;

    // When the CPU encoder finds a candidate: the stage, and which shape of the stage it was.
    enum Time : u32 { time_try = 0, time_balanced = 16, time_high = 32, time_high_climb = 48, time_shape = 64, time_tweak = 80, time_refine = 96, time_climb = 112 };

    [[nodiscard]] SLOP_GPU auto slot_of(const Work& work, u32 at, u32 slot) -> uint4* { return work.two + 2 * (static_cast<std::size_t>(slot) * work.entries + at); }
    [[nodiscard]] SLOP_GPU auto error_of(const Work& work, u32 at, u32 slot) -> f32& { return work.error[static_cast<std::size_t>(slot) * work.entries + at]; }
    SLOP_GPU void save(const Work& work, u32 at, u32 slot, const Packed& c, u32 time) {
        uint4* to = slot_of(work, at, slot);
        if(work.error != nullptr) { error_of(work, at, slot) = c.error(); }
        to[0] = c.v;
        to[1] = make_uint4(c.w.x, c.w.y, c.w.z, c.w.w | (time << 16));
    }
    // (Without its time.)
    [[nodiscard]] SLOP_GPU auto restore(const Work& work, u32 at, u32 slot) -> Packed {
        const uint4* from = slot_of(work, at, slot);
        Packed c{from[0], from[1]};
        c.w.w &= 0xFFFFu;
        return c;
    }
    SLOP_GPU void save(const Work& work, u32 at, const One& c) {
        work.one[at] = pack(c);
        work.one_meta[at] = meta_of(c);
    }
    template<bool Signed>
    [[nodiscard]] SLOP_GPU auto restore(const Work& work, u32 at) -> One { return unpack_one<Signed>(work.one[at], work.one_meta[at]); }

    // The shape of a rank.
    [[nodiscard]] SLOP_GPU auto ranked(uint2 order, u32 rank) -> u32 { return ((rank < 6 ? order.x >> (5 * rank) : order.y >> (5 * (rank - 6)))) & 31u; }

    // Where item k of a list of climbs is.
    [[nodiscard]] SLOP_GPU auto climb_at(const Work& work, List list, u32 k) -> u32& {
        switch(list) {
        case one_exact: return work.climb1[k];
        case one_rounded: return work.climb1[work.entries - 1 - k];
        case two_halves: return work.climb2[k];
        case two_uneven: return work.climb2[2 * work.entries - 1 - k];
        default: return work.climb3[k];
        }
    }
    SLOP_GPU void list_climb(const Work& work, u32 round, List list, u32 job, bool wanted) {
        const u32 k = append(&work.header->climbs[round][list], wanted);
        if(wanted) { climb_at(work, list, k) = job; }
    }
    // Lists the climb of a candidate of this error, a one-region one or a two-region one.
    template<bool Weighted>
    SLOP_GPU void list_one(const Work& work, u32 round, u32 job, f32 error, bool wanted) {
        wanted = wanted && error > 0.0f && error < infinity;
        const bool rounded = Weighted || error > exact;
        if constexpr(!Weighted) { list_climb(work, round, one_exact, job, wanted && !rounded); }
        list_climb(work, round, one_rounded, job, wanted && rounded);
    }
    template<bool Weighted>
    SLOP_GPU void list_two(const Work& work, u32 round, u32 job, f32 error, u32 shape, bool wanted) {
        wanted = wanted && error > 0.0f && error < infinity;
        const bool rounded = Weighted || error > exact;
        if constexpr(!Weighted) {
            const bool halves = slot_data.count[shape] == 8;
            list_climb(work, round, two_halves, job, wanted && !rounded && halves);
            list_climb(work, round, two_uneven, job, wanted && !rounded && !halves);
        }
        list_climb(work, round, two_rounded, job, wanted && rounded);
    }

    // The block of the better of two candidates.
    template<bool Signed, bool Weighted>
    [[nodiscard]] SLOP_GPU auto finish(Block<Signed, Weighted>& block, const Work& work, u32 at, const Packed& best) -> uint4 {
        f32 weights[16];
        One one = restore<Signed>(work, at);
        if(best.error() < one.error) {
            Two two = unpack_two<Signed>(best.v, best.w);
            block.arrange(two.shape);
            block.template judge<true>(two, mode_data<Signed>(two.mode), infinity, weights);
            return block.write(two, block.indices_of(weights));
        }
        block.restore();
        block.template judge<true>(one, mode_data<Signed>(one.mode), infinity, weights);
        u32 index[2];
        block.indices_of(weights, index);
        return block.write(one, index);
    }

    // Depth: 0 Realtime, 1 Fast, 2 Balanced and High, 3 Production.
    template<bool Signed, bool Weighted, u32 Depth>
    __global__ __maxnreg__(Depth == 0 ? warps16 : warps12) void front_kernel(Source source, KernelParams params, Work work, u8* out) {
        const u32 b = blockIdx.x * blockDim.x + threadIdx.x;
        if(b >= source.blocks) { return; }
        Kept kept;
        Block<Signed, Weighted> block{params, &kept};
        block.load(source, b);
        u32 index[2];
        const One one = block.realtime(index);
        uint4 coded = block.write(one, index);
        f32 error = one.error;
        const uint4 one_words = pack(one);
        const u32 one_meta = meta_of(one);
        Packed two = none(0);
        constexpr u32 ranks = Depth == 3 ? production_shapes : (Depth == 2 ? balanced_shapes : 1);
        u32 order[ranks];
        if constexpr(Depth >= 1) {
            const bool wanted = error > fast_gate * 48.0f;
            if(wanted || (Depth == 2 && error > balanced_gate * 48.0f) || (Depth == 3 && error != 0.0f)) { block.rank_shapes(order); }
            if(wanted) {
                block.keep();
                u64 index2 = 0;
                two = block.fast(order[0], index2);
                if(two.error() < error) {
                    error = two.error();
                    coded = block.write(unpack_two<Signed>(two.v, two.w), index2);
                }
            }
        }
        const bool listed = Depth >= 2 && error != 0.0f;
        if(!listed) { store_block(out, b, coded); }
        if constexpr(Depth >= 2) {
            const u32 k = append(&work.header->count, listed);
            if(!listed) { return; }
            work.id[k] = b;
            work.one[k] = one_words;
            work.one_meta[k] = one_meta;
            save(work, k, 0, two, time_try);
            uint2 ordered = make_uint2(0, 0);
#pragma unroll
            for(u32 r = 0; r < ranks; ++r) { (r < 6 ? ordered.x : ordered.y) |= order[r] << (5 * (r % 6)); }
            work.order[k] = ordered;
        }
    }

    // The one-region modes on the principal line widened by the tweaks, and least squares.
    template<bool Signed, bool Weighted>
    __global__ __maxnreg__(warps12) void one_kernel(Source source, KernelParams params, Work work, u32 tweaks) {
        const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
        if(at >= work.header->count) { return; }
        if(tweaks == production_tweaks) {
            // The start of Production: is there still an error?
            bool done = __uint_as_float(work.one[at].w) == 0.0f;
#pragma unroll
            for(u32 r = 0; r < balanced_shapes; ++r) { done = done || error_of(work, at, r) == 0.0f; }
            work.picks[at] = done ? done_bit : 0u;
            if(done) { return; }
        }
        Kept kept;
        Block<Signed, Weighted> block{params, &kept};
        block.load(source, work.id[at]);
        One best = restore<Signed>(work, at);
        const f32 before = best.error;
        block.every_mode(tweaks, best);
        if(best.error < before) { save(work, at, best); }
    }

    // Balanced's work on shapes, and High's least squares. The steps go through one loop, so that there is one copy of the code
    // they share: it has to fit in the instruction cache.
    template<bool Signed, bool Weighted, Quality T>
    __global__ __maxnreg__(warps12) void two_kernel(Source source, KernelParams params, Work work, u8* out) {
        constexpr bool high = T != Quality::Balanced;
        constexpr bool by_rank = T == Quality::Production;
        constexpr u32 tweaks = std::popcount(balanced_tweaks);
        constexpr u32 last = balanced_shapes + tweaks;
        const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
        if(at >= work.header->count) { return; }
        Kept kept;
        Block<Signed, Weighted> block{params, &kept};
        const u32 id = work.id[at];
        block.load(source, id);
        block.keep();
        const u32 order = work.order[at].x;  // (of 6 shapes)
        static_assert(balanced_shapes <= 6);
        const f32 one = __uint_as_float(work.one[at].w);
        const bool open = one > balanced_gate * 48.0f;
        // The best two shapes; Fast's is the first so far.
        Packed best = restore(work, at, 0);
        const bool had = best.error() < infinity;
        if(!had) { best = none(order & 31u); }
        u32 best_rank = 0;
        u32 best_time = time_try;
        Packed next = none(0);
        u32 next_rank = 1;
        Line base[2];  // the best shape's principal lines
        u32 left = balanced_tweaks;
        // The shapes; the tweaks of the best one's lines, each with least squares; and least squares on the best.
#pragma unroll 1
        for(u32 step = 0; step <= last; ++step) {
            Packed c;
            u32 passes;
            if(step < last) {
                const bool shape = step < balanced_shapes;
                Line lines[2];
                c = none(shape ? (order >> (5 * step)) & 31u : best.shape());
                if(open) {
                    if(shape) {
                        block.lines_of(c.shape(), lines);
                    } else {
                        if(step == balanced_shapes) { block.arrange(best.shape()); }
                        const auto t = static_cast<u32>(__ffs(static_cast<int>(left)) - 1);
                        left &= left - 1;
                        lines[0] = block.widened(base[0], 2, t);
                        lines[1] = block.widened(base[1], 2, t);
                    }
                    if(step > 0 || !had) { block.try_lines(lines, shape ? 1 : 2, !shape, c); }
                }
                if(shape) {
                    if(step == 0) {
                        base[0] = lines[0];
                        base[1] = lines[1];
                        if(had) { continue; }
                    }
                    if constexpr(by_rank) { save(work, at, step, c, time_try + step); }
                    if(c.error() < best.error()) {
                        next = best;
                        next_rank = best_rank;
                        best = c;
                        best_rank = step;
                        best_time = time_try + step;
                        base[0] = lines[0];
                        base[1] = lines[1];
                    } else if(c.error() < next.error()) {
                        next = c;
                        next_rank = step;
                    }
                    continue;
                }
                if(c.error() < best.error()) {
                    best = c;
                    best_time = time_balanced;
                }
                passes = tweak_refine;
            } else {
                // Balanced's passes, and High's right after them.
                c = best;
                passes = (open ? balanced_passes : 0) + (high ? high_passes : 0);
            }
            if(!open && c.error() < infinity) { block.arrange(best.shape()); }
            const u32 found = block.refine(c, passes, best);
            if(found != 0) { best_time = step == last && found > (open ? balanced_passes : 0) ? time_high : time_balanced; }
        }
        if constexpr(!high) {
            store_block(out, id, finish(block, work, at, best));
        } else {
            save(work, at, by_rank ? best_rank : 0, best, best_time);
            if(!by_rank) { save(work, at, 1, next, time_try + next_rank); }
            const bool alive = one != 0.0f && best.error() != 0.0f;
            list_one<Weighted>(work, 0, at, one, alive);
            list_two<Weighted>(work, 0, at | ((by_rank ? best_rank : 0) << 20), best.error(), best.shape(), alive);
            list_two<Weighted>(work, 0, at | ((by_rank ? next_rank : 1) << 20) | (1u << 24), next.error(), next.shape(), alive);
        }
    }

    // The climbs of a list: warps that go on until it is empty.
    template<List From, u32 Regions, class Climb>
    SLOP_GPU void climb_list(const Source& source, const KernelParams& params, const Work& work, u32 round) {
        // Threads without a climb wait until there are this many of them, as the others wait while they load.
        constexpr u32 refill = 5;
        const u32 count = work.header->climbs[round][From];
        if(count == 0) { return; }
        u32* next = &work.header->next[round][From];
        Kept kept;
        Climb climb{params, &kept};
        bool busy = false;
        bool empty = false;
        u32 job = 0;
#pragma unroll 1
        while(true) {
            const u32 idle = __ballot_sync(0xFFFFFFFFu, !busy);
            if(!empty && __popc(idle) >= refill) {
                // (The list ends for all threads of the warp at once.)
                const u32 first = take(next, __popc(idle));
                const u32 k = first + __popc(idle & ((1u << (threadIdx.x & 31u)) - 1u));
                if(!busy && k < count) {
                    job = climb_at(work, From, k);
                    const u32 at = job & 0xFFFFFu;
                    const uint4* two = slot_of(work, at, (job >> 20) & 15u);
                    const uint4 v = Regions == 1 ? work.one[at] : two[0];
                    const uint4 w = Regions == 1 ? make_uint4(0, 0, 0, work.one_meta[at]) : two[1];
                    climb.start(source, params, work.id[at], v, w);
                    busy = true;
                }
                empty = first + __popc(idle) >= count;
            } else if(idle == 0xFFFFFFFFu) {
                return;
            }
            if(!busy || climb.advance()) { continue; }
            busy = false;
            const u32 at = job & 0xFFFFFu;
            const u32 top = climb.summit ? summit_bit : 0u;
            uint4* two = slot_of(work, at, (job >> 20) & 15u);
            u32* meta = Regions == 1 ? &work.one_meta[at] : &two[1].w;
            if(!climb.improved) {
                *meta |= top;
            } else if constexpr(Regions == 1) {
                work.one[at] = climb.first_words();
                *meta = climb.meta() | top;
            } else {
                const u32 time = (round == 0 ? time_high_climb : time_climb) + (job >> 24);
                two[0] = climb.first_words();
                if(work.error != nullptr) { error_of(work, at, (job >> 20) & 15u) = climb.error; }
                two[1] = climb.second_words(climb.meta() | top | (time << 16));
            }
        }
    }

    // All climbs of a round. Those with rounded errors first: without channel weights they are few, but some take long, and so
    // they do not hold up the others.
    template<bool Signed, bool Weighted>
    __global__ void climb_kernel(Source source, KernelParams params, Work work, u32 round) {
        climb_list<two_rounded, 2, RoundedClimb<Signed, Weighted, 2>>(source, params, work, round);
        climb_list<one_rounded, 1, RoundedClimb<Signed, Weighted, 1>>(source, params, work, round);
        if constexpr(!Weighted) {
            climb_list<two_uneven, 2, ChannelClimb<Signed, 2, most_pixels>>(source, params, work, round);
            climb_list<two_halves, 2, ChannelClimb<Signed, 2, 8>>(source, params, work, round);
            climb_list<one_exact, 1, ChannelClimb<Signed, 1, 16>>(source, params, work, round);
        }
    }

    // The parts of Production's work on shapes, in this order.
    enum class Part : u32 { Shapes, Tweaks, Refine };
    template<bool Signed, bool Weighted, Part P>
    __global__ __maxnreg__(warps12) void shape_kernel(Source source, KernelParams params, Work work) {
        const u32 thread = blockIdx.x * blockDim.x + threadIdx.x;
        const u32 k = thread / work.entries;
        const u32 at = thread % work.entries;
        if(k >= (P == Part::Shapes ? production_shapes : (P == Part::Tweaks ? production_tweak_shapes : production_refine)) || at >= work.header->count) { return; }
        const u32 picks = work.picks[at];
        if((picks & done_bit) != 0) { return; }
        const u32 rank = P == Part::Shapes ? k : (picks >> (4 * k)) & 15u;
        Packed best = none(ranked(work.order[at], rank));
        if(P != Part::Shapes || rank < balanced_shapes) {
            const Packed before = restore(work, at, rank);
            if(before.error() < infinity) { best = before; }
        }
        const f32 before = best.error();
        Kept kept;
        Block<Signed, Weighted> block{params, &kept};
        block.load(source, work.id[at]);
        block.keep();
        u32 time;
        if constexpr(P == Part::Shapes) {
            Line lines[2];
            block.lines_of(best.shape(), lines);
            block.try_lines(lines, rank < production_full_shapes ? 0 : 2, true, best);
            time = time_shape;
        } else if constexpr(P == Part::Tweaks) {
            block.try_tweaks(production_tweaks, best);
            time = time_tweak;
        } else {
            block.arrange(best.shape());
            const Packed start = best;
            (void)block.refine(start, production_passes, best);
            time = time_refine;
        }
        if(best.error() < before) {
            save(work, at, rank, best, time + k);
        } else if(P == Part::Shapes && rank >= balanced_shapes) {
            error_of(work, at, rank) = infinity;
        }
    }

    // What comes next in Production: the best shapes; and with `climbs` the list of what to climb.
    template<bool Weighted>
    __global__ void select_kernel(Work work, bool climbs) {
        const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
        if(at >= work.header->count || (work.picks[at] & done_bit) != 0) { return; }
        // By error, then by rank.
        u64 best[4] = {~u64{0}, ~u64{0}, ~u64{0}, ~u64{0}};
#pragma unroll
        for(u32 r = 0; r < production_shapes; ++r) {
            u64 key = (static_cast<u64>(__float_as_uint(error_of(work, at, r))) << 32) | r;
#pragma unroll
            for(u64& b : best) {
                const u64 less = min(key, b);
                key = max(key, b);
                b = less;
            }
        }
        u32 picks = 0;
#pragma unroll
        for(u32 k = 0; k < 4; ++k) { picks |= (static_cast<u32>(best[k]) & 15u) << (4 * k); }
        work.picks[at] = picks;
        if(!climbs) { return; }
        list_one<Weighted>(work, 1, at, __uint_as_float(work.one[at].w), (work.one_meta[at] & summit_bit) == 0);
#pragma unroll
        for(u32 k = 0; k < 2; ++k) {
            const u32 rank = (picks >> (4 * k)) & 15u;
            const f32 error = __uint_as_float(static_cast<u32>(best[k] >> 32));
            const u32 meta = slot_of(work, at, rank)[1].w;
            list_two<Weighted>(work, 1, at | (rank << 20) | (k << 24), error, (meta >> 4) & 31u, error < infinity && (meta & summit_bit) == 0);
        }
    }

    template<bool Signed, bool Weighted, u32 Slots>
    __global__ void store_kernel(Source source, KernelParams params, Work work, u8* out) {
        const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
        if(at >= work.header->count) { return; }
        // The best shape: of equal errors the first one found. (Production leaves blocks without an error after High.)
        const u32 slots = Slots > 2 && (work.picks[at] & done_bit) != 0 ? balanced_shapes : Slots;
        const auto error = [&](u32 slot) { return Slots > 2 ? error_of(work, at, slot) : __uint_as_float(slot_of(work, at, slot)[0].w); };
        f32 least = infinity;
#pragma unroll
        for(u32 s = 0; s < Slots; ++s) { least = s < slots ? fminf(least, error(s)) : least; }
        u32 first = ~0u;
        u32 slot = 0;
#pragma unroll 1
        for(u32 s = 0; s < slots; ++s) {
            if(least == infinity || error(s) != least) { continue; }
            const u32 time = slot_of(work, at, s)[1].w >> 16;
            if(time < first) {
                first = time;
                slot = s;
            }
        }
        const Packed two = first == ~0u ? none(0) : restore(work, at, slot);
        Kept kept;
        Block<Signed, Weighted> block{params, &kept};
        const u32 id = work.id[at];
        block.load(source, id);
        block.keep();
        store_block(out, id, finish(block, work, at, two));
    }

    // An encode of a run of blocks, queued on the stream.
    template<bool Signed, bool Weighted>
    void launch(const Source& source, const KernelParams& params, const Work& work, u8* out, int processors, cudaStream_t stream) {
        const dim3 group{128};
        const auto groups = [](std::size_t threads) { return dim3{static_cast<u32>((threads + 127) / 128)}; };
        const dim3 blocks = groups(source.blocks);
        const Quality tier = params.tier;
        if(tier == Quality::Realtime) {
            front_kernel<Signed, Weighted, 0><<<blocks, group, 0, stream>>>(source, params, work, out);
            return;
        }
        if(tier == Quality::Fast) {
            front_kernel<Signed, Weighted, 1><<<blocks, group, 0, stream>>>(source, params, work, out);
            return;
        }
        const bool production = tier == Quality::Production;
        auto* front = production ? front_kernel<Signed, Weighted, 3> : front_kernel<Signed, Weighted, 2>;
        front<<<blocks, group, 0, stream>>>(source, params, work, out);
        one_kernel<Signed, Weighted><<<blocks, group, 0, stream>>>(source, params, work, balanced_tweaks1 | 1u);
        auto* two = production ? two_kernel<Signed, Weighted, Quality::Production> : (tier == Quality::High ? two_kernel<Signed, Weighted, Quality::High> : two_kernel<Signed, Weighted, Quality::Balanced>);
        two<<<blocks, group, 0, stream>>>(source, params, work, out);
        if(tier == Quality::Balanced) { return; }

        constexpr u32 warp_slots = 48;
        const dim3 warp{32};
        const auto climb = [&](u32 round) {
            const dim3 warps{std::min((source.blocks + 7) / 8, static_cast<u32>(processors) * warp_slots)};
            climb_kernel<Signed, Weighted><<<warps, warp, 0, stream>>>(source, params, work, round);
        };
        climb(0);
        if(!production) {
            store_kernel<Signed, Weighted, 2><<<blocks, group, 0, stream>>>(source, params, work, out);
            return;
        }
        one_kernel<Signed, Weighted><<<blocks, group, 0, stream>>>(source, params, work, production_tweaks);
        shape_kernel<Signed, Weighted, Part::Shapes><<<groups(static_cast<std::size_t>(work.entries) * production_shapes), group, 0, stream>>>(source, params, work);
        select_kernel<Weighted><<<blocks, group, 0, stream>>>(work, false);
        shape_kernel<Signed, Weighted, Part::Tweaks><<<groups(static_cast<std::size_t>(work.entries) * production_tweak_shapes), group, 0, stream>>>(source, params, work);
        select_kernel<Weighted><<<blocks, group, 0, stream>>>(work, false);
        shape_kernel<Signed, Weighted, Part::Refine><<<groups(static_cast<std::size_t>(work.entries) * production_refine), group, 0, stream>>>(source, params, work);
        select_kernel<Weighted><<<blocks, group, 0, stream>>>(work, true);
        climb(1);
        store_kernel<Signed, Weighted, production_shapes><<<blocks, group, 0, stream>>>(source, params, work, out);
    }
}
