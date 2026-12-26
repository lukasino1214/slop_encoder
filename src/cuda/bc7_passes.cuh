#pragma once

// The passes of the BC7 encoder on CUDA: the encoder of src/bc7.cpp, with the same bytes. Most blocks are done after a few of its
// steps, so a step works on a list of the blocks that take it:
//
//   front     every block, a thread each: a block of one colour, and mode 6 of an opaque block. The blocks that are done after that
//             are written; the others go on a list, the opaque ones from its front and the others from its back.
//   alpha     mode 6 of the others (axis: without mode 6, what is left to do for the opaque ones)
//   steps     one step for the opaque blocks and one for the others, at the same time. Kind says which:
//               Rank...  the partitions of a block with two or three subsets, by their estimated error
//               Part...  a partitioned mode on the best partitions
//               Split    modes 4 and 5 with a set of rotations
//               Six      mode 6 with every choice of the p-bits
//   select    what the steps since the last one found; then the modes by their error, and the blocks in queues by mode for the
//             next pass
//   refine    least squares on the best modes, all modes in one pass
//   climb     the hill climbs, one subset per thread, all modes in one pass; finish: what the subsets give together
//   store     the blocks
//
// Steps, refine and climb have several lists and work through one after the other. Their warps go on until the last is empty: a
// thread that is done with a block, or finds nothing to do for it, takes the next. So while the last blocks of one list keep some
// warps busy, the others are on the next list already. Kernels of their own would wait for each other, and each launch costs time.
//
// The CPU encoder skips a partition whose estimate is over the block's error at that moment, so the passes keep its order. The best
// candidate of each mode is kept apart. The steps whose order changes nothing (least squares on different modes, their climbs) run
// in any order, and `select` puts their results together in the CPU encoder's order: of equal errors the first counts.
//
// Lists' lengths stay on the device: nothing waits for the host. The order of the lists varies from run to run; the bytes do not
// depend on it.
//
// bc7_cuda.cu is the host's side. There are two variants of each kernel, for channel weights of only 0 and 1 (Unit) and for any.
// The large ones are compiled in files of their own (bc7_unit_steps.cu, ...), at the same time.

#include "bc7_climb.cuh"

#include <algorithm>
#include <utility>

namespace slop::detail::bc7::gpu {
    static_assert(realtime_passes == 1 && realtime_alpha_passes == 1 && realtime_order == 1 && realtime_45 == 6 && realtime_alpha7 == 1);
    static_assert(realtime_gate45 <= realtime_gate1);
    static_assert(fast_refine == 1 && fast_refine_search == 1 && fast_parts2 == 1 && fast_parts3 == 1 && fast_search == 0 && fast_modes == 0x4B && fast_45 == 1);
    static_assert(balanced_gate == 0.0f && balanced_refine > 0 && balanced_refine_search == 1 && balanced_parts0 == 0 && balanced_parts_m2 == 0 && balanced_search == 0);
    static_assert(balanced_search6 == 1 && balanced_45 == 1 && balanced_pairs == 0 && balanced_parts2 <= 2 && fast_rank2_parts == balanced_rank_parts);
    static_assert(high_refine > 0 && high_search == 0 && high_parts0 <= 4 && high_parts_m2 <= 4 && high_parts2 <= 8 && balanced_skip == high_skip);
    static_assert(production_refine > 0 && production_search == 1 && production_parts2 <= 8 && production_parts0 <= 4 && production_parts_m2 <= 4);
    static_assert(production_skip == high_skip && balanced_climbs <= 4 && high_climbs <= 4 && production_climbs <= 4);

    enum Class : u32 { opaque_class, other_class, class_count };
    // The passes for modes 4 and 5 are the same; this stands for both.
    constexpr u32 split_mode = 4;
    // What `select` prepares: the queues of one step.
    enum Round : u32 { fast_round, balanced_round, balanced_climb_round, high_round, high_climb_round, production_round, production_climb_round, round_count };

    constexpr u32 most_passes = 128;  // before the host clears their counters (Launch::number)
    struct Header {
        u32 open[class_count];                          // blocks in the list
        u32 queued[round_count][class_count][mode_count];
        u32 next[most_passes];                          // of each pass that takes its work from a list: where it goes on
    };

    // The working memory of a run of up to `entries` blocks, by the block's number in the run.
    struct Work {
        Header* header;
        u32* open;        // the list of the blocks that `front` did not write
        f32* error;       // the best error so far
        u32* state;       // state_... below
        float4* axis;     // the block's principal axis (R, G, B, alpha)
        uint4* slots;     // the best candidate of each mode (Packed), or in Realtime only the best one
        f32* mode_error;  // their errors, close together
        u32* order;       // the modes by error, best first, 4 bits each
        u32* queue;       // per mode, the blocks to work on
        u64* tried;       // the partitions fitted with the nearest p-bits: of mode 1 (with alpha: mode 7) and of mode 3
        uint2* ranked;    // per ranking, the best partitions, 6 bits each, 5 in a word
        u32* scores;      // and their estimates, `ranks` of each ranking with two subsets, then `ranks3` of the others
        uint2* climbed;   // per climb of a block and subset, where it ended: the two ends' fields, bit 31 the p-bit, and bit 23 of
                          // the second whether it is a summit
        u32 entries;
        u32 stride;  // from one mode to the next
        u32 ranks;
        u32 ranks3;
    };
    constexpr u32 state_mode = 7u;           // the mode of the best candidate
    constexpr u32 state_fast = 1u << 3;      // Fast works on it
    constexpr u32 state_settled = 1u << 4;   // Realtime is done with it
    constexpr u32 state_stray = 8;           // the opaque block's stray channel + 1 (2 bits), once known
    constexpr u32 state_tried = 16;          // modes 4 and 5: the rotations tried, 3 bits each: mode 5, mode 4 with isel 0 and 1
    constexpr u32 split_five = 1u;
    constexpr u32 split_four = 2u;
    constexpr u32 split_four_other = 4u;
    [[nodiscard]] constexpr auto every_rotation(u32 set) -> u32 { return set * 0x249u; }

    // What a pass does for one class of blocks.
    enum class Kind : u32 { None, RankTwo, RankTwoMore, RankThree, Part0, Part1, Part2, Part3, Part7, Split, Six };  // (ranking two subsets keeps the best 2, or 8)
    struct Step {
        Kind kind = Kind::None;
        u32 pass = 0;        // its number; refine and climb: the first of theirs, one per list
        u32 modes = 0;       // refine and climb: the modes to work on, a bit each
        u32 first = 0;       // rank: the partitions; part: the ranks
        u32 last = 0;
        f32 gate = 0.0f;     // only blocks with an error above this
        f32 skip = 0.0f;     // part: partitions estimated above this many times the block's error are skipped
        u32 set = 0;         // split: the rotations, as in state_tried; or for the stray channel (stray)
        u32 passes = 0;      // refine
        u32 round = 0;
        u32 moves = 4;       // climb
        bool stray = false;
        bool search = false;
        bool only_fast = false;  // only blocks Fast works on
        bool only_best = false;  // refine: every open block's best mode, instead of a queue
        bool write = false;      // and write the block
    };

    // ---- What the passes keep ----

    [[nodiscard]] SLOP_GPU auto listed(const Work& w, u32 klass, u32 k) -> u32 { return w.open[klass == opaque_class ? k : w.entries - 1 - k]; }
    [[nodiscard]] SLOP_GPU auto queue_at(const Work& w, u32 klass, u32 mode, u32 k) -> u32& {
        return w.queue[static_cast<std::size_t>(mode) * w.entries + (klass == opaque_class ? k : w.entries - 1 - k)];
    }
    [[nodiscard]] SLOP_GPU auto slot_of(const Work& w, u32 mode, u32 id) -> std::size_t { return static_cast<std::size_t>(mode) * w.stride + id; }
    [[nodiscard]] SLOP_GPU auto load_slot(const Work& w, u32 mode, u32 id) -> Packed {
        const uint4* from = w.slots + 2 * slot_of(w, mode, id);
        return {from[0], from[1]};
    }
    SLOP_GPU void store_slot(const Work& w, u32 mode, u32 id, const Packed& c) {
        uint4* to = w.slots + 2 * slot_of(w, mode, id);
        to[0] = c.a;
        to[1] = c.b;
        w.mode_error[slot_of(w, mode, id)] = c.error();
    }
    // A candidate to start from: only the error a better one has to be below.
    [[nodiscard]] SLOP_GPU auto to_beat(f32 error) -> Packed {
        Packed c = none();
        c.b.w = __float_as_uint(error);
        return c;
    }

    // The best partitions of a ranking.
    [[nodiscard]] SLOP_GPU auto ranked_at(uint2 parts, u32 rank) -> u32 { return (rank < 5 ? parts.x >> (6 * rank) : parts.y >> (6 * (rank - 5))) & 63u; }
    [[nodiscard]] SLOP_GPU auto parts_of(const Work& w, u32 kind, u32 id) -> uint2& { return w.ranked[static_cast<std::size_t>(kind) * w.entries + id]; }
    [[nodiscard]] SLOP_GPU auto score_of(const Work& w, u32 kind, u32 rank, u32 id) -> u32& {
        const u32 row = (kind < 2 ? kind * w.ranks : 2 * w.ranks + (kind - 2) * w.ranks3) + rank;
        return w.scores[static_cast<std::size_t>(row) * w.entries + id];
    }

    // ---- Warps that take their work from a list ----

    // Runs `body` for the entries 0 .. count - 1: body.start(k) is false when there is nothing to do for entry k, and body.step() does
    // a part of it, false when it is done.
    template<typename Body>
    SLOP_GPU void work_through(u32* next, u32 count, Body& body) {
        // Threads without work wait until there are this many of them, as the others wait while they look for some.
        constexpr int refill = 5;
        bool busy = false;
        bool empty = count == 0 || *static_cast<volatile u32*>(next) >= count;
        while(true) {
            u32 idle = __ballot_sync(0xFFFFFFFFu, !busy);
            if(!empty && __popc(idle) >= refill) {
#pragma unroll 1
                while(true) {
                    const u32 wanted = static_cast<u32>(__popc(idle));
                    const u32 first = take(next, wanted);
                    const u32 k = first + static_cast<u32>(__popc(idle & ((1u << (threadIdx.x & 31u)) - 1u)));
                    if(!busy && k < count) { busy = body.start(k); }
                    empty = first + wanted >= count;
                    idle = __ballot_sync(0xFFFFFFFFu, !busy);
                    if(empty || __popc(idle) < refill) { break; }
                }
            }
            if(idle == 0xFFFFFFFFu) {
                if(empty) { return; }
                continue;
            }
            if(busy) { busy = body.step(); }
        }
    }

    // The registers a thread may use: with 168, 12 warps run at a time on a processor, and 8 with 254. Fewer registers would let more
    // warps run, but then the large kernels keep values in memory, which costs more.
    constexpr int warps12 = 168;
    constexpr int warps8 = 254;

    // ---- Realtime ----

    // Mode 6's line on the principal axis.
    template<bool Unit, bool Opaque>
    SLOP_GPU void block_line(const Block<Unit, Opaque>& b, f32 (&line)[2][4], float4& axis) {
        constexpr u32 C = Block<Unit, Opaque>::channels;
        f32 root[C];
#pragma unroll
        for(u32 c = 0; c < C; ++c) { root[c] = b.p.root_w[c]; }
        Axis<C> ax;
        principal_axis<Unit, C>([&](u32 c, u32 i) { return b.x[c][i]; }, root, ax);
        line[0][3] = 255.0f;
        line[1][3] = 255.0f;
#pragma unroll
        for(u32 c = 0; c < C; ++c) { line_of<Unit>(ax, c, root[c], line[0][c], line[1][c]); }
        axis = make_float4(ax.v[0], ax.v[1], ax.v[2], C == 4 ? ax.v[3 % C] : 0.0f);
    }

    // The start of a block that is not done yet. (One without a candidate goes on to Fast, unless Realtime finds it one.)
    SLOP_GPU void open_block(const Work& w, u32 id, u32 mode, const Packed& c, u32 state) {
        w.error[id] = c.error();
        w.state[id] = state | mode | (c.error() == no_error ? state_fast : 0u);
        if(w.stride != 0) {
#pragma unroll
            for(u32 m = 0; m < mode_count; ++m) { w.mode_error[slot_of(w, m, id)] = no_error; }
            w.tried[id] = 0;
            w.tried[static_cast<std::size_t>(w.entries) + id] = 0;
        }
        store_slot(w, mode, id, c);
    }

    template<bool Unit>
    __global__ __maxnreg__(warps12) void front_kernel(Source source, KernelParams params, Work work, u8* out, bool last) {
        const u32 id = blockIdx.x * blockDim.x + threadIdx.x;
        if(id >= source.blocks) { return; }
        Block<Unit, true> b{params};
        load_block(source, id, b.px);
        u32 any = 0;
        u32 every = ~0u;
#pragma unroll
        for(u32 i = 0; i < 16; ++i) {
            any |= b.px[i];
            every &= b.px[i];
        }
        if(any == every && ((params.mask >> 5) & 1u) != 0) {
            store_block(out, id, write_split(solid_block(params, any)));
            return;
        }
        // What the CPU encoder writes when it finds no candidate, which takes extreme weights and a mask without mode 6.
        if(last && ((params.mask >> 6) & 1u) == 0) { store_block(out, id, write<0>(none())); }
        const bool opaque = every >> 24 == 0xFFu;
        const u32 k = append(&work.header->open[other_class], !opaque);
        if(!opaque) {
            work.open[work.entries - 1 - k] = id;
            return;
        }
        Packed best = none();
        float4 axis = {};
        bool settled = false;
        if(((params.mask >> 6) & 1u) != 0) {
            b.spread();
            f32 line[2][4];
            block_line(b, line, axis);
#pragma unroll 1
            for(u32 pass = 0; pass < 2; ++pass) {
                fit<6>(b, 0, line, false, best);
                if(pass == 0) {
                    settled = best.error() <= realtime_gate45 * 16.0f || (params.mask & 0x12u) == 0;
                    if(!settled || best.error() == 0.0f || !refined_lines<6>(b, best, line)) { break; }
                }
            }
        }
        const bool done = settled && (last || best.error() == 0.0f);
        const u32 at = append(&work.header->open[opaque_class], !done);
        if(done) {
            store_block(out, id, write<6>(best));
            return;
        }
        work.open[at] = id;
        work.axis[id] = axis;
        open_block(work, id, 6, best, settled ? state_settled | (best.error() > fast_gate * 16.0f ? state_fast : 0u) : 0u);
    }

    // Mode 6 of the blocks that are not opaque.
    template<bool Unit>
    __global__ __maxnreg__(warps12) void alpha_kernel(Source source, KernelParams params, Work work) {
        const u32 k = blockIdx.x * blockDim.x + threadIdx.x;
        if(k >= work.header->open[other_class]) { return; }
        const u32 id = listed(work, other_class, k);
        Block<Unit, false> b{params};
        b.load(source, id);
        f32 line[2][4];
        float4 axis;
        block_line(b, line, axis);
        Packed best = none();
        if(((params.mask >> 6) & 1u) != 0) { fit<6>(b, 0, line, false, best); }
        work.axis[id] = axis;
        open_block(work, id, 6, best, 0);
    }
    // Without mode 6 the axis of the opaque blocks is still to be found.
    template<bool Unit>
    __global__ void axis_kernel(Source source, KernelParams params, Work work) {
        const u32 k = blockIdx.x * blockDim.x + threadIdx.x;
        if(k >= work.header->open[opaque_class]) { return; }
        const u32 id = listed(work, opaque_class, k);
        Block<Unit, true> b{params};
        b.load(source, id);
        f32 line[2][4];
        float4 axis;
        block_line(b, line, axis);
        work.axis[id] = axis;
    }

    // ---- Partitions ----

    template<u32 C>
    SLOP_GPU void load_axis(const Work& w, u32 id, f32 (&axis)[C]) {
        const float4 v = w.axis[id];
        axis[0] = v.x;
        axis[1] = v.y;
        axis[2] = v.z;
        if constexpr(C == 4) { axis[3] = v.w; }
    }

    // The ranking of partitions first .. last - 1 (with more ranked before: only the new ones). Two rankings: with 3-bit and with 2-bit
    // indices; with three subsets the first is of 16 partitions only.
    template<bool Unit, bool Opaque, u32 S, u32 Keep>
    struct RankBody {
        static constexpr u32 C = Opaque ? 3 : 4;
        const Source& source;
        const KernelParams& params;
        const Work& work;
        const Step& now;
        u32 id = 0;

        SLOP_GPU auto start(u32 k) -> bool {
            id = listed(work, Opaque ? opaque_class : other_class, k);
            return work.error[id] > now.gate && (!now.only_fast || (work.state[id] & state_fast) != 0);
        }
        SLOP_GPU auto step() -> bool {
            Block<Unit, Opaque> b{params};
            b.load(source, id);
            f32 axis[C];
            load_axis(work, id, axis);
            Moments<Unit, C> m;
            m.set(b, axis);
            i32 key[2][Keep];
            u32 score[2][Keep];
#pragma unroll
            for(u32 kind = 0; kind < 2; ++kind) {
#pragma unroll
                for(u32 r = 0; r < Keep; ++r) {
                    key[kind][r] = std::numeric_limits<i32>::max();
                    score[kind][r] = 0x7F800000u;
                    if(now.first == 0) { continue; }
                    score[kind][r] = score_of(work, 2 * (S - 2) + kind, r, id);
                    key[kind][r] = rank_key(score[kind][r], ranked_at(parts_of(work, 2 * (S - 2) + kind, id), r));
                }
            }
#pragma unroll 1
            for(u32 s = now.first; s < now.last; ++s) {
                const Subsets<S> in{s};
                Axes<Unit, C, S> axes;
                axes.set(m, in, s);
                f32 estimate[2];
                axes.estimate(in, estimate[1], estimate[0]);
#pragma unroll
                for(u32 kind = 0; kind < 2; ++kind) {
                    if(S == 3 && kind == 0 && s >= 16) { continue; }
                    u32 v = score_bits(estimate[kind]);
                    i32 own = rank_key(v, s);
#pragma unroll
                    for(u32 r = 0; r < Keep; ++r) {
                        const bool lower = own < key[kind][r];
                        const i32 other = key[kind][r];
                        const u32 w = score[kind][r];
                        key[kind][r] = lower ? own : other;
                        score[kind][r] = lower ? v : w;
                        own = lower ? other : own;
                        v = lower ? w : v;
                    }
                }
            }
#pragma unroll
            for(u32 kind = 0; kind < 2; ++kind) {
                uint2 parts = make_uint2(0, 0);
#pragma unroll
                for(u32 r = 0; r < Keep; ++r) {
                    const u32 part = static_cast<u32>(key[kind][r]) & 63u;
                    (r < 5 ? parts.x : parts.y) |= part << (6 * (r < 5 ? r : r - 5));
                    score_of(work, 2 * (S - 2) + kind, r, id) = score[kind][r];
                }
                parts_of(work, 2 * (S - 2) + kind, id) = parts;
            }
            return false;
        }
    };
    // A partitioned mode on the partitions of ranks first .. last - 1.
    template<bool Unit, bool Opaque, u32 M>
    struct PartBody {
        static constexpr u32 C = Opaque ? 3 : 4;
        static constexpr u32 S = ModeInfo<M>::subsets;
        static constexpr u32 kind = kind_of[M];
        // Where the partitions tried with the nearest p-bits are (mode 7: only of the blocks with alpha, before Production).
        static constexpr bool noted = M == 1 || M == 3 || (M == 7 && !Opaque);
        static constexpr u32 note = M == 3 ? 1 : 0;
        const Source& source;
        const KernelParams& params;
        const Work& work;
        const Step& now;
        u32 id = 0;
        u32 rank = 0;
        u32 partition = 0;
        u32 state = 0;
        f32 error = 0;  // the block's
        f32 before = 0;
        u64 tried = 0;
        Packed best = {};

        [[nodiscard]] SLOP_GPU auto notes() const -> bool { return noted && !now.search && work.tried != nullptr && (Opaque || M == 7); }
        // The next partition to try.
        [[nodiscard]] SLOP_GPU auto find() -> bool {
#pragma unroll 1
            for(; rank < now.last; ++rank) {
                partition = ranked_at(parts_of(work, kind, id), rank);
                const f32 estimate = __uint_as_float(score_of(work, kind, rank, id));
                if(!(estimate < error * now.skip)) { continue; }
                if(notes()) {
                    const u64 bit = u64{1} << partition;
                    if((tried & bit) != 0) { continue; }
                    tried |= bit;
                }
                return true;
            }
            return false;
        }
        SLOP_GPU auto start(u32 k) -> bool {
            id = listed(work, Opaque ? opaque_class : other_class, k);
            error = work.error[id];
            state = work.state[id];
            if(!(error > now.gate) || (now.only_fast && (state & state_fast) == 0)) { return false; }
            rank = now.first;
            tried = notes() ? work.tried[static_cast<std::size_t>(note) * work.entries + id] : 0;
            if(!find()) { return false; }
            before = work.mode_error[slot_of(work, M, id)];
            best = to_beat(before);
            return true;
        }
        SLOP_GPU auto step() -> bool {
            Block<Unit, Opaque> b{params};
            b.load(source, id);
            f32 line[2 * S][4];
            {
                f32 axis[C];
                load_axis(work, id, axis);
                Moments<Unit, C> m;
                m.set(b, axis);
                Axes<Unit, C, S> axes;
                axes.set(m, Subsets<S>{partition}, partition);
                axes.lines(m, params, line);
            }
            fit<M>(b, partition, line, now.search, best);
            if(best.error() < error) {
                error = best.error();
                state = (state & ~state_mode) | M;
            }
            ++rank;
            if(find()) { return true; }
            if(best.error() < before) { store_slot(work, M, id, best); }
            work.error[id] = error;
            work.state[id] = state;
            if(notes()) { work.tried[static_cast<std::size_t>(note) * work.entries + id] = tried; }
            return false;
        }
    };
    // ---- Modes 4 and 5 ----

    // The colour channel that strays furthest from the principal axis of an opaque block.
    template<bool Unit>
    [[nodiscard]] SLOP_GPU auto stray_channel(const Block<Unit, true>& b, const f32 (&axis)[3]) -> u32 {
        const f32 root[3] = {b.p.root_w[0], b.p.root_w[1], b.p.root_w[2]};
        f32 mean[3];
        f32 y[3][16];
        centre<Unit>([&](u32 c, u32 i) { return b.x[c][i]; }, root, mean, y);
        const f32 vv = squared_length(axis);
        f32 t[16];
        project<Unit>(y, axis, vv > 0.0f ? 1.0f / vv : 0.0f, t);
        u32 worst = 0;
        f32 worst_error = -1.0f;
#pragma unroll
        for(u32 c = 0; c < 3; ++c) {
            const f32 e = sum16([&](u32 i) {
                const f32 r = y[c][i] - (axis[c] * t[i]);
                return r * r;
            });
            const bool more = e > worst_error;
            worst_error = more ? e : worst_error;
            worst = more ? c : worst;
        }
        return worst;
    }

    template<bool Unit, bool Opaque>
    struct SplitBody {
        const Source& source;
        const KernelParams& params;
        const Work& work;
        const Step& now;
        u32 id = 0;
        u32 state = 0;
        u32 todo = 0;
        u32 rotation = 0;
        f32 error = 0;
        f32 before[2] = {};
        Packed best[2] = {};  // of modes 4 and 5
        u32 px[16] = {};
        Rotated<Unit> f = {};
        SplitLine line = {};

        SLOP_GPU auto start(u32 k) -> bool {
            id = listed(work, Opaque ? opaque_class : other_class, k);
            error = work.error[id];
            state = work.state[id];
            if(!(error > now.gate) || (now.only_fast && (state & state_fast) == 0)) { return false; }
            bool loaded = false;
            todo = now.set;
            if constexpr(Opaque) {
                if(now.stray) {
                    if(((state >> state_stray) & 3u) == 0) {
                        Block<Unit, true> b{params};
                        b.load(source, id);
                        f32 axis[3];
                        load_axis(work, id, axis);
                        state |= (stray_channel(b, axis) + 1) << state_stray;
#pragma unroll
                        for(u32 i = 0; i < 16; ++i) { px[i] = b.px[i]; }
                        loaded = true;
                    }
                    todo <<= 3 * ((state >> state_stray) & 3u);
                }
            }
            todo &= every_rotation(((params.mask >> 5) & 1u) | (((params.mask >> 4) & 1u) * (split_four | split_four_other)));
            todo &= ~(state >> state_tried);
            if(todo == 0) { return false; }
            state |= todo << state_tried;
            if(!loaded) { load_block(source, id, px); }
#pragma unroll
            for(u32 m = 0; m < 2; ++m) {
                before[m] = work.mode_error[slot_of(work, 4 + m, id)];
                best[m] = to_beat(before[m]);
            }
            rotation = ~0u;
            return true;
        }
        SLOP_GPU auto step() -> bool {
            const auto at = static_cast<u32>(__ffs(static_cast<int>(todo)) - 1);
            todo &= todo - 1;
            const u32 kind = at % 3;
            if(at / 3 != rotation) {
                rotation = at / 3;
                f.set(params, px, rotation);
                split_lines(f, rotation, line);
            }
            const u32 mode = kind == 0 ? 5 : 4;
            Packed c = kind == 0 ? best[1] : best[0];
            fit_split(f, mode, rotation, kind == 2 ? 1 : 0, line, c);
#pragma unroll
            for(u32 m = 0; m < 2; ++m) {
                if(mode == 4 + m) { best[m] = c; }
            }
            if(c.error() < error) {
                error = c.error();
                state = (state & ~state_mode) | mode;
            }
            if(todo != 0) { return true; }
#pragma unroll
            for(u32 m = 0; m < 2; ++m) {
                // (In Realtime both have one place, that of the best.)
                if(best[m].error() < before[m] && (work.stride != 0 || (state & state_mode) == 4 + m)) { store_slot(work, 4 + m, id, best[m]); }
            }
            work.error[id] = error;
            work.state[id] = state;
            return false;
        }
    };
    // ---- Mode 6 with every choice of the p-bits ----

    template<bool Unit, bool Opaque>
    struct SixBody {
        const Source& source;
        const KernelParams& params;
        const Work& work;
        const Step& now;
        u32 id = 0;

        SLOP_GPU auto start(u32 k) -> bool {
            id = listed(work, Opaque ? opaque_class : other_class, k);
            return work.error[id] > now.gate;
        }
        SLOP_GPU auto step() -> bool {
            Block<Unit, Opaque> b{params};
            b.load(source, id);
            f32 line[2][4];
            float4 axis;
            block_line(b, line, axis);
            const f32 before = work.mode_error[slot_of(work, 6, id)];
            Packed best = to_beat(before);
            fit<6>(b, 0, line, true, best);
            if(best.error() < before) { store_slot(work, 6, id, best); }
            if(best.error() < work.error[id]) {
                work.error[id] = best.error();
                work.state[id] = (work.state[id] & ~state_mode) | 6u;
            }
            return false;
        }
    };
    // ---- The steps that look for candidates ----

    // One step for one class of blocks.
    template<bool Unit, bool Opaque>
    SLOP_GPU void do_step(const Source& source, const KernelParams& params, const Work& work, const Step& step) {
        const auto go = [&](auto body) { work_through(&work.header->next[step.pass], work.header->open[Opaque ? opaque_class : other_class], body); };
        switch(step.kind) {
        case Kind::None: break;
        case Kind::RankTwo: go(RankBody<Unit, Opaque, 2, 2>{source, params, work, step}); break;
        case Kind::RankTwoMore: go(RankBody<Unit, Opaque, 2, 8>{source, params, work, step}); break;
        case Kind::RankThree: go(RankBody<Unit, Opaque, 3, 4>{source, params, work, step}); break;
        case Kind::Part0: go(PartBody<Unit, Opaque, 0>{source, params, work, step}); break;
        case Kind::Part1: go(PartBody<Unit, Opaque, 1>{source, params, work, step}); break;
        case Kind::Part2: go(PartBody<Unit, Opaque, 2>{source, params, work, step}); break;
        case Kind::Part3: go(PartBody<Unit, Opaque, 3>{source, params, work, step}); break;
        case Kind::Part7: go(PartBody<Unit, Opaque, 7>{source, params, work, step}); break;
        case Kind::Split: go(SplitBody<Unit, Opaque>{source, params, work, step}); break;
        case Kind::Six: go(SixBody<Unit, Opaque>{source, params, work, step}); break;
        }
    }
    // A step for each class. The warps that find the first list empty go on with the second, while others are still at the last blocks
    // of the first.
    template<bool Unit>
    __global__ __maxnreg__(warps8) void steps_kernel(Source source, KernelParams params, Work work, Step opaque, Step other) {
        do_step<Unit, true>(source, params, work, opaque);
        do_step<Unit, false>(source, params, work, other);
    }

    // ---- Least squares ----

    // Mode M, or modes 4 and 5 (split_mode).
    template<bool Unit, bool Opaque, u32 M>
    struct RefineBody {
        const Source& source;
        const KernelParams& params;
        const Work& work;
        const Step& now;
        u8* out;
        u32 own_mode;  // whose queue it works on
        u32 id = 0;
        u32 mode = 0;

        SLOP_GPU auto start(u32 k) -> bool {
            constexpr u32 klass = Opaque ? opaque_class : other_class;
            if(!now.only_best) {
                mode = own_mode;
                id = queue_at(work, klass, mode, k) & 0xFFFFFu;
                return true;
            }
            id = listed(work, klass, k);
            const u32 state = work.state[id];
            mode = state & state_mode;
            return (state & state_settled) == 0 && (mode == M || (M == split_mode && mode == 5));
        }
        SLOP_GPU auto step() -> bool {
            Packed best = load_slot(work, mode, id);
            const f32 before = best.error();
            if constexpr(M == split_mode) {
                u32 px[16];
                load_block(source, id, px);
                Rotated<Unit> f;
                f.set(params, px, (best.a.x >> 8) & 3u);
                refine_split(f, now.passes, best);
            } else {
                Block<Unit, Opaque> b{params};
                b.load(source, id);
                refine<M>(b, now.passes, now.search, best);
            }
            if(now.write) {
                if constexpr(M == split_mode) {
                    store_block(out, id, write_split(best));
                } else {
                    store_block(out, id, write<M>(best));
                }
                return false;
            }
            if(best.error() < before) { store_slot(work, mode, id, best); }
            if(now.only_best) {
                work.error[id] = best.error();
                work.state[id] = (work.state[id] & ~state_fast) | state_settled | (best.error() > fast_gate * 16.0f ? state_fast : 0u);
            }
            return false;
        }
    };
    // Least squares on all modes, one list after the other; the modes are independent.
    template<bool Unit, bool Opaque, u32 M>
    SLOP_GPU void refine_mode(const Source& source, const KernelParams& params, const Work& work, const Step& step, u8* out, u32 list, u32 mode) {
        if(((step.modes >> mode) & 1u) == 0) { return; }
        constexpr u32 klass = Opaque ? opaque_class : other_class;
        RefineBody<Unit, Opaque, M> body{source, params, work, step, out, mode};
        work_through(&work.header->next[step.pass + list], step.only_best ? work.header->open[klass] : work.header->queued[step.round][klass][mode], body);
    }
    constexpr u32 refine_lists = 2 * mode_count;
    template<bool Unit, bool Opaque>
    SLOP_GPU void refine_modes(const Source& source, const KernelParams& params, const Work& work, const Step& step, u8* out) {
        constexpr u32 list = Opaque ? 0 : mode_count;
        refine_mode<Unit, Opaque, 0>(source, params, work, step, out, list + 0, 0);
        refine_mode<Unit, Opaque, 1>(source, params, work, step, out, list + 1, 1);
        refine_mode<Unit, Opaque, 2>(source, params, work, step, out, list + 2, 2);
        refine_mode<Unit, Opaque, 3>(source, params, work, step, out, list + 3, 3);
        refine_mode<Unit, Opaque, 6>(source, params, work, step, out, list + 6, 6);
        refine_mode<Unit, Opaque, 7>(source, params, work, step, out, list + 7, 7);
#pragma unroll 1
        for(u32 mode = 4; mode < 6; ++mode) { refine_mode<Unit, Opaque, split_mode>(source, params, work, step, out, list + mode, mode); }
    }
    // step.modes: those of the opaque blocks, and from bit 8 on those of the others.
    template<bool Unit>
    __global__ __maxnreg__(warps8) void refine_kernel(Source source, KernelParams params, Work work, Step step, u8* out) {
        refine_modes<Unit, true>(source, params, work, step, out);
        step.modes >>= mode_count;
        refine_modes<Unit, false>(source, params, work, step, out);
    }

    // ---- Hill climbs ----

    [[nodiscard]] SLOP_GPU auto climbed_at(const Work& w, u32 climb, u32 subset, u32 id) -> uint2& { return w.climbed[(static_cast<std::size_t>(climb) * 3 + subset) * w.entries + id]; }

    // The climbs of the subsets with up to N pixels, and more than `Above`.
    template<bool Unit, bool Opaque, u32 M, u32 N, u32 Above>
    struct ClimbBody {
        static constexpr u32 S = ModeInfo<M>::subsets;
        const Source& source;
        const Work& work;
        SubsetClimb<M, Unit, Opaque, N> climb;
        u32 item = 0;
        u32 subset = 0;

        SLOP_GPU auto start(u32 k) -> bool {
            item = queue_at(work, Opaque ? opaque_class : other_class, M, k / S);
            subset = k % S;
            const u32 id = item & 0xFFFFFu;
            const Packed c = load_slot(work, M, id);
            const u32 members = Subsets<S>{c.partition()}.of(subset);
            const auto pixels = static_cast<u32>(__popc(members));
            if(pixels > N || pixels <= Above) { return false; }
            u32 q[2 * S];
            unpack<S>(c, q);
            u32 q0 = q[0];
            u32 q1 = q[1];
#pragma unroll
            for(u32 r = 1; r < S; ++r) {
                q0 = subset == r ? q[2 * r] : q0;
                q1 = subset == r ? q[2 * r + 1] : q1;
            }
            u32 px[16];
            load_block(source, id, px);
            climb.start(px, members, q0, q1, (c.p_bits() >> (2 * subset)) & 3u);
            return true;
        }
        SLOP_GPU auto step() -> bool {
            if(climb.advance()) { return true; }
            climbed_at(work, (item >> 20) & 7u, subset, item & 0xFFFFFu) =
                make_uint2(climb.q[0] | ((climb.p_pair & 1u) << 31), climb.q[1] | ((climb.p_pair >> 1) << 31) | (climb.summit ? 1u << 23 : 0u));
            return false;
        }
    };
    // The candidate the climbs of its subsets give.
    template<bool Unit, bool Opaque, u32 M>
    SLOP_GPU void finish_climb(const Source& source, const KernelParams& params, const Work& work, u32 k) {
        using I = ModeInfo<M>;
        constexpr u32 S = I::subsets;
        const u32 item = queue_at(work, Opaque ? opaque_class : other_class, M, k);
        const u32 id = item & 0xFFFFFu;
        const Packed before = load_slot(work, M, id);
        const u32 partition = before.partition();
        u32 old[I::ends];
        unpack<S>(before, old);
        u32 q[I::ends];
        u32 ends[I::ends];
        u32 bits = 0;
        bool summit = true;
        bool same = true;
#pragma unroll
        for(u32 r = 0; r < S; ++r) {
            const uint2 v = climbed_at(work, (item >> 20) & 7u, r, id);
            summit = summit && ((v.y >> 23) & 1u) != 0;
            q[2 * r] = v.x & 0x7F7FFFFFu;
            q[2 * r + 1] = v.y & 0x7F7FFFFFu;
            bits |= ((v.x >> 31) | ((v.y >> 31) << 1)) << (2 * r);
            same = same && q[2 * r] == old[2 * r] && q[2 * r + 1] == old[2 * r + 1];
        }
        same = same && bits == before.p_bits();
        Packed best = before;
        if(!same) {
            Block<Unit, Opaque> b{params};
            b.load(source, id);
#pragma unroll
            for(u32 e = 0; e < I::ends; ++e) { ends[e] = decode_end<M>(q[e], bits >> e); }
            Verdict<S> v;
            judge<M>(b, Subsets<S>{partition}, ends, v);
            // The climb ended at a summit, but the block has it only as it is here: not with ends swapped for the anchors, and not when
            // the block's error rounds to no less than before.
            const u32 swapped = upper_anchors<M>(partition, v.index);
            if(!(v.error < before.error())) { return; }
            turn<S, I::top>(partition, swapped, v.index);
#pragma unroll
            for(u32 r = 0; r < S; ++r) {
                if(((swapped >> r) & 1u) == 0) { continue; }
                const u32 t = q[2 * r];
                q[2 * r] = q[2 * r + 1];
                q[2 * r + 1] = t;
                const u32 pair = (bits >> (2 * r)) & 3u;
                bits = (bits & ~(3u << (2 * r))) | (((pair >> 1) | ((pair & 1u) << 1)) << (2 * r));
            }
            best = pack<S>(M, partition, q, bits, v.index, v.error);
            same = swapped == 0;
        }
        if(summit && same) { best.a.x |= summit_bit; }
        store_slot(work, M, id, best);
    }

    // The climbs in modes 4 and 5.
    template<bool Unit, bool Opaque>
    struct SplitClimbBody {
        const Source& source;
        const Work& work;
        const u32 mode;
        SplitClimb<Unit> climb;
        u32 id = 0;

        SLOP_GPU auto start(u32 k) -> bool {
            id = queue_at(work, Opaque ? opaque_class : other_class, mode, k) & 0xFFFFFu;
            u32 px[16];
            load_block(source, id, px);
            climb.start(px, load_slot(work, mode, id));
            return true;
        }
        SLOP_GPU auto step() -> bool {
            if(climb.advance()) { return true; }
            Packed c = load_slot(work, mode, id);
            if(climb.improved) {
                // Its indices are those of the last move that was kept, as it was judged: with the anchor not yet in order.
                u32 q[2] = {(climb.q[0] & ~climb.turned) | (climb.q[1] & climb.turned), (climb.q[1] & ~climb.turned) | (climb.q[0] & climb.turned)};
                const u32 meta = c.a.x;
                c = none();
                (void)consider_split(climb.f, mode, (meta >> 8) & 3u, (meta >> 10) & 1u, q, c);
            }
            if(climb.summit) { c.a.x |= summit_bit; }
            store_slot(work, mode, id, c);
            return false;
        }
    };
    // The climbs in all modes, one list after the other: first modes 4 and 5, whose climbs take longest.
    template<bool Unit, bool Opaque>
    struct Climbs {
        static constexpr u32 klass = Opaque ? opaque_class : other_class;
        static constexpr u32 lists = 13;
        const Source& source;
        const KernelParams& params;
        const Work& work;
        const Step& step;

        [[nodiscard]] SLOP_GPU auto wanted(u32 mode) const -> bool { return ((step.modes >> mode) & 1u) != 0; }
        template<typename Body>
        SLOP_GPU void go(u32 list, u32 count, Body& body) const { work_through(&work.header->next[step.pass + (Opaque ? 0 : lists) + list], count, body); }

        SLOP_GPU void splits() const {
#pragma unroll 1
            for(u32 mode = 4; mode < 6; ++mode) {
                if(!wanted(mode)) { continue; }
                SplitClimbBody<Unit, Opaque> body{source, work, mode, SplitClimb<Unit>{params, step.moves}};
                go(mode - 4, work.header->queued[step.round][klass][mode], body);
            }
        }
        template<u32 M, u32 N, u32 Above>
        SLOP_GPU void subsets(u32 list) const {
            ClimbBody<Unit, Opaque, M, N, Above> body{source, work, SubsetClimb<M, Unit, Opaque, N>{params, step.moves}};
            go(list, work.header->queued[step.round][klass][M] * ModeInfo<M>::subsets, body);
        }
        // Mode M, in lists `list` and `list` + 1: with Unit the small subsets have a climb for fewer pixels.
        template<u32 M>
        SLOP_GPU void of(u32 list) const {
            if(!wanted(M)) { return; }
            if constexpr(!Unit || ModeInfo<M>::subsets == 1) {
                subsets<M, 16, 0>(list);
            } else {
                subsets<M, ModeInfo<M>::subsets == 2 ? 13 : 12, 8>(list);
                subsets<M, 8, 0>(list + 1);
            }
        }
        SLOP_GPU void all() const {
            splits();
            of<6>(2);
            of<1>(3);
            of<3>(5);
            of<7>(7);
            of<0>(9);
            of<2>(11);
        }
    };
    constexpr u32 climb_lists = 2 * Climbs<true, true>::lists;
    // step.modes as for refine_kernel.
    template<bool Unit>
    __global__ __maxnreg__(warps12) void climb_kernel(Source source, KernelParams params, Work work, Step step) {
        Climbs<Unit, true>{source, params, work, step}.all();
        step.modes >>= mode_count;
        Climbs<Unit, false>{source, params, work, step}.all();
    }
    // What the subsets' climbs give together: a thread per candidate, the queues one after the other.
    template<bool Unit>
    __global__ __maxnreg__(warps12) void finish_kernel(Source source, KernelParams params, Work work, Step step) {
        const u32 stride = gridDim.x * blockDim.x;
#pragma unroll 1
        for(u32 k = blockIdx.x * blockDim.x + threadIdx.x, list = 0; list < 2 * mode_count;) {
            const u32 klass = list / mode_count;
            const u32 mode = list % mode_count;
            if(mode == 4 || mode == 5 || k >= work.header->queued[step.round][klass][mode]) {
                ++list;
                k = blockIdx.x * blockDim.x + threadIdx.x;
                continue;
            }
            switch(list) {
            case 0: finish_climb<Unit, true, 0>(source, params, work, k); break;
            case 1: finish_climb<Unit, true, 1>(source, params, work, k); break;
            case 2: finish_climb<Unit, true, 2>(source, params, work, k); break;
            case 3: finish_climb<Unit, true, 3>(source, params, work, k); break;
            case 6: finish_climb<Unit, true, 6>(source, params, work, k); break;
            case 7: finish_climb<Unit, true, 7>(source, params, work, k); break;
            case mode_count + 0: finish_climb<Unit, false, 0>(source, params, work, k); break;
            case mode_count + 1: finish_climb<Unit, false, 1>(source, params, work, k); break;
            case mode_count + 2: finish_climb<Unit, false, 2>(source, params, work, k); break;
            case mode_count + 3: finish_climb<Unit, false, 3>(source, params, work, k); break;
            case mode_count + 6: finish_climb<Unit, false, 6>(source, params, work, k); break;
            case mode_count + 7: finish_climb<Unit, false, 7>(source, params, work, k); break;
            default: break;
            }
            k += stride;
        }
    }

    // ---- Launches ----

    struct Launch {
        const Source& source;
        const KernelParams& params;
        const Work& work;
        u8* out;
        int processors;
        cudaStream_t stream;
        u32& passes;  // so far

        // As many warps as the processors have slots for: more would find nothing left.
        [[nodiscard]] auto warps() const -> dim3 { return dim3{std::min((source.blocks + 7) / 8, static_cast<u32>(processors) * 48)}; }
        [[nodiscard]] static auto groups(std::size_t threads) -> dim3 { return dim3{static_cast<u32>((threads + 127) / 128)}; }
        // Passes that take their work from a list have a number each, that of their counter. The first of the next `count`.
        [[nodiscard]] auto number(u32 count) const -> u32 {
            if(passes + count > most_passes) {  // too few left: clear them, behind the last pass on the stream
                cudaMemsetAsync(work.header->next, 0, sizeof(Header::next), stream);
                passes = 0;
            }
            return std::exchange(passes, passes + count);
        }
    };

    template<bool Unit>
    void run_steps(const Launch& l, Step opaque, Step other) {
        const dim3 warp{32};
        opaque.pass = l.number(2);
        other.pass = opaque.pass + 1;
        steps_kernel<Unit><<<l.warps(), warp, 0, l.stream>>>(l.source, l.params, l.work, opaque, other);
    }
    template<bool Unit>
    void run_refine(const Launch& l, Step step) {
        const dim3 warp{32};
        step.pass = l.number(refine_lists);
        refine_kernel<Unit><<<l.warps(), warp, 0, l.stream>>>(l.source, l.params, l.work, step, l.out);
    }
    template<bool Unit>
    void run_climbs(const Launch& l, Step step) {
        const dim3 warp{32};
        const dim3 group{128};
        step.pass = l.number(climb_lists);
        climb_kernel<Unit><<<l.warps(), warp, 0, l.stream>>>(l.source, l.params, l.work, step);
        finish_kernel<Unit><<<Launch::groups(l.source.blocks), group, 0, l.stream>>>(l.source, l.params, l.work, step);
    }
    // The first passes. last: Realtime.
    template<bool Unit>
    void run_front(const Launch& l, bool last) {
        const dim3 group{128};
        const dim3 groups = Launch::groups(l.source.blocks);
        front_kernel<Unit><<<groups, group, 0, l.stream>>>(l.source, l.params, l.work, l.out, last);
        if(((l.params.mask >> 6) & 1u) == 0) { axis_kernel<Unit><<<groups, group, 0, l.stream>>>(l.source, l.params, l.work); }
        alpha_kernel<Unit><<<groups, group, 0, l.stream>>>(l.source, l.params, l.work);
    }

    // What bc7_cuda.cu calls, by variant.
#define SLOP_BC7_STEPS(prefix, Unit) prefix template void run_steps<Unit>(const Launch&, Step, Step);
#define SLOP_BC7_REFINE(prefix, Unit)                          \
    prefix template void run_front<Unit>(const Launch&, bool); \
    prefix template void run_refine<Unit>(const Launch&, Step);
#define SLOP_BC7_CLIMBS(prefix, Unit) prefix template void run_climbs<Unit>(const Launch&, Step);
}
