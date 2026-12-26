#pragma once

// The hill climbs of the BC7 encoder on the GPU (bc7.cpp's hill_climb): the endpoint fields of a candidate moved by one step, and
// its p-bits flipped, while that lowers the error.
//
// SubsetClimb   the modes with one index set. A move changes only its own subset's error, and the CPU encoder keeps it by that
//               alone, so the subsets of a candidate climb independently: a thread climbs one. The candidate they end at together
//               is judged afterwards.
// SplitClimb    modes 4 and 5. The CPU encoder judges the block for every move and keeps the anchors in order as it goes, so a
//               thread climbs a candidate; the part that does not move keeps its errors. With Unit it judges four moves at a time.
//
// Both have: start(); advance(), which judges the next move or moves, false when the climb is over; then where it ended and whether
// that is a summit (it is not when the limit of the sweeps ended it). Every thread of a warp is at a move of its own, and all moves
// cost the same, so none waits for another.

#include "bc7_block.cuh"

namespace slop::detail::bc7::gpu {
    // The moves of an endpoint pair's field, plus 1, 2 bits each: one end, then both.
    constexpr u32 steps_of(u32 end) {
        u32 v = 0;
        for(u32 k = 0; k < 8; ++k) { v |= static_cast<u32>(climb_moves[k][end] + 1) << (2 * k); }
        return v;
    }
    constexpr u32 steps_a = steps_of(0);
    constexpr u32 steps_b = steps_of(1);
    // Field `at` of a word of fields moved by a step; false when that leaves the field's range.
    [[nodiscard]] SLOP_GPU auto moved(u32& q, u32 at, u32 steps, u32 move, u32 top) -> bool {
        const i32 v = static_cast<i32>((q >> (8 * at)) & 0xFFu) + static_cast<i32>((steps >> (2 * move)) & 3u) - 1;
        q = (q & ~(0xFFu << (8 * at))) | ((static_cast<u32>(v) & 0xFFu) << (8 * at));
        return v >= 0 && v <= static_cast<i32>(top);
    }

    // The climb of one subset, of at most N pixels (without Unit always 16: the sums are in the order of the pixels).
    template<u32 M, bool Unit, bool Opaque, u32 N>
    struct SubsetClimb {
        using I = ModeInfo<M>;
        static_assert(Unit || N == 16);
        static constexpr bool with_alpha = I::alpha_bits != 0;
        static constexpr u32 C = with_alpha && !Opaque ? 4 : 3;
        static constexpr u32 fields = C;  // an opaque block keeps its alpha at 255
        static constexpr u32 steps = fields + I::p_bits;
        static constexpr u32 limit = hill_climb_sweeps * steps;
        static constexpr u32 flips = I::unique ? 2 : 1;

        const KernelParams& p;
        u32 q[2];
        u32 p_pair;  // the p-bits of the two ends
        f32 current;
        bool summit;

        // Loads the pixels of subset r. moves: 4, or 8 with the paired ones.
        SLOP_GPU SubsetClimb(const KernelParams& params, u32 move_count) : p(params), moves(move_count) {}
        SLOP_GPU void start(const u32 (&px)[16], u32 mask, u32 q0, u32 q1, u32 pair) {
            q[0] = q0;
            q[1] = q1;
            p_pair = pair;
            members = mask;
            if constexpr(N < 16) {
                // The subset's pixels first: a pixel goes to the place of its rank among them.
#pragma unroll
                for(u32 j = 0; j < N; ++j) {
                    u32 v = 0;
#pragma unroll
                    for(u32 i = j; i < 16; ++i) { v = ((mask >> i) & 1u) != 0 && static_cast<u32>(__popc(mask & ((1u << i) - 1))) == j ? px[i] : v; }
#pragma unroll
                    for(u32 c = 0; c < C; ++c) { x[c][j] = byte_of(v, c); }
                }
                members = (1u << __popc(mask)) - 1;
            } else {
#pragma unroll
                for(u32 j = 0; j < N; ++j) {
#pragma unroll
                    for(u32 c = 0; c < C; ++c) { x[c][j] = byte_of(px[j], c); }
                }
            }
            step = 0;
            move = -1;
            done = 0;
            quiet = 0;
            changed = false;
            summit = false;
            current = 0.0f;
        }

        // Judges the next move. Move -1 is the candidate as it is, to know its error: the CPU encoder adds up the channel that
        // moves last, so without Unit every step has its own; with it one will do.
        SLOP_GPU auto advance() -> bool {
            u32 to[2] = {q[0], q[1]};
            u32 to_p = p_pair;
            bool possible = true;
            const bool field = step < fields;
            if(move >= 0) {
                if(field) {
                    const bool a = moved(to[0], step, steps_a, static_cast<u32>(move), (1u << I::bits) - 1);
                    const bool b = moved(to[1], step, steps_b, static_cast<u32>(move), (1u << I::bits) - 1);
                    possible = a && b;
                } else {
                    to_p ^= I::unique ? 1u << move : 3u;
                }
            }
            const f32 error = judge(decode_end<M>(to[0], to_p), decode_end<M>(to[1], to_p >> 1));
            if(move < 0) {
                current = error;
            } else if(possible && error < current) {
                current = error;
                q[0] = to[0];
                q[1] = to[1];
                p_pair = to_p;
                changed = true;
            }
            ++move;
            if(move < static_cast<i32>(field ? moves : flips) && over_zero()) { return true; }
            quiet = changed ? 0 : quiet + 1;
            changed = false;
            step = step + 1 == steps ? 0 : step + 1;
            move = Unit ? 0 : -1;
            ++done;
            summit = quiet >= steps || !over_zero();
            return !summit && done < limit;
        }

    private:
        u32 moves;
        u32 members;
        u32 step;
        i32 move;
        u32 done;
        u32 quiet;
        bool changed;
        f32 x[C][N];

        // Whether there is any error left. (Unit: `current` is less the sum of the pixels' squares, so this is not known and only
        // costs the rest of the climb.)
        [[nodiscard]] SLOP_GPU auto over_zero() const -> bool { return Unit || current > 0.0f; }

        [[nodiscard]] SLOP_GPU auto judge(u32 from, u32 to) const -> f32 {
            Ends e[4];
#pragma unroll
            for(u32 c = 0; c < (with_alpha ? 4 : 3); ++c) { e[c] = ends_of(from, to, c); }
            const f32(&weights)[16] = index_weights.w[I::index_bits - 2];
            f32 low[N];
#pragma unroll
            for(u32 j = 0; j < N; ++j) { low[j] = no_error; }
#pragma unroll 1
            for(u32 k = 0; k < I::entries; ++k) {
                f32 entry[4];
#pragma unroll
                for(u32 c = 0; c < (with_alpha ? 4 : 3); ++c) { entry[c] = entry_of(e[c], weights[k]); }
                if constexpr(Unit) {
                    f32 constant = 0.0f;
                    f32 slope[4];
#pragma unroll
                    for(u32 c = 0; c < C; ++c) {
                        const f32 weighted = p.w[c] * entry[c];
                        constant = fmaf(weighted, entry[c], constant);
                        slope[c] = -2.0f * weighted;
                    }
                    if constexpr(with_alpha && Opaque) {
                        const f32 d = entry[3] - 255.0f;
                        constant = fmaf(p.w[3] * d, d, constant);
                    }
#pragma unroll
                    for(u32 j = 0; j < N; ++j) {
                        f32 t = constant;
#pragma unroll
                        for(u32 c = 0; c < C; ++c) { t = fmaf(slope[c], x[c][j], t); }
                        low[j] = fminf(low[j], t);
                    }
                } else {
#pragma unroll
                    for(u32 j = 0; j < N; ++j) {
                        f32 rest = 0.0f;
                        f32 last = 0.0f;
#pragma unroll
                        for(u32 c = 0; c < (with_alpha ? 4 : 3); ++c) {
                            f32 d = entry[c] - 255.0f;
                            if constexpr(!Opaque) {
                                d = entry[c] - x[c % C][j];
                            } else {
                                if(c < 3) { d = entry[c] - x[c % C][j]; }
                            }
                            const f32 t = p.w[c] * (d * d);
                            rest = c == step ? rest : rest + t;
                            last = c == step ? t : last;
                        }
                        const f32 t = rest + last;
                        low[j] = t < low[j] ? t : low[j];
                    }
                }
            }
            if constexpr(Unit) {
                f32 sum = 0.0f;
#pragma unroll
                for(u32 j = 0; j < N; ++j) { sum = sum + (((members >> j) & 1u) != 0 ? low[j] : 0.0f); }
                return sum;
            } else {
                return sum16([&](u32 j) { return ((members >> j) & 1u) != 0 ? low[j] : 0.0f; });
            }
        }
    };

    // The climb of a candidate in modes 4 and 5. (Rounded errors: pixel by pixel, as the CPU encoder adds them up.)
    template<bool Unit>
    struct SplitClimb {
        static constexpr u32 limit = hill_climb_sweeps * 4;

        const KernelParams& p;
        Rotated<Unit> f;
        u32 q[2];
        f32 error;
        u32 turned;  // the part of the fields whose ends the last move kept swapped, to put the anchor in order
        bool improved;
        bool summit;

        SLOP_GPU SplitClimb(const KernelParams& params, u32 move_count) : p(params), moves(move_count) {}
        SLOP_GPU void start(const u32 (&px)[16], const Packed& c) {
            mode = c.mode();
            const u32 isel = (c.a.x >> 10) & 1u;
            bits[0] = colour_bits(mode, isel);
            bits[1] = scalar_bits(mode, isel);
            f.set(p, px, (c.a.x >> 8) & 3u);
            q[0] = c.a.y;
            q[1] = c.a.z;
            error = c.error();
            turned = 0;
            improved = false;
            summit = false;
            step = 0;
            // The two parts' errors first.
            phase = 0;
            move = 0;
            done = 0;
            quiet = 0;
            changed = false;
        }

        SLOP_GPU auto advance() -> bool {
            // Phase 0 and 1: the errors of the colour fields and of the alpha field, pixel by pixel; then the moves.
            const bool scalar = phase < 2 ? phase == 1 : step == 3;
            u32 to[2] = {q[0], q[1]};
            bool possible = true;
            if(phase == 2) {
                const u32 top = (1u << (mode == 4 ? (scalar ? 6 : 5) : (scalar ? 8 : 7))) - 1;
                const bool a = moved(to[0], step, steps_a, move, top);
                const bool b = moved(to[1], step, steps_b, move, top);
                possible = a && b;
            }
            f32 each[16];
            bool upper;
            judge(scalar, decode_split(mode, to[0]), decode_split(mode, to[1]), each, upper);
            if(phase < 2) {
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    part[0][i] = scalar ? part[0][i] : each[i];
                    part[1][i] = scalar ? each[i] : part[1][i];
                }
                ++phase;
                return true;
            }
            const f32 sum = sum16([&](u32 i) { return (scalar ? part[0][i] : each[i]) + (scalar ? each[i] : part[1][i]); });
            if(possible && sum < error) {
                error = sum;
                const u32 own = scalar ? 0xFF000000u : 0x00FFFFFFu;
                turned = upper ? own : 0u;
                q[0] = (to[0] & ~turned) | (to[1] & turned);
                q[1] = (to[1] & ~turned) | (to[0] & turned);
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    part[0][i] = scalar ? part[0][i] : each[i];
                    part[1][i] = scalar ? each[i] : part[1][i];
                }
                changed = true;
                improved = true;
            }
            ++move;
            if(move < moves) { return true; }
            quiet = changed ? 0 : quiet + 1;
            changed = false;
            step = (step + 1) & 3u;
            move = 0;
            ++done;
            summit = quiet >= 4 || !(error > 0.0f);
            return !summit && done < limit;
        }

    private:
        u32 moves;
        u32 mode;
        u32 bits[2];
        u32 phase;
        u32 step;
        u32 move;
        u32 done;
        u32 quiet;
        bool changed;
        f32 part[2][16];

        // Each pixel's error in the colour fields or in the alpha field, and whether pixel 0's index is in the upper half.
        SLOP_GPU void judge(bool scalar, u32 from, u32 to, f32 (&each)[16], bool& upper) const {
            const u32 width = scalar ? bits[1] : bits[0];
            Ends e[3];
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                e[c] = ends_of(from, to, c);
                const Ends own = ends_of(from, to, 3);
                if(scalar) { e[c] = own; }
            }
            const f32 w[3] = {scalar ? f.w[3] : f.w[0], scalar ? 0.0f : f.w[1], scalar ? 0.0f : f.w[2]};
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { each[i] = no_error; }
            f32 lower = 0.0f;
#pragma unroll 1
            for(u32 k = 0; k < 1u << width; ++k) {
                if(k == 1u << (width - 1)) { lower = each[0]; }
                const f32 weight = index_weights.w[width - 2][k];
                f32 entry[3];
#pragma unroll
                for(u32 c = 0; c < 3; ++c) { entry[c] = entry_of(e[c], weight); }
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    const f32 d0 = entry[0] - (scalar ? f.x[3][i] : f.x[0][i]);
                    const f32 d1 = entry[1] - f.x[1][i];
                    const f32 d2 = entry[2] - f.x[2][i];
                    const f32 t = ((w[0] * (d0 * d0)) + (w[1] * (d1 * d1))) + (w[2] * (d2 * d2));
                    each[i] = t < each[i] ? t : each[i];
                }
            }
            upper = each[0] < lower;
        }
    };

    // With Unit the errors are exact, so that of the part that moves decides, less the sum of its pixels' squares. The next four moves
    // are judged at once, all from where the climb is: they differ in one channel, and share the others. The first that lowers the
    // error is kept; the ones after it are judged again from there.
    template<>
    struct SplitClimb<true> {
        static constexpr u32 limit = hill_climb_sweeps * 4;
        static constexpr u32 at_once = 4;

        const KernelParams& p;
        Rotated<true> f;
        u32 q[2];
        u32 turned;  // the part of the fields whose ends the last move kept swapped, to put the anchor in order
        bool improved;
        bool summit;

        SLOP_GPU SplitClimb(const KernelParams& params, u32 move_count) : p(params), moves(move_count) {}
        SLOP_GPU void start(const u32 (&px)[16], const Packed& c) {
            mode = c.mode();
            const u32 isel = (c.a.x >> 10) & 1u;
            bits[0] = colour_bits(mode, isel);
            bits[1] = scalar_bits(mode, isel);
            f.set(p, px, (c.a.x >> 8) & 3u);
            q[0] = c.a.y;
            q[1] = c.a.z;
            // The first four "moves" stay where they are: the part's error.
            current = no_error;
            other = no_error;
            turned = 0;
            step = 0;
            move = 0;
            done = 0;
            quiet = 0;
            changed = false;
            improved = false;
            summit = false;
        }

        SLOP_GPU auto advance() -> bool {
            const bool scalar = step == 3;
            const u32 width = scalar ? bits[1] : bits[0];
            const u32 top = (1u << (mode == 4 ? (scalar ? 6 : 5) : (scalar ? 8 : 7))) - 1;
            const bool known = current != no_error;
            u32 to[at_once][2];
            bool possible[at_once];
            Ends moving[at_once];
#pragma unroll
            for(u32 v = 0; v < at_once; ++v) {
                to[v][0] = q[0];
                to[v][1] = q[1];
                possible[v] = v == 0;
                if(known) {
                    const bool a = moved(to[v][0], step, steps_a, move + v, top);
                    const bool b = moved(to[v][1], step, steps_b, move + v, top);
                    possible[v] = a && b && move + v < moves;
                }
                moving[v] = ends_of(decode_split(mode, to[v][0]) >> (8 * step), decode_split(mode, to[v][1]) >> (8 * step), 0);
            }
            // The channels that do not move (none with the alpha field).
            const u32 from = decode_split(mode, q[0]);
            const u32 till = decode_split(mode, q[1]);
            Ends rest[3];
            f32 w[3];
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                rest[c] = ends_of(from, till, c);
                w[c] = scalar || c == step ? 0.0f : f.w[c];
            }
            const f32 own_w = step == 0 ? f.w[0] : (step == 1 ? f.w[1] : (step == 2 ? f.w[2] : f.w[3]));
            f32 sum[at_once] = {0.0f, 0.0f, 0.0f, 0.0f};
            bool upper[at_once];
            // Half the pixels at a time.
#pragma unroll
            for(u32 half = 0; half < 16; half += 8) {
                f32 x[8];
                f32 low[at_once][8];
                f32 lower[at_once];
#pragma unroll
                for(u32 i = 0; i < 8; ++i) {
                    x[i] = step == 0 ? f.x[0][half + i] : (step == 1 ? f.x[1][half + i] : (step == 2 ? f.x[2][half + i] : f.x[3][half + i]));
#pragma unroll
                    for(u32 v = 0; v < at_once; ++v) { low[v][i] = no_error; }
                }
#pragma unroll 1
                for(u32 k = 0; k < 1u << width; ++k) {
                    const f32 weight = index_weights.w[width - 2][k];
                    if(half == 0 && k == 1u << (width - 1)) {
#pragma unroll
                        for(u32 v = 0; v < at_once; ++v) { lower[v] = low[v][0]; }
                    }
                    f32 constant = 0.0f;
                    f32 slope[3];
#pragma unroll
                    for(u32 c = 0; c < 3; ++c) {
                        const f32 entry = entry_of(rest[c], weight);
                        const f32 weighted = w[c] * entry;
                        constant = fmaf(weighted, entry, constant);
                        slope[c] = -2.0f * weighted;
                    }
                    f32 own_constant[at_once];
                    f32 own_slope[at_once];
#pragma unroll
                    for(u32 v = 0; v < at_once; ++v) {
                        const f32 entry = entry_of(moving[v], weight);
                        const f32 weighted = own_w * entry;
                        own_constant[v] = fmaf(weighted, entry, constant);
                        own_slope[v] = -2.0f * weighted;
                    }
#pragma unroll
                    for(u32 i = 0; i < 8; ++i) {
                        const f32 others = fmaf(slope[2], f.x[2][half + i], fmaf(slope[1], f.x[1][half + i], slope[0] * f.x[0][half + i]));
#pragma unroll
                        for(u32 v = 0; v < at_once; ++v) { low[v][i] = fminf(low[v][i], fmaf(own_slope[v], x[i], own_constant[v]) + others); }
                    }
                }
#pragma unroll
                for(u32 v = 0; v < at_once; ++v) {
                    if(half == 0) { upper[v] = low[v][0] < lower[v]; }
#pragma unroll
                    for(u32 i = 0; i < 8; ++i) { sum[v] = sum[v] + low[v][i]; }
                }
            }
            if(!known) {
                current = sum[0];
                return true;
            }
            u32 kept = at_once;
#pragma unroll
            for(u32 v = at_once; v-- > 0;) { kept = possible[v] && sum[v] < current ? v : kept; }
            if(kept < at_once) {
                u32 q0 = 0;
                u32 q1 = 0;
                bool turn = false;
#pragma unroll
                for(u32 v = 0; v < at_once; ++v) {
                    if(v != kept) { continue; }
                    q0 = to[v][0];
                    q1 = to[v][1];
                    turn = upper[v];
                    current = sum[v];
                }
                // The anchor in order again.
                turned = turn ? (scalar ? 0xFF000000u : 0x00FFFFFFu) : 0u;
                q[0] = (q0 & ~turned) | (q1 & turned);
                q[1] = (q1 & ~turned) | (q0 & turned);
                changed = true;
                improved = true;
                move += kept + 1;
            } else {
                move += at_once;
            }
            if(move < moves) { return true; }
            quiet = changed ? 0 : quiet + 1;
            changed = false;
            // (The three colour steps share their error.)
            if(step >= 2) { swap(); }
            step = (step + 1) & 3u;
            move = 0;
            ++done;
            summit = quiet >= 4;
            return !summit && done < limit;
        }

    private:
        u32 moves;
        u32 mode;
        u32 bits[2];
        u32 step;
        u32 move;
        u32 done;
        u32 quiet;
        bool changed;
        f32 current;         // the error of the part that moves; no_error: still to be judged
        f32 other;           // and of the part that does not

        SLOP_GPU void swap() {
            const f32 t = current;
            current = other;
            other = t;
        }
    };
}
