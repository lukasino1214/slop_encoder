#pragma once

// The hill climbs of the BC6H encoder on the GPU (bc6h.cpp's climbed): each field of a candidate moved by one step, alone or with
// the other end's, while that lowers the error. A thread climbs one candidate after another. The threads of a warp work on the
// same channel and move at the same time, whatever region and sweep their climbs are in.
//
// ChannelClimb   without channel weights, and from an error of up to 2^24. Then every error that can be accepted is an integer
//                that a float holds, a move changes the error by just what it changes its region's, and that decides.
// RoundedClimb   the others. The sums round, and there are two of them as in the CPU encoder: a move is first compared by its
//                region's error with the moving channel's part added last, and then by the block's as it is for any candidate.
//
// Both have: start(), a candidate as the passes keep it; advance(), all moves of a region, false when that was the last one; then
// `summit`, whether that is because it is a local optimum, `improved`, and the candidate again.

#include "bc6h_block.cuh"

namespace slop::detail::bc6h::gpu {
    static_assert(high_pairs != 0);  // all climbs have the paired moves

    // The steps of the moves' two fields, plus 1, 2 bits each: a alone, b alone, both. The first one is no move: move -1 is the
    // candidate as it is, to know its error.
    constexpr u32 climb_moves = 8;
    constexpr u32 steps_a = 1u | (0u << 2) | (2u << 4) | (1u << 6) | (1u << 8) | (2u << 10) | (0u << 12) | (2u << 14) | (0u << 16);
    constexpr u32 steps_b = 1u | (1u << 2) | (1u << 4) | (0u << 6) | (2u << 8) | (2u << 10) | (0u << 12) | (0u << 14) | (2u << 16);
    [[nodiscard]] SLOP_GPU auto step_of(u32 steps, i32 move) -> f32 { return to_float(static_cast<i32>((steps >> (2 * move + 2)) & 3u) - 1); }
    [[nodiscard]] SLOP_GPU auto in_reach(f32 delta, f32 limit) -> bool { return delta >= -limit && delta < limit; }

    // What a climb has from its candidate, and gives back.
    template<bool Signed, u32 Regions>
    struct ClimbState {
        ModeData m;
        f32 q[2 * Regions][3];  // with the ends as they are after the anchors' swaps
        bool swap[2];           // the swaps of the last move that was kept
        u32 mode;
        u32 shape;
        f32 error;
        u32 sweep;
        u32 region;
        bool changed[2];   // in the last sweep
        bool changing[2];  // in this one
        bool improved;
        bool summit;

        SLOP_GPU void set(uint4 v, uint4 w) {
            if constexpr(Regions == 1) {
                const One c = unpack_one<Signed>(v, w.w);
                set(0, c.q[0], c.q[1], c.swap);
                swap[1] = false;
                mode = c.mode;
                shape = 0;
                error = c.error;
            } else {
                const Two c = unpack_two<Signed>(v, w);
                set(0, c.q[0], c.q[1], c.swap[0]);
                set(1, c.q[2], c.q[3], c.swap[1]);
                mode = c.mode;
                shape = c.shape;
                error = c.error;
            }
            m = mode_data<Signed>(mode);
            sweep = 0;
            region = 0;
            changed[0] = true;
            changed[1] = Regions == 2;
            changing[0] = false;
            changing[1] = false;
            improved = false;
            summit = true;
        }
        SLOP_GPU void set(u32 r, const f32 (&a)[3], const f32 (&b)[3], bool swapped) {
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                q[2 * r][c] = swapped ? b[c] : a[c];
                q[2 * r + 1][c] = swapped ? a[c] : b[c];
            }
            swap[r] = swapped;
        }

        // After the last channel of a region: whether there is more to do.
        SLOP_GPU auto next_region() -> bool {
            // The next region that changed in the last sweep. The other one failed every move already.
            if(Regions == 2 && region == 0 && changed[1]) {
                region = 1;
                return true;
            }
            if(!(changing[0] || changing[1])) { return false; }
            if(++sweep == hill_climb_sweeps) {
                summit = false;
                return false;
            }
#pragma unroll
            for(u32 r = 0; r < 2; ++r) {
                changed[r] = changing[r];
                changing[r] = false;
            }
            region = changed[0] ? 0 : 1;
            return true;
        }

        // Whether the ends a and b of the region in a channel are inside the fields' range and the deltas' reach, the other region
        // having these.
        [[nodiscard]] SLOP_GPU auto fits(f32 a, f32 b, f32 other_a, f32 other_b, f32 limit) const -> bool {
            const f32 lowest = Signed ? -m.top : 0.0f;
            const bool second = Regions == 2 && region == 1;
            const f32 base = second ? other_a : a;
            const bool inside = a >= lowest && a <= m.top && b >= lowest && b <= m.top && in_reach(b - base, limit);
            return inside && (Regions == 1 || (in_reach((second ? a : other_a) - base, limit) && in_reach(other_b - base, limit)));
        }
        // Whether the deltas are in reach with region 0's ends swapped: b is the base.
        [[nodiscard]] static SLOP_GPU auto fits_swapped(f32 a, f32 b, f32 other_a, f32 other_b, f32 limit) -> bool {
            return in_reach(a - b, limit) && (Regions == 1 || (in_reach(other_a - b, limit) && in_reach(other_b - b, limit)));
        }
        // The current region's fields and the other one's (or the same again).
        SLOP_GPU void get(f32 (&own)[2][3], f32 (&other)[2][3]) const {
            const bool second = Regions == 2 && region == 1;
#pragma unroll
            for(u32 e = 0; e < 2; ++e) {
#pragma unroll
                for(u32 c = 0; c < 3; ++c) {
                    own[e][c] = second ? q[2 * Regions - 2 + e][c] : q[e][c];
                    other[e][c] = second ? q[e][c] : q[2 * Regions - 2 + e][c];
                }
            }
        }
        // The current region's fields after moves that were kept; whether the last one swapped the ends.
        SLOP_GPU void put(const f32 (&own)[2][3], bool swapped) {
            const bool second = Regions == 2 && region == 1;
#pragma unroll
            for(u32 e = 0; e < 2; ++e) {
#pragma unroll
                for(u32 c = 0; c < 3; ++c) {
                    if(second) {
                        q[2 * Regions - 2 + e][c] = own[e][c];
                    } else {
                        q[e][c] = own[e][c];
                    }
                }
            }
            improved = true;
            changing[0] = changing[0] || !second;
            changing[1] = changing[1] || second;
            swap[0] = !second && swapped;
            swap[1] = second && swapped;
        }

        // The candidate as it was judged last (its swaps undone), and the rest of it (meta_of), with no time.
        [[nodiscard]] SLOP_GPU auto first_words() const -> uint4 { return words(0, __float_as_uint(error)); }
        [[nodiscard]] SLOP_GPU auto second_words(u32 meta) const -> uint4 { return words(Regions - 1, meta); }
        [[nodiscard]] SLOP_GPU auto words(u32 r, u32 last) const -> uint4 {
            f32 a[3];
            f32 b[3];
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                a[c] = swap[r] ? q[2 * r + 1][c] : q[2 * r][c];
                b[c] = swap[r] ? q[2 * r][c] : q[2 * r + 1][c];
            }
            return pack(a, b, last);
        }
        [[nodiscard]] SLOP_GPU auto meta() const -> u32 { return mode | (shape << 4) | (swap[0] ? 1u << 9 : 0u) | (Regions == 2 && swap[1] ? 1u << 10 : 0u); }
    };

    // ---- Exact errors ----

    // A channel's moves at a time: they leave the other channels as they are, so what these add to the errors is worked out only
    // once. The whole warp is at the same move. Pixels: the most pixels of a region (8: only shapes with two halves).
    template<bool Signed, u32 Regions, u32 Pixels>
    struct ChannelClimb : ClimbState<Signed, Regions> {
        using State = ClimbState<Signed, Regions>;
        using State::m, State::q, State::shape, State::error, State::region;
        static constexpr u32 entries = Regions == 1 ? 16 : 8;

        // What there is per channel (also q and m.limit) goes round as the climb goes through the channels: the current one is
        // the first.
        f32 origin[3];
        f32 far[3];          // the greatest distance of a pixel to the origin
        f32 x[3][16];        // one region: twice the pixels, less the origin
        f32 xx[4];           // and the sums of their squared distances to it, for 4 pixels each
        Kept* kept;          // two regions: the pixels less the origin (does not go round)
        f32 part[2];         // the regions' errors
        bool fresh;          // part is still to be worked out

        explicit SLOP_GPU ChannelClimb(const KernelParams&, Kept* pixels) : kept{pixels} {}

        SLOP_GPU void start(const Source& source, const KernelParams& params, u32 b, uint4 v, uint4 w) {
            Block<Signed, false> block{params};
            block.load(source, b);
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                origin[c] = block.origin[c];
                far[c] = block.far[c];
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    if constexpr(Regions == 1) {
                        x[c][i] = 2.0f * block.x[c][i];
                    } else {
                        kept->at[i][c] = block.x[c][i];
                    }
                }
            }
            if constexpr(Regions == 1) {
#pragma unroll
                for(u32 g = 0; g < 4; ++g) { xx[g] = block.xx[g]; }
            }
            State::set(v, w);
            part[0] = error;
            part[1] = 0.0f;
            fresh = Regions == 2;
        }

        // Goes round the channels.
        static SLOP_GPU void turn(f32 (&v)[3]) {
            const f32 first = v[0];
            v[0] = v[1];
            v[1] = v[2];
            v[2] = first;
        }
        SLOP_GPU void turn() {
            turn(origin);
            turn(far);
            turn(m.limit);
#pragma unroll
            for(auto& end : q) { turn(end); }
            if constexpr(Regions == 1) {
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    const f32 first = x[0][i];
                    x[0][i] = x[1][i];
                    x[1][i] = x[2][i];
                    x[2][i] = first;
                }
            }
        }

        SLOP_GPU auto advance() -> bool {
#pragma unroll 1
            for(u32 channel = 0; channel < 3; ++channel) {
                visit(channel);
                turn();
            }
            return error != 0.0f && State::next_region();
        }

        // Judges the channel's moves one after another, and keeps those that are better.
        SLOP_GPU void visit(u32 channel) {
            f32 own[2][3];
            f32 other[2][3];
            State::get(own, other);
            // Whether the deltas in the other channels stay in reach with the region's ends swapped.
            bool swaps = true;
            // The other channels' entries.
            f32 entry[2][entries];
#pragma unroll
            for(u32 c = 1; c < 3; ++c) {
                swaps = swaps && State::fits_swapped(own[0][c], own[1][c], other[0][c], other[1][c], m.limit[c]);
                f32 a;
                f32 d;
                channel_ends<Signed>(own[0][c], own[1][c], m, a, d);
#pragma unroll
                for(u32 k = 0; k < entries; ++k) { entry[c - 1][k] = channel_entry<Signed>(a, d, weight(k), origin[c]); }
            }
            if constexpr(Regions == 1) {
                // The entries' squared distance to the origin in these channels.
                f32 square[entries];
#pragma unroll
                for(u32 k = 0; k < entries; ++k) { square[k] = __fmaf_rn(entry[0][k], entry[0][k], entry[1][k] * entry[1][k]); }
                // Whether |entry|^2 - 2 x . entry, and the sum of it for 4 pixels, are exact for all errors that count: as in
                // Block::near, with some more for the steps.
                const f32 t1 = fmaxf(fabsf(entry[0][0]), fabsf(entry[0][entries - 1])) + far[1];
                const f32 t2 = fmaxf(fabsf(entry[1][0]), fabsf(entry[1][entries - 1])) + far[2];
                f32 a;
                f32 d;
                channel_ends<Signed>(own[0][0], own[1][0], m, a, d);
                const f32 t0 = fmaxf(fabsf(channel_entry<Signed>(a, d, 0.0f, origin[0])), fabsf(channel_entry<Signed>(a, d, 1.0f, origin[0]))) + far[0] + 10.0f * m.step;
                const bool narrow = __fmaf_rn(t0, t0, __fmaf_rn(t1, t1, t2 * t2)) <= 16700000.0f && fmaxf(fmaxf(error, fmaxf(xx[0], xx[1])), fmaxf(xx[2], xx[3])) <= unit;
                if(whole_warp(narrow)) {
                    moves(own, other, swaps, [&](u32 k, f32 e, f32 (&all)[Pixels]) {
                        const f32 both = __fmaf_rn(e, e, square[k]);
#pragma unroll
                        for(u32 i = 0; i < Pixels; ++i) { all[i] = __fmaf_rn(-x[0][i], e, __fmaf_rn(-x[1][i], entry[0][k], __fmaf_rn(-x[2][i], entry[1][k], both))); }
                    }, [&](const f32 (&low)[Pixels]) {
                        f32 sum[4];
#pragma unroll
                        for(u32 g = 0; g < 4; ++g) { sum[g] = ((low[4 * g] + low[4 * g + 1]) + (low[4 * g + 2] + low[4 * g + 3])) + xx[g]; }
                        return (sum[0] + sum[1]) + (sum[2] + sum[3]);
                    });
                } else {
                    moves(own, other, swaps, [&](u32 k, f32 e, f32 (&all)[Pixels]) {
#pragma unroll
                        for(u32 i = 0; i < Pixels; ++i) {
                            const f32 d0 = __fmaf_rn(x[0][i], -0.5f, e);
                            const f32 d1 = __fmaf_rn(x[1][i], -0.5f, entry[0][k]);
                            const f32 d2 = __fmaf_rn(x[2][i], -0.5f, entry[1][k]);
                            all[i] = __fmaf_rn(d0, d0, __fmaf_rn(d1, d1, d2 * d2));
                        }
                    }, [&](const f32 (&low)[Pixels]) { return Block<Signed, false>::sum16(low); });
                }
            } else {
                // Only the region's own pixels: their values in this channel, and what the others add to their distances.
                const bool large = slot_data.large[shape] == region;
                const u32 count = large ? slot_data.count[shape] : 16 - slot_data.count[shape];
                const u64 slots = slot_data.pixel[shape];
                f32 here[Pixels];
                f32 in[Pixels];  // 1: there is such a pixel, 0: there is not
                f32 rest[entries][Pixels];
                const auto after = [channel](u32 c) { return channel + c < 3 ? channel + c : channel + c - 3; };
#pragma unroll
                for(u32 i = 0; i < Pixels; ++i) {
                    // (From the region's anchor on, which is in the first or the last slot.)
                    const u32 from = static_cast<u32>(slots >> (4 * (large ? i : 15 - i))) & 15u;
                    const f32(&pixel)[3] = kept->at[from];
                    here[i] = pixel[channel];
                    in[i] = i < count ? 1.0f : 0.0f;
                    const f32 x1 = pixel[after(1)];
                    const f32 x2 = pixel[after(2)];
#pragma unroll
                    for(u32 k = 0; k < entries; ++k) {
                        const f32 d1 = x1 - entry[0][k];
                        const f32 d2 = x2 - entry[1][k];
                        rest[k][i] = __fmaf_rn(d1, d1, d2 * d2);
                    }
                }
                moves(own, other, swaps, [&](u32 k, f32 e, f32 (&all)[Pixels]) {
#pragma unroll
                    for(u32 i = 0; i < Pixels; ++i) {
                        const f32 d = here[i] - e;
                        all[i] = __fmaf_rn(d, d, rest[k][i]);
                    }
                }, [&](const f32 (&low)[Pixels]) {
                    // (Every region has 3 pixels.)
                    f32 total = low[0] + low[1] + low[2];
#pragma unroll
                    for(u32 i = 3; i < Pixels; ++i) { total = Pixels == 8 ? total + low[i] : __fmaf_rn(low[i], in[i], total); }
                    return total;
                });
            }
        }

        [[nodiscard]] static SLOP_GPU auto weight(u32 k) -> f32 { return Regions == 1 ? index_weights.one[k] : index_weights.two[k]; }

        // The moves, given how to get the pixels' distances to entry k, whose value in this channel is e, and the error from their
        // least distances.
        template<class Distances, class Total>
        SLOP_GPU void moves(const f32 (&own)[2][3], const f32 (&other)[2][3], bool swaps, const Distances& distances, const Total& total_of) {
            const bool second = Regions == 2 && region == 1;
            f32 a = own[0][0];
            f32 b = own[1][0];
            f32 least = second ? part[1] : part[0];
            bool flipped = false;  // the ends are swapped, but not in what was worked out before
            bool swapped = false;
            bool kept = false;
#pragma unroll 1
            for(i32 move = Regions == 1 || whole_warp(!fresh) ? 0 : -1; move < static_cast<i32>(climb_moves); ++move) {
                const f32 to_a = a + step_of(steps_a, move);
                const f32 to_b = b + step_of(steps_b, move);
                f32 from;
                f32 d;
                channel_ends<Signed>(flipped ? to_b : to_a, flipped ? to_a : to_b, m, from, d);
                f32 low[Pixels];
                f32 lower = 0.0f;  // the anchor's least distance to the lower half of the entries; low[0]: to the upper one
#pragma unroll
                for(u32 k = 0; k < entries; ++k) {
                    if(k == entries / 2) { lower = low[0]; }
                    f32 all[Pixels];
                    distances(k, channel_entry<Signed>(from, d, weight(k), origin[0]), all);
#pragma unroll
                    for(u32 i = 0; i < Pixels; ++i) { low[i] = k == 0 || (k == entries / 2 && i == 0) ? all[i] : fminf(all[i], low[i]); }
                }
                const bool upper = flipped ? lower < low[0] : low[0] < lower;
                low[0] = fminf(low[0], lower);
                const f32 total = total_of(low);
                if(Regions == 2 && move < 0) {
                    if(fresh) {
                        least = total;
                        part[0] = total;
                        part[1] = error - total;
                        fresh = false;
                    }
                    continue;
                }
                const bool may_swap = second || ((flipped || swaps) && State::fits_swapped(to_a, to_b, other[0][0], other[1][0], m.limit[0]));
                if(total < least && State::fits(to_a, to_b, other[0][0], other[1][0], m.limit[0]) && (!upper || may_swap)) {
                    least = total;
                    a = upper ? to_b : to_a;
                    b = upper ? to_a : to_b;
                    flipped = flipped != upper;
                    swapped = upper;
                    kept = true;
                }
            }
            if(!kept) { return; }
            f32 now[2][3];
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                now[0][c] = c == 0 ? a : (flipped ? own[1][c] : own[0][c]);
                now[1][c] = c == 0 ? b : (flipped ? own[0][c] : own[1][c]);
            }
            State::put(now, swapped);
            part[0] = second ? part[0] : least;
            part[1] = second ? least : part[1];
            error = part[0] + part[1];
        }
    };

    // ---- Rounded errors ----

    template<bool Signed, bool Weighted, u32 Regions>
    struct RoundedClimb : ClimbState<Signed, Regions> {
        using State = ClimbState<Signed, Regions>;
        using State::m, State::shape, State::error, State::region;
        static constexpr u32 entries = Regions == 1 ? 16 : 8;
        static constexpr u32 judged = Regions == 1 ? 16 : 17;  // pixels; for two regions the anchor again, last

        const KernelParams& p;
        Kept* kept;       // two regions: the pixels
        f32 x[3][16];     // one region: likewise
        f32 origin[3];
        f32 each[16];     // two regions: the pixels' errors
        u32 mask;         // the pixels of region 1
        u32 anchor;       // its anchor

        explicit SLOP_GPU RoundedClimb(const KernelParams& params, Kept* pixels) : p{params}, kept{pixels} {}

        SLOP_GPU void start(const Source& source, const KernelParams&, u32 b, uint4 v, uint4 w) {
            Block<Signed, Weighted> block{p, kept};
            block.load(source, b);
            State::set(v, w);
#pragma unroll
            for(u32 c = 0; c < 3; ++c) {
                origin[c] = block.origin[c];
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { x[c][i] = block.x[c][i]; }
            }
            if constexpr(Regions == 2) {
                block.keep();
                mask = shape_data.mask[shape];
                anchor = shape_data.anchor[shape];
                // The errors as they are.
#pragma unroll
                for(f32& e : each) { e = 0.0f; }
#pragma unroll 1
                for(u32 r = 0; r < 2; ++r) {
                    region = r;
                    f32 own[2][3];
                    f32 other[2][3];
                    State::get(own, other);
                    f32 y[3][judged];
                    pixels(y);
                    Sums sums;
                    judge<2>(own, y, sums);
#pragma unroll
                    for(u32 i = 0; i < 16; ++i) { each[i] = sums.each[i]; }
                }
                region = 0;
            }
        }

        SLOP_GPU auto advance() -> bool {
            [&]<u32... C>(std::integer_sequence<u32, C...>) { (visit<C>(), ...); }(std::make_integer_sequence<u32, 3>{});
            return error != 0.0f && State::next_region();
        }

        // Whether pixel i is in the current region.
        [[nodiscard]] SLOP_GPU auto inside(u32 i) const -> bool { return ((mask >> i) & 1u) == region; }
        // The pixels to judge.
        SLOP_GPU void pixels(f32 (&y)[3][judged]) const {
#pragma unroll
            for(u32 i = 0; i < judged; ++i) {
                const u32 at = i < 16 ? i : (region == 1 ? anchor : 0);
#pragma unroll
                for(u32 c = 0; c < 3; ++c) {
                    if constexpr(Regions == 1) {
                        y[c][i] = x[c][i];
                    } else {
                        y[c][i] = kept->at[at][c];
                    }
                }
            }
        }

        // The errors of the current region with other ends: its own, the parts of channel `Last` added last; the block's as
        // it is judged; and whether the anchor is in the upper half.
        struct Sums {
            f32 screen;
            f32 error;
            bool upper;
            f32 each[16];
        };
        template<u32 Last>
        SLOP_GPU void judge(const f32 (&own)[2][3], const f32 (&y)[3][judged], Sums& sums) const {
            Ends ends;
#pragma unroll
            for(u32 c = 0; c < 3; ++c) { channel_ends<Signed>(own[0][c], own[1][c], m, ends.a[c], ends.d[c]); }
            f32 low[2][judged];  // in either order
            f32 lower = 0.0f;
#pragma unroll
            for(u32 i = 0; i < judged; ++i) {
                low[0][i] = infinity;
                low[1][i] = infinity;
            }
#pragma unroll
            for(u32 h = 0; h < 2; ++h) {
#pragma unroll 1
                for(u32 k = 0; k < entries / 2; ++k) {
                    const f32 w = (Regions == 1 ? index_weights.one : index_weights.two)[h * (entries / 2) + k];
                    f32 e[3];
#pragma unroll
                    for(u32 c = 0; c < 3; ++c) { e[c] = channel_entry<Signed>(ends.a[c], ends.d[c], w, origin[c]); }
#pragma unroll
                    for(u32 i = 0; i < judged; ++i) {
                        f32 t[3];
#pragma unroll
                        for(u32 c = 0; c < 3; ++c) {
                            const f32 d = e[c] - y[c][i];
                            t[c] = Weighted ? p.w[c] * (d * d) : d * d;
                        }
                        const f32 all = (t[0] + t[1]) + t[2];
                        low[1][i] = fminf(all, low[1][i]);
                        if constexpr(Last != 2) { low[0][i] = fminf((t[Last == 0 ? 1 : 0] + t[2]) + t[Last], low[0][i]); }
                    }
                }
                if(h == 0) { lower = low[1][judged == 16 ? 0 : 16]; }
            }
            sums.upper = low[1][judged == 16 ? 0 : 16] < lower;
            const f32(&screened)[judged] = low[Last == 2 ? 1 : 0];
            if constexpr(Regions == 1) {
                sums.screen = Block<Signed, Weighted>::sum16(screened);
                sums.error = Block<Signed, Weighted>::sum16(low[1]);
            } else {
                f32 v[16];
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    v[i] = inside(i) ? screened[i] : 0.0f;
                    sums.each[i] = inside(i) ? low[1][i] : each[i];
                }
                sums.screen = Block<Signed, Weighted>::sum16(v);
                sums.error = Block<Signed, Weighted>::sum16(sums.each);
            }
        }

        // Judges the moves of channel C one after another, and keeps those that are better.
        template<u32 C>
        SLOP_GPU void visit() {
            f32 own[2][3];
            f32 other[2][3];
            State::get(own, other);
            f32 y[3][judged];
            pixels(y);
            f32 current = 0.0f;
            bool swapped = false;
            bool changed = false;
#pragma unroll 1
            for(i32 move = -1; move < static_cast<i32>(climb_moves); ++move) {
                f32 to[2][3];
                bool swaps = true;
#pragma unroll
                for(u32 c = 0; c < 3; ++c) {
                    to[0][c] = own[0][c] + (c == C ? step_of(steps_a, move) : 0.0f);
                    to[1][c] = own[1][c] + (c == C ? step_of(steps_b, move) : 0.0f);
                    swaps = swaps && State::fits_swapped(to[0][c], to[1][c], other[0][c], other[1][c], m.limit[c]);
                }
                Sums sums;
                judge<C>(to, y, sums);
                if(move < 0) {
                    current = sums.screen;
                    continue;
                }
                if(!State::fits(to[0][C], to[1][C], other[0][C], other[1][C], m.limit[C]) || !(sums.screen < current) || !(sums.error < error)) { continue; }
                if(sums.upper && !swaps && !(Regions == 2 && region == 1)) { continue; }
                error = sums.error;
                current = sums.screen;
                swapped = sums.upper;
                changed = true;
#pragma unroll
                for(u32 c = 0; c < 3; ++c) {
                    own[0][c] = swapped ? to[1][c] : to[0][c];
                    own[1][c] = swapped ? to[0][c] : to[1][c];
                }
#pragma unroll
                for(u32 i = 0; i < (Regions == 2 ? 16 : 0); ++i) { each[i] = sums.each[i]; }
            }
            if(changed) { State::put(own, swapped); }
        }
    };
}
