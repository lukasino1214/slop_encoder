#pragma once

// One channel of a block on the GPU: the channel encoder of src/bc4_kernel.hpp written for a thread instead of a vector,
// without the region search (bc4_search.cuh). The stages, their order and what they do are described there and in bc4.hpp.
//
// The errors are the same integers, computed another way: a value's nearest palette entry follows from its position between
// the endpoints, rounded, instead of from a comparison with every entry (Line). All of it is float arithmetic on integers
// small enough to be exact, or with a margin that is checked at compile time.

#include "common.cuh"

#include "bc4_tuning.hpp"

namespace slop::detail::bc4::gpu {
    using namespace slop::detail::gpu;

    constexpr f32 infinity = std::numeric_limits<f32>::infinity();

    // Adding this to a float of less than 2^22 rounds it to an integer, which is then in the low bits of the sum.
    constexpr f32 bias = 12582912.0f;  // 1.5 * 2^23
    constexpr u32 bias_bits = 0x4B400000u;
    [[nodiscard]] SLOP_GPU auto to_float(i32 small) -> f32 { return __uint_as_float(bias_bits + static_cast<u32>(small)) - bias; }
    [[nodiscard]] SLOP_GPU auto to_int(f32 biased) -> i32 { return static_cast<i32>(__float_as_uint(biased) - bias_bits); }

    struct Params {
        i32 max_value;  // 255, or 254 for SNORM (values stored as v + 127)
        bool snorm;
        Quality tier;
    };

    // ---- The nearest palette entry ----

    // An endpoint pair's palette runs from e0 (position 0) to e1 (position 7 in the 8-value mode, 5 in the 6-value mode),
    // evenly but for the rounding of the entries; e0 > e1 is the 8-value mode. The 6-value mode's fixed 0 and max entries
    // are apart from this.
    constexpr auto steps_of(bool eight) -> i32 { return eight ? 7 : 5; }

    // The distance of position t from e0, for the span d = |e0 - e1|.
    constexpr auto distance_of(bool eight, i32 d, i32 t) -> i32 {
        if(t == 0) { return 0; }
        if(t == steps_of(eight)) { return d; }
        return static_cast<i32>(((eight ? w6[t - 1] : w4[t - 1]) * static_cast<u32>(d) + 32768u) >> 16);
    }

    // The position of the entry nearest to a value at distance w from e0, the first position where two are as near, is the
    // integer nearest to w steps / d + c with a c that depends on the mode and on d: here c / steps (0 for d = 0).
    struct Offsets {
        f32 v[2][256];
    };
    constexpr auto make_offsets() -> Offsets {
        Offsets o{};
        for(i32 mode = 0; mode < 2; ++mode) {
            const i32 steps = steps_of(mode == 1);
            for(i32 d = 1; d < 256; ++d) {
                // The last distance whose position is t: w steps / d + c is below t + 1/2 for it and above for the next one.
                double least = -1e9;
                double most = 1e9;
                for(i32 t = 0; t < steps; ++t) {
                    const i32 last = (distance_of(mode == 1, d, t) + distance_of(mode == 1, d, t + 1)) / 2;
                    const double below = t + 0.5 - static_cast<double>(last * steps) / d;
                    const double above = t + 0.5 - static_cast<double>((last + 1) * steps) / d;
                    most = below < most ? below : most;
                    least = above > least ? above : least;
                }
                o.v[mode][d] = most - least > 0.0039 ? static_cast<f32>((least + most) / 2 / steps) : std::numeric_limits<f32>::quiet_NaN();
            }
        }
        return o;
    }
    __device__ constexpr Offsets offsets = make_offsets();
    // Every span has such a c, with a margin far above the rounding errors of the floats; and the distances are t d / steps,
    // rounded.
    static_assert([] {
        constexpr Offsets o = make_offsets();
        for(i32 mode = 0; mode < 2; ++mode) {
            const i32 steps = steps_of(mode == 1);
            for(i32 d = 0; d < 256; ++d) {
                if(!(o.v[mode][d] > -1.0f && o.v[mode][d] < 1.0f)) { return false; }
                for(i32 t = 0; t <= steps; ++t) {
                    if(distance_of(mode == 1, d, t) != (2 * t * d + steps) / (2 * steps)) { return false; }
                }
            }
        }
        return true;
    }());

    // Without them (Exact false) a value near the middle of two entries may go to either: their distances to it then round to the
    // same integer, so that is enough for the errors, and needs no table.
    struct Line {
        f32 slope;   // 1 / (e1 - e0)
        f32 origin;
        f32 steps;
        f32 unit;    // the palette's step, from e0 to e1
        f32 start;   // e0 + bias
        f32 end;     // e1

        SLOP_GPU Line(i32 e0, i32 e1, bool exact) {
            const bool eight = e0 > e1;
            const f32 a = to_float(e0);
            const f32 b = to_float(e1);
            const f32 d = b - a;
            slope = 0.0f;
            // (Not an exact reciprocal; the margin of the offsets covers that.)
            if(e0 != e1) { asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(slope) : "f"(d)); }
            origin = -a * slope;
            if(exact) { origin = __fmaf_rn(-a, slope, offsets.v[eight ? 1 : 0][abs(e0 - e1)]); }
            steps = eight ? 7.0f : 5.0f;
            unit = d * (eight ? 1.0f / 7.0f : 1.0f / 5.0f);
            start = a + bias;
            // Position `steps` has index 1, so e1 is before the other entries but e0 where two are as near (never for d = 0).
            end = e0 != e1 ? b : infinity;
        }
    };

    // ---- One channel ----

    // A pair and its error (infinity: none yet).
    struct Pair {
        i32 e0;
        i32 e1;
        f32 error;
    };

    // SNORM bytes to the encoder's values, four at a time: v + 127, with -128 read as -127.
    [[nodiscard]] SLOP_GPU auto snorm_values(u32 bytes) -> u32 {
        const u32 v = bytes ^ 0x80808080u;
        return v - (((((v & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | v) >> 7) & 0x01010101u);  // less 1 where not 0
    }

    // The hill climb's moves of an endpoint, two bits each: hill_climb_moves[k][end] + 1.
    constexpr auto pack_moves(u32 end) -> u32 {
        u32 bits = 0;
        for(u32 k = 0; k < 8; ++k) { bits |= static_cast<u32>(hill_climb_moves[k][end] + 1) << (2 * k); }
        return bits;
    }
    constexpr u32 moves0 = pack_moves(0);
    constexpr u32 moves1 = pack_moves(1);

    // Batcher's odd-even merge sort of 16 values: the pairs to put in order.
    struct Network {
        u32 low[63];
        u32 high[63];
        u32 count;
    };
    constexpr auto make_network() -> Network {
        Network n{};
        for(u32 size = 1; size < 16; size *= 2) {
            for(u32 k = size; k > 0; k /= 2) {
                for(u32 j = k % size; j + k < 16; j += 2 * k) {
                    for(u32 i = j; i < j + k && i + k < 16; ++i) {
                        if(i / (2 * size) != (i + k) / (2 * size)) { continue; }
                        n.low[n.count] = i;
                        n.high[n.count++] = i + k;
                    }
                }
            }
        }
        return n;
    }
    constexpr Network network = make_network();

    struct Channel {
        const Params& p;
        f32 v[16];       // the values
        f32 biased[16];  // and with the bias added
        Pair best8;      // the best pair of the 8-value mode (e0 > e1)
        Pair best6;      // and of the 6-value mode
        bool eight;      // which of them is the best of both

        SLOP_GPU explicit Channel(const Params& params) : p{params} {}

        // Channel `channel` of a block's pixels (load_block, through snorm_values for SNORM).
        SLOP_GPU void load(const u32 (&pixels)[16], u32 channel) {
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { set(i, __byte_perm(pixels[i], bias_bits, 0x7650u | channel)); }
        }
        // 16 values as bytes.
        SLOP_GPU void load(const uint4& bytes) {
            const u32 words[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { set(i, __byte_perm(words[i / 4], bias_bits, 0x7650u | (i % 4))); }
        }
        SLOP_GPU void set(u32 i, u32 bits) {
            biased[i] = __uint_as_float(bits);
            v[i] = biased[i] - bias;
        }

        // (By value: a reference to either would put the channel into memory.)
        [[nodiscard]] SLOP_GPU auto best() const -> Pair { return {eight ? best8.e0 : best6.e0, eight ? best8.e1 : best6.e1, eight ? best8.error : best6.error}; }
        // Whether a later stage could still improve it.
        [[nodiscard]] SLOP_GPU auto alive() const -> bool { return best().error != 0.0f; }

        // The position of value i's nearest entry of the line, and what it misses the entry by.
        SLOP_GPU auto fit(const Line& line, u32 i, f32& miss) const -> f32 {
            const f32 x = __saturatef(__fmaf_rn(v[i], line.slope, line.origin));
            const f32 t = __fmaf_rn(x, line.steps, bias) - bias;
            miss = biased[i] - __fmaf_rn(t, line.unit, line.start);
            return t;
        }
        // The same with ties as the encoder's: to the lowest index.
        SLOP_GPU auto fit_index(const Line& line, u32 i, f32& miss) const -> f32 {
            const f32 t = fit(line, i, miss);
            return fabsf(v[i] - line.end) <= fabsf(miss) ? line.steps : t;
        }
        // The distance to the nearer of the 6-value mode's fixed entries.
        [[nodiscard]] SLOP_GPU auto fixed(u32 i) const -> f32 { return fminf(v[i], to_float(p.max_value) - v[i]); }

        // The decoded error of a pair.
        [[nodiscard]] SLOP_GPU auto error_of(i32 e0, i32 e1) const -> f32 {
            const Line line{e0, e1, false};
            f32 sum = 0.0f;
            if(e0 > e1) {
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    f32 miss;
                    (void)fit(line, i, miss);
                    sum = __fmaf_rn(miss, miss, sum);
                }
            } else {
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    f32 miss;
                    (void)fit(line, i, miss);
                    miss = fminf(fabsf(miss), fixed(i));
                    sum = __fmaf_rn(miss, miss, sum);
                }
            }
            return sum;
        }

        // Takes a pair where it is better than the best of its mode, and of both. (The best of both is the best of its mode,
        // so it is enough to know which.)
        SLOP_GPU void judge(i32 e0, i32 e1, f32 error) {
            const bool mode = e0 > e1;
            if(error < best().error) { eight = mode; }
            if(mode) {
                if(error < best8.error) { best8 = {e0, e1, error}; }
            } else {
                if(error < best6.error) { best6 = {e0, e1, error}; }
            }
        }
        SLOP_GPU void consider(i32 e0, i32 e1) { judge(e0, e1, error_of(e0, e1)); }

        SLOP_GPU void realtime() {
            f32 least = biased[0];
            f32 most = biased[0];
#pragma unroll
            for(u32 i = 1; i < 16; ++i) {
                least = fminf(least, biased[i]);
                most = fmaxf(most, biased[i]);
            }
            const i32 lo = to_int(least);
            const i32 hi = to_int(most);
            best8 = {hi, lo, infinity};
            best6 = {lo, lo, infinity};
            eight = false;
            if(lo == hi) {
                best6.error = 0.0f;
                return;
            }
            // The box, and the box pulled in by a 24th of the range at both ends.
            const i32 inset = ((hi - lo + 12) * inset_multiplier) >> 16;
#pragma unroll 1
            for(i32 in = 0; in <= inset; in += max(inset, 1)) { consider(hi - in, lo + in); }
            // For blocks with a 0 or max value, the 6-value mode on the range of the others.
            if((lo == 0 || hi == p.max_value) && alive()) {
                i32 inner_lo;
                i32 inner_hi;
                inner_range(inner_lo, inner_hi);
                if(inner_lo <= inner_hi) { consider(inner_lo, inner_hi); }
            }
        }

        // The range of the values other than 0 and max_value (empty: low above high).
        SLOP_GPU void inner_range(i32& low, i32& high) const {
            const f32 top = to_float(p.max_value) + bias;
            f32 least = top;
            f32 most = bias;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                least = fminf(least, biased[i] == bias ? top : biased[i]);
                most = fmaxf(most, biased[i] == top ? bias : biased[i]);
            }
            low = to_int(least);
            high = to_int(most);
        }

        // One least-squares pass from the best pair of a mode. Returns whether it lowered that mode's best error.
        template<bool Eight>
        SLOP_GPU auto refine() -> bool {
            const Pair start = Eight ? best8 : best6;
            if(!(start.error < infinity)) { return false; }
            constexpr i32 steps = steps_of(Eight);
            // Sums over the pixels that are not on a fixed entry, with the bias added: of 1, of the position t (the weight of
            // e1), t^2, v and t v.
            f32 n = Eight ? bias + 16.0f : bias;
            f32 t1 = bias;
            f32 t2 = bias;
            f32 v1 = bias;
            f32 tv = bias;
            {
                const Line line{start.e0, start.e1, true};
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    f32 miss;
                    f32 t = fit_index(line, i, miss);
                    f32 value = v[i];
                    if constexpr(!Eight) {
                        const bool on = fabsf(miss) <= fixed(i);
                        t = on ? t : 0.0f;
                        value = on ? value : 0.0f;
                        n = n + (on ? 1.0f : 0.0f);
                    }
                    t1 = t1 + t;
                    t2 = __fmaf_rn(t, t, t2);
                    v1 = v1 + value;
                    tv = __fmaf_rn(t, value, tv);
                }
            }
            const i32 c = to_int(t2);                                          // sum t^2
            const i32 b = steps * to_int(t1) - c;                              // sum (steps - t) t
            const i32 a = steps * steps * to_int(n) - steps * to_int(t1) - b;  // sum (steps - t)^2
            const i32 y = to_int(tv);                                          // sum t v
            const i32 x = steps * to_int(v1) - y;                              // sum (steps - t) v
            const i32 det = a * c - b * b;
            if(det == 0) { return false; }
            // e0 = steps (x c - y b) / det, e1 = steps (a y - b x) / det, rounded down and up. The division must be the CPU's.
            const f32 divisor = static_cast<f32>(det);
            const f32 limit = to_float(p.max_value + 1);
            const auto floor_of = [&](i32 numerator) {
                const f32 q = static_cast<f32>(numerator) / divisor;
                return to_int(__fadd_rd(fminf(fmaxf(q, -1.0f), limit), bias));
            };
            const i32 f0 = floor_of(steps * (x * c - y * b));
            const i32 f1 = floor_of(steps * (a * y - b * x));
#pragma unroll 1
            for(i32 k = 0; k < 4; ++k) { consider(min(max(f0 + (k & 1), 0), p.max_value), min(max(f1 + (k >> 1), 0), p.max_value)); }
            return (Eight ? best8 : best6).error < start.error;
        }

        SLOP_GPU void fast() {
            (void)refine<true>();
            if(alive()) { (void)refine<false>(); }
        }

        // Balanced and up: the least-squares passes of a stage.
        SLOP_GPU void refine_modes() {
#pragma unroll 1
            for(u32 pass = 0; pass < refine_passes; ++pass) {
                if(!alive() || !refine<true>()) { break; }
            }
#pragma unroll 1
            for(u32 pass = 0; pass < refine_passes; ++pass) {
                if(!alive() || !refine<false>()) { break; }
            }
        }

        // +-1 steps of either or both endpoints from the best pair, in a fixed order, while one lowers the error.
        SLOP_GPU void hill_climb() {
#pragma unroll 1
            for(u32 step = 0; step < hill_climb_steps && alive(); ++step) {
                const Pair start = best();
#pragma unroll 1
                for(u32 k = 0; k < 8; ++k) {
                    const i32 a = start.e0 + static_cast<i32>((moves0 >> (2 * k)) & 3u) - 1;
                    const i32 b = start.e1 + static_cast<i32>((moves1 >> (2 * k)) & 3u) - 1;
                    if(a >= 0 && a <= p.max_value && b >= 0 && b <= p.max_value) { consider(a, b); }
                }
                if(!(best().error < start.error)) { break; }
            }
        }

        // The block of the best pair, for values in the order of the pixels.
        [[nodiscard]] SLOP_GPU auto store() const -> uint2 {
            const Pair pair = best();
            const Line line{pair.e0, pair.e1, true};
            // The positions, 3 bits per pixel: 24 bits, as many as a float holds. The 6-value mode's as if of the 8-value mode's
            // positions with the same index: e1 at 7, the fixed entries (indices 6 and 7) at 5 and 6.
            u32 low = 0;
            u32 high = 0;
#pragma unroll 1
            for(u32 half = 0; half < 2; ++half) {
                f32 bits = 0.0f;
#pragma unroll
                for(u32 k = 0; k < 8; ++k) {
                    const u32 i = 7 - k;
                    const f32 value = half == 0 ? v[i] : v[i + 8];
                    const f32 with_bias = half == 0 ? biased[i] : biased[i + 8];
                    const f32 x = __saturatef(__fmaf_rn(value, line.slope, line.origin));
                    f32 t = __fmaf_rn(x, line.steps, bias) - bias;
                    const f32 miss = fabsf(with_bias - __fmaf_rn(t, line.unit, line.start));
                    if(fabsf(value - line.end) <= miss) { t = 7.0f; }
                    if(!eight) {
                        const f32 above = to_float(p.max_value) - value;
                        if(value < miss) { t = 5.0f; }
                        if(above < fminf(miss, value)) { t = 6.0f; }
                    }
                    bits = __fmaf_rn(bits, 8.0f, t);
                }
                // From positions to indices: 0 to 0, 7 to 1, t to t + 1. That is t + 1 modulo 8 with 0 and 1 swapped.
                const u32 t = static_cast<u32>(bits);
                const u32 next = ((t & 033333333u) + 011111111u) ^ (t & 044444444u);
                low = high;
                high = next ^ (~((next >> 1) | (next >> 2)) & 011111111u);
            }
            const u32 stored = p.snorm ? 127u : 0u;
            const u32 e0 = (static_cast<u32>(pair.e0) - stored) & 0xFFu;
            const u32 e1 = (static_cast<u32>(pair.e1) - stored) & 0xFFu;
            return make_uint2(e0 | (e1 << 8) | (low << 16), (low >> 16) | (high << 8));
        }

        // ---- Between the passes ----

        // The pairs' errors as bits of their floats, where bit 31 of the first says that the best is the 8-value mode's.
        [[nodiscard]] SLOP_GPU auto save() const -> uint4 {
            const u32 ends = static_cast<u32>(best8.e0) | (static_cast<u32>(best8.e1) << 8) | (static_cast<u32>(best6.e0) << 16) | (static_cast<u32>(best6.e1) << 24);
            return make_uint4(ends, __float_as_uint(best8.error) | (eight ? 0x80000000u : 0u), __float_as_uint(best6.error), 0);
        }
        SLOP_GPU void restore(const uint4& s) {
            best8 = {static_cast<i32>(s.x & 0xFFu), static_cast<i32>((s.x >> 8) & 0xFFu), __uint_as_float(s.y & 0x7FFFFFFFu)};
            best6 = {static_cast<i32>((s.x >> 16) & 0xFFu), static_cast<i32>(s.x >> 24), __uint_as_float(s.z)};
            eight = (s.y >> 31) != 0;
        }

        // The values in ascending order, as bytes.
        [[nodiscard]] SLOP_GPU auto sort() const -> uint4 {
            f32 x[16];
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { x[i] = biased[i]; }
            sort_from<0>(x);
            const auto word = [&](u32 i) {
                const auto bits = [&](u32 k) { return __float_as_uint(x[k]); };
                return __byte_perm(__byte_perm(bits(i), bits(i + 1), 0x0040u), __byte_perm(bits(i + 2), bits(i + 3), 0x0040u), 0x5410u);
            };
            return make_uint4(word(0), word(4), word(8), word(12));
        }
        // The sorting network from pair K on. (A recursion, because a loop that is not unrolled would index the values and so put
        // them into memory.)
        template<u32 K>
        static SLOP_GPU void sort_from(f32 (&x)[16]) {
            if constexpr(K < network.count) {
                constexpr u32 i = network.low[K];
                constexpr u32 j = network.high[K];
                const f32 a = x[i];
                const f32 b = x[j];
                x[i] = fminf(a, b);
                x[j] = fmaxf(a, b);
                sort_from<K + 1>(x);
            }
        }
    };
}
