#pragma once

// One block of the colour encoder on the GPU: src/bc1_kernel.hpp written for a thread instead of a vector. The stages,
// their order and what they do are described there; here are the differences.
//
// Both encoders must give the same bytes, so a float operation that decides something is the same operation in the same
// order as there (and the compiler may not fuse any, see cmake/cuda.cmake). Where this code computes something another way,
// the result is an integer both ways, small enough to be exact in a float.

#include "common.cuh"

#include "bc1.hpp"
#include "bc1_tables.hpp"

namespace slop::detail::bc1::gpu {
    constexpr f32 infinity = std::numeric_limits<f32>::infinity();

    // ---- Tuning: the values of src/bc1_kernel.hpp ----
    constexpr u32 power_iterations = 3;
    constexpr u32 realtime_iterations = 2;
    constexpr i32 refine_radius = 1;
    constexpr u32 fast_iterations = 2;
    constexpr u32 three_color_iterations = 2;
    constexpr u32 split_iterations = 2;
    constexpr f32 cluster_gate = 0.5f;
    constexpr f32 flat_gate = 4.0f;
    constexpr u32 production_rounds = 2;
    constexpr u32 production_splits = 4;
    constexpr u32 hill_climb_steps = 32;

    [[nodiscard]] constexpr auto max_field(u32 channel) -> i32 { return channel == 1 ? 63 : 31; }

    // Per channel and 8-bit value: third0 | third1 << 8 | half0 << 16 | half1 << 24 (bc1_tables.hpp).
    struct SolidTables {
        u32 v[3][256];
    };
    constexpr auto make_solid_tables() -> SolidTables {
        SolidTables t{};
        for(u32 c = 0; c < 3; ++c) {
            for(u32 v = 0; v < 256; ++v) {
                t.v[c][v] = static_cast<u32>(wide_tables.third0[c][v]) | (static_cast<u32>(wide_tables.third1[c][v]) << 8) | (static_cast<u32>(wide_tables.half0[c][v]) << 16) |
                    (static_cast<u32>(wide_tables.half1[c][v]) << 24);
            }
        }
        return t;
    }
    __device__ constexpr SolidTables solid_tables = make_solid_tables();

    [[nodiscard]] SLOP_GPU auto pack565(const i32 (&q)[3]) -> u32 { return static_cast<u32>((q[0] << 11) | (q[1] << 5) | q[2]); }
    [[nodiscard]] SLOP_GPU auto clamp_i(i32 v, i32 lo, i32 hi) -> i32 { return min(max(v, lo), hi); }
    [[nodiscard]] SLOP_GPU auto index_at(u32 packed, u32 i) -> u32 { return (packed >> (2 * i)) & 3u; }

    // Bit i of v to bit 2i, and back.
    [[nodiscard]] SLOP_GPU auto spread_bits(u32 v) -> u32 {
        v = (v | (v << 8)) & 0x00FF00FFu;
        v = (v | (v << 4)) & 0x0F0F0F0Fu;
        v = (v | (v << 2)) & 0x33333333u;
        return (v | (v << 1)) & 0x55555555u;
    }
    [[nodiscard]] SLOP_GPU auto gather_bits(u32 v) -> u32 {
        v &= 0x55555555u;
        v = (v | (v >> 1)) & 0x33333333u;
        v = (v | (v >> 2)) & 0x0F0F0F0Fu;
        v = (v | (v >> 4)) & 0x00FF00FFu;
        return (v | (v >> 8)) & 0xFFFFu;
    }

    // Endpoints with their exact error and the nearest palette entry of each pixel (linear order: 0 is q0, the last is q1).
    struct Solution {
        i32 q0[3] = {0, 0, 0};
        i32 q1[3] = {0, 0, 0};
        i32 colors = 0;  // of the palette: 4, 3, or 1 (4-colour mode with equal endpoints)
        f32 error = infinity;
        u32 index = 0;
    };

    // expand(c, q) is q * 255 / 31 (or 63) rounded to the nearest integer, also with the factor as a float.
    [[nodiscard]] constexpr auto expansion(u32 channel) -> f32 { return 255.0f / static_cast<f32>(max_field(channel)); }
    constexpr auto expands_by_rounding() -> bool {
        for(u32 c = 0; c < 2; ++c) {
            for(i32 q = 0; q <= max_field(c); ++q) {
                if(static_cast<i32>(static_cast<double>(q) * static_cast<double>(expansion(c)) + 0.5) != expand(c, q)) { return false; }
            }
        }
        return true;
    }
    static_assert(expands_by_rounding());

    // 1 / v as IEEE division gives it, for v from 2^-14 to 2^14 (all of them compared): the hardware's approximation and one
    // Newton step, which is what the compiler emits for a division next to the code for the other values.
    [[nodiscard]] SLOP_GPU auto reciprocal(f32 v) -> f32 {
        f32 a;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(a) : "f"(v));
        return __fmaf_rn(a, -__fmaf_rn(v, a, -1.0f), a);
    }

    // Error of the least squares endpoints a, b for cluster moments with a and b snapped to the 565 grid, up to a
    // constant (the weighted sum of the squared colours). Infinite when the moments are degenerate.
    [[nodiscard]] SLOP_GPU auto split_error(const KernelParams& p, f32 aa, f32 ab, f32 bb, const f32 (&ax)[3], const f32 (&bx)[3]) -> f32 {
        const f32 det = aa * bb - ab * ab;
        if(!(det > 1e-4f)) { return infinity; }
        const f32 inv = reciprocal(det);
        f32 e = 0;
        for(u32 c = 0; c < 3; ++c) {
            // To the nearest 565 field and back to 8 bits, as floats. The CPU encoder takes the floor of the first and expands
            // the field as expand() does. Adding 2^23 and rounding down is that floor; the fused step takes 2^23 + q to
            // 2^23 + q * 255 / 31, rounded to an integer (expands_by_rounding).
            const f32 to_field = static_cast<f32>(max_field(c)) / 255.0f;
            const f32 m = expansion(c);
            const auto snap = [=](f32 v) {
                const f32 clamped = fminf(fmaxf(v, 0.0f), 255.0f);
                const f32 q = __fadd_rz(clamped * to_field + 0.5f, 8388608.0f);
                return __fmaf_rn(q, m, (1.0f - m) * 8388608.0f) - 8388608.0f;
            };
            const f32 a = snap((bb * ax[c] - ab * bx[c]) * inv);
            const f32 b = snap((aa * bx[c] - ab * ax[c]) * inv);
            const f32 t = aa * a * a + bb * b * b + 2.0f * ab * a * b - 2.0f * a * ax[c] - 2.0f * b * bx[c];
            e = e + p.w[c] * t;  // (1 * t is t)
        }
        return e;
    }

    // A split of the sorted points into clusters: [0, i), [i, j), [j, last), [last, n) for 4 colours; [0, i),
    // [i, last), [last, n) for 3 (j is 0). As one number that orders splits of equal error as the CPU encoder does: the
    // smallest cluster end last first, then i, then j.
    [[nodiscard]] SLOP_GPU auto split_key(u32 i, u32 j, u32 last) -> u32 { return (last << 10) | (i << 5) | j; }

    // split_error of clusters with these sums (x, y, z: the colours, w: the number of pixels); x2 only for 4 colours.
    template<u32 Colors>
    [[nodiscard]] SLOP_GPU auto split_score(const KernelParams& p, const float4& c0, const float4& c1, const float4& c2, const float4& c3) -> f32 {
        constexpr f32 third1 = 1.0f / 3.0f;
        constexpr f32 third2 = 2.0f / 3.0f;
        const f32 x0[3] = {c0.x, c0.y, c0.z};
        const f32 x1[3] = {c1.x, c1.y, c1.z};
        const f32 x2[3] = {c2.x, c2.y, c2.z};
        const f32 x3[3] = {c3.x, c3.y, c3.z};
        f32 ax[3];
        f32 bx[3];
        f32 aa;
        f32 bb;
        f32 ab;
        if constexpr(Colors == 3) {
            aa = c0.w + 0.25f * c1.w;
            bb = c3.w + 0.25f * c1.w;
            ab = 0.25f * c1.w;
            for(u32 c = 0; c < 3; ++c) {
                ax[c] = x0[c] + 0.5f * x1[c];
                bx[c] = x3[c] + 0.5f * x1[c];
            }
        } else {
            aa = c0.w + (4.0f / 9.0f) * c1.w + (1.0f / 9.0f) * c2.w;
            bb = c3.w + (1.0f / 9.0f) * c1.w + (4.0f / 9.0f) * c2.w;
            ab = (2.0f / 9.0f) * (c1.w + c2.w);
            for(u32 c = 0; c < 3; ++c) {
                ax[c] = x0[c] + third2 * x1[c] + third1 * x2[c];
                bx[c] = x3[c] + third1 * x1[c] + third2 * x2[c];
            }
        }
        return split_error(p, aa, ab, bb, ax, bx);
    }

    // The direction between the least squares endpoints of pixel indices: where Production sorts for its second round. axis
    // when every pixel is on one index.
    SLOP_GPU void split_axis(const KernelParams& p, const u32 (&rgba)[16], u32 opaque, u32 index, i32 colors, const f32 (&axis)[3], f32 (&direction)[3]) {
        f32 aa = 0;
        f32 ab = 0;
        f32 bb = 0;
        f32 ax[3] = {0, 0, 0};
        f32 bx[3] = {0, 0, 0};
        const f32 step = colors == 4 ? 1.0f / 3.0f : 0.5f;
        for(u32 i = 0; i < 16; ++i) {
            if(((opaque >> i) & 1u) == 0) { continue; }
            const f32 t = static_cast<f32>(index_at(index, i)) * step;
            const f32 u = 1.0f - t;
            aa = aa + u * u;
            ab = ab + u * t;
            bb = bb + t * t;
            for(u32 c = 0; c < 3; ++c) {
                const f32 x = static_cast<f32>((rgba[i] >> (8 * c)) & 0xFFu);
                ax[c] = ax[c] + u * x;
                bx[c] = bx[c] + t * x;
            }
        }
        const f32 det = aa * bb - ab * ab;
        const bool usable = det > 1e-4f;
        for(u32 c = 0; c < 3; ++c) {
            const f32 a = (bb * ax[c] - ab * bx[c]) / det;
            const f32 b = (aa * bx[c] - ab * ax[c]) / det;
            direction[c] = usable ? (b - a) * p.scale[c] : axis[c];
        }
    }

    // The direction of a solution's endpoints, unless they are equal.
    SLOP_GPU void best_direction(const KernelParams& p, const Solution& best, f32 (&direction)[3]) {
        f32 d[3];
        for(u32 c = 0; c < 3; ++c) { d[c] = static_cast<f32>(expand(c, best.q1[c]) - expand(c, best.q0[c])) * p.scale[c]; }
        if(d[0] == 0.0f && d[1] == 0.0f && d[2] == 0.0f) { return; }
        for(u32 c = 0; c < 3; ++c) { direction[c] = d[c]; }
    }

    // What the blocks are:
    //   opaque       BC1 without transparent pixels.
    //   transparent  BC1 where pixels may be transparent, those with less alpha than alpha_threshold; the others are the counted
    //                ones.
    //   half         the colour half of BC2 and BC3 (four_color_only on the CPU). Alpha does not matter, and decoders always read
    //                it in the 4-colour mode, whatever the order of the endpoints, and also where they are equal.
    enum class Kind : u32 { opaque, transparent, half };

    // Integer: the weights are small integers (KernelParams::integer_weights).
    template<bool Integer, Kind K>
    struct Block {
        static constexpr bool Alpha = K == Kind::transparent;

        const KernelParams& p;
        u32 rgba[16];
        f32 x[3][16];
        u32 opaque = 0xFFFFu;           // bit i: pixel i counts
        u32 opaque_bits = 0xFFFFFFFFu;  // 3 << 2i
        i32 opaque_count = 16;
        i32 norm = 0;  // Integer: the weighted sum of the squared channels of the counted pixels
        bool valid = true;   // there is a counted pixel
        bool four = true;    // the 4-colour mode is allowed: no pixel is transparent
        bool three = true;   // the 3-colour mode is allowed
        bool solid = false;  // every counted pixel has the same colour
        f32 gate_unit = 0;   // the gates are in units of this: the counted pixels times the weights' sum

        Solution best;
        i32 total[3] = {0, 0, 0};  // the sum of the counted pixels
        f32 mean[3] = {0, 0, 0};
        f32 axis[3] = {1, 1, 1};  // the principal axis
        i32 low[3] = {0, 0, 0};   // the pixels at its ends, as 565 fields
        i32 high[3] = {0, 0, 0};

        SLOP_GPU Block(const KernelParams& params, const u32 (&pixels)[16]) : p{params} {
            if constexpr(Alpha) {
                opaque = 0;
                opaque_bits = 0;
            }
            for(u32 i = 0; i < 16; ++i) {
                rgba[i] = pixels[i];
                for(u32 c = 0; c < 3; ++c) { x[c][i] = static_cast<f32>(channel(c, i)); }
                if constexpr(Alpha) {
                    if((rgba[i] >> 24) >= p.alpha_threshold) {
                        opaque |= 1u << i;
                        opaque_bits |= 3u << (2 * i);
                    }
                }
            }
            if constexpr(Alpha) {
                opaque_count = __popc(opaque);
                valid = opaque != 0;
                four = opaque == 0xFFFFu;
            }
            three = K != Kind::half && (!four || p.allow_three_color);
            gate_unit = static_cast<f32>(opaque_count) * (p.w[0] + p.w[1] + p.w[2]);
            if constexpr(Integer) {
                for(u32 i = 0; i < 16; ++i) {
                    if(counted(i)) { norm += p.iw[0] * channel(0, i) * channel(0, i) + p.iw[1] * channel(1, i) * channel(1, i) + p.iw[2] * channel(2, i) * channel(2, i); }
                }
            }
        }

        [[nodiscard]] SLOP_GPU auto channel(u32 c, u32 i) const -> i32 { return static_cast<i32>((rgba[i] >> (8 * c)) & 0xFFu); }
        [[nodiscard]] SLOP_GPU auto counted(u32 i) const -> bool {
            if constexpr(Alpha) {
                return ((opaque >> i) & 1u) != 0;
            } else {
                return true;
            }
        }
        // Whether the slower stages can improve the block, and whether its error is large enough for a cluster fit.
        [[nodiscard]] SLOP_GPU auto alive() const -> bool { return valid && !solid && !(best.error <= 0.0f); }
        [[nodiscard]] SLOP_GPU auto gated() const -> bool { return alive() && !(best.error <= cluster_gate * gate_unit); }

        SLOP_GPU void consider(const Solution& s) {
            if(s.error < best.error) { best = s; }
        }

        // The sum in the order of the CPU encoder's.
        [[nodiscard]] static SLOP_GPU auto sum16(const f32 (&v)[16]) -> f32 {
            f32 s[8];
            for(u32 i = 0; i < 8; ++i) { s[i] = v[i] + v[i + 8]; }
            for(u32 i = 0; i < 4; ++i) { s[i] = s[i] + s[i + 4]; }
            for(u32 i = 0; i < 2; ++i) { s[i] = s[i] + s[i + 2]; }
            return s[0] + s[1];
        }

        [[nodiscard]] static SLOP_GPU auto quantize(u32 c, f32 value) -> i32 {
            const f32 v = value > 0.0f ? (value < 255.0f ? value : 255.0f) : 0.0f;
            return nearest_field(c, static_cast<i32>(v + 0.5f));
        }

        // The sums fit_endpoints needs, for passes that did not run realtime().
        SLOP_GPU void load_totals() {
            u32 rb = 0;
            u32 g = 0;
            for(u32 i = 0; i < 16; ++i) {
                if(counted(i)) {
                    rb += rgba[i] & 0x00FF00FFu;
                    g += (rgba[i] >> 8) & 0xFFu;
                }
            }
            total[0] = static_cast<i32>(rb & 0xFFFFu);
            total[1] = static_cast<i32>(g);
            total[2] = static_cast<i32>(rb >> 16);
        }

        // ---- Exact evaluation ----

        SLOP_GPU void evaluate(const i32 (&q0)[3], const i32 (&q1)[3], i32 colors, Solution& s) const {
            for(u32 c = 0; c < 3; ++c) {
                s.q0[c] = q0[c];
                s.q1[c] = q1[c];
            }
            if constexpr(K != Kind::half) {
                if(colors == 4 && pack565(q0) == pack565(q1)) { colors = three ? 3 : 1; }
            }
            s.colors = colors;
            // Entries the mode does not have repeat entry 0, which wins the tie.
            f32 e[4][3];
            for(u32 c = 0; c < 3; ++c) {
                const i32 a = expand(c, q0[c]);
                const i32 b = expand(c, q1[c]);
                e[0][c] = static_cast<f32>(a);
                e[1][c] = static_cast<f32>(colors == 4 ? third(c, q0[c] + q0[c] + q1[c]) : (colors == 3 ? half(c, q0[c] + q1[c]) : a));
                e[2][c] = static_cast<f32>(colors == 4 ? third(c, q0[c] + q1[c] + q1[c]) : (colors == 3 ? b : a));
                e[3][c] = static_cast<f32>(colors == 4 ? b : a);
            }
            if constexpr(Integer) {
                // 4 (w . (|e|^2 - 2 x . e)) + k for entry k: 4 times the distance, less the pixel's own 4 w . |x|^2, and the
                // entry in the low bits. Every value and every step is an integer below 2^24, so the fused operations are
                // exact; the least is the nearest entry, the first of equals.
                f32 c0[4];
                f32 m[4][3];
                for(u32 k = 0; k < 4; ++k) {
                    c0[k] = static_cast<f32>(k);
                    for(u32 c = 0; c < 3; ++c) {
                        const f32 we = 4.0f * p.w[c] * e[k][c];
                        c0[k] = __fmaf_rn(we, e[k][c], c0[k]);
                        m[k][c] = -2.0f * we;
                    }
                }
                u32 packed = 0;
                u32 sum = 0;
                for(u32 i = 0; i < 16; ++i) {
                    f32 least = __fmaf_rn(x[2][i], m[0][2], __fmaf_rn(x[1][i], m[0][1], __fmaf_rn(x[0][i], m[0][0], c0[0])));
                    for(u32 k = 1; k < 4; ++k) { least = fminf(least, __fmaf_rn(x[2][i], m[k][2], __fmaf_rn(x[1][i], m[k][1], __fmaf_rn(x[0][i], m[k][0], c0[k])))); }
                    if constexpr(Alpha) {
                        if(!counted(i)) { least = 0.0f; }
                    }
                    // Adding 1.5 * 2^23 leaves the integer in the low bits of the float.
                    const u32 bits = __float_as_uint(least + 12582912.0f);
                    packed = __funnelshift_r(packed, bits, 2);
                    sum += bits;
                }
                const auto entries = static_cast<i32>(__popc(packed & 0x55555555u) + 2 * __popc(packed & 0xAAAAAAAAu));
                const i32 relative = (static_cast<i32>(sum - 16u * 0x4B400000u) - entries) >> 2;
                s.error = static_cast<f32>(relative + norm);
                s.index = packed;
            } else {
                f32 err[16];
                u32 packed = 0;
                for(u32 i = 0; i < 16; ++i) {
                    f32 least = 0;
                    u32 at = 0;
                    for(u32 k = 0; k < 4; ++k) {
                        const f32 d0 = x[0][i] - e[k][0];
                        const f32 d1 = x[1][i] - e[k][1];
                        const f32 d2 = x[2][i] - e[k][2];
                        const f32 d = p.w[0] * d0 * d0 + p.w[1] * d1 * d1 + p.w[2] * d2 * d2;
                        if(k == 0 || d < least) {
                            least = d;
                            at = k;
                        }
                    }
                    packed |= at << (2 * i);
                    err[i] = counted(i) ? least : 0.0f;
                }
                s.error = sum16(err);
                s.index = packed;
            }
        }

        // ---- Endpoints from indices ----

        // The error of n pixels with a sum of two_sum / 2 at the palette value v, up to a constant.
        [[nodiscard]] static SLOP_GPU auto entry_term(i32 v, i32 n, i32 two_sum) -> i32 { return v * (n * v - two_sum); }

        // The best fields of a channel within Radius of q0 and q1, for the pixels of each index (count, sum).
        template<u32 Channel, u32 Colors, i32 Radius>
        static SLOP_GPU void search_channel(const i32 (&count)[4], const i32 (&sum)[4], i32& q0, i32& q1) {
            constexpr i32 side = 2 * Radius + 1;
            constexpr i32 max = max_field(Channel);
            constexpr u32 last = Colors - 1;
            i32 a[side];
            i32 b[side];
            i32 end_a[side];
            i32 end_b[side];
            for(i32 d = 0; d < side; ++d) {
                a[d] = clamp_i(q0 + d - Radius, 0, max);
                b[d] = clamp_i(q1 + d - Radius, 0, max);
                end_a[d] = entry_term(expand(Channel, a[d]), count[0], 2 * sum[0]);
                end_b[d] = entry_term(expand(Channel, b[d]), count[last], 2 * sum[last]);
            }
            i32 least = 0;
            for(i32 m = 0; m < side * side; ++m) {
                const i32 da = m / side;
                const i32 db = m % side;
                i32 v = end_a[da] + end_b[db];
                if constexpr(Colors == 4) {
                    v += entry_term(third(Channel, a[da] + a[da] + b[db]), count[1], 2 * sum[1]);
                    v += entry_term(third(Channel, a[da] + b[db] + b[db]), count[2], 2 * sum[2]);
                } else {
                    v += entry_term(half(Channel, a[da] + b[db]), count[1], 2 * sum[1]);
                }
                if(m == 0 || v < least) {
                    least = v;
                    q0 = a[da];
                    q1 = b[db];
                }
            }
        }

        // The least squares endpoints for pixel indices, then search_channel. False when every pixel is on one index.
        template<u32 Colors, i32 Radius>
        [[nodiscard]] SLOP_GPU auto fit_endpoints(u32 index, i32 (&q0)[3], i32 (&q1)[3]) const -> bool {
            const u32 in = index & opaque_bits;
            u32 rb_lo = 0;
            u32 rb_hi = 0;
            u32 rb_both = 0;
            u32 g_lo = 0;
            u32 g_hi = 0;
            u32 g_both = 0;
            for(u32 i = 0; i < 16; ++i) {
                const u32 rb = rgba[i] & 0x00FF00FFu;
                const u32 g = ((rgba[i] >> 8) & 0xFFu) | 0x10000u;
                const u32 lo = 0u - ((in >> (2 * i)) & 1u);
                const u32 hi = 0u - ((in >> (2 * i + 1)) & 1u);
                rb_lo += rb & lo;
                g_lo += g & lo;
                rb_hi += rb & hi;
                g_hi += g & hi;
                if constexpr(Colors == 4) {
                    rb_both += rb & lo & hi;
                    g_both += g & lo & hi;
                }
            }
            const auto n_lo = static_cast<i32>(g_lo >> 16);
            const auto n_hi = static_cast<i32>(g_hi >> 16);
            const auto n_both = static_cast<i32>(g_both >> 16);
            const i32 s_lo[3] = {static_cast<i32>(rb_lo & 0xFFFFu), static_cast<i32>(g_lo & 0xFFFFu), static_cast<i32>(rb_lo >> 16)};
            const i32 s_hi[3] = {static_cast<i32>(rb_hi & 0xFFFFu), static_cast<i32>(g_hi & 0xFFFFu), static_cast<i32>(rb_hi >> 16)};
            const i32 s_both[3] = {static_cast<i32>(rb_both & 0xFFFFu), static_cast<i32>(g_both & 0xFFFFu), static_cast<i32>(rb_both >> 16)};
            const i32 n[4] = {opaque_count - n_lo - n_hi + n_both, n_lo - n_both, n_hi - n_both, n_both};
            i32 sum[3][4];
            for(u32 c = 0; c < 3; ++c) {
                sum[c][0] = total[c] - s_lo[c] - s_hi[c] + s_both[c];
                sum[c][1] = s_lo[c] - s_both[c];
                sum[c][2] = s_hi[c] - s_both[c];
                sum[c][3] = s_both[c];
            }
            constexpr f32 step = 1.0f / static_cast<f32>(Colors - 1);
            f32 aa = 0;
            f32 ab = 0;
            f32 bb = 0;
            for(u32 k = 0; k < Colors; ++k) {
                const f32 t = static_cast<f32>(k) * step;
                const auto nk = static_cast<f32>(n[k]);
                aa = aa + nk * (1.0f - t) * (1.0f - t);
                ab = ab + nk * (1.0f - t) * t;
                bb = bb + nk * t * t;
            }
            const f32 det = aa * bb - ab * ab;
            if(!(det > 1e-4f)) { return false; }
            const f32 inv = 1.0f / det;
            for(u32 c = 0; c < 3; ++c) {
                f32 ax = 0;
                f32 bx = 0;
                for(u32 k = 0; k < Colors; ++k) {
                    const f32 t = static_cast<f32>(k) * step;
                    ax = ax + (1.0f - t) * static_cast<f32>(sum[c][k]);
                    bx = bx + t * static_cast<f32>(sum[c][k]);
                }
                q0[c] = quantize(c, (bb * ax - ab * bx) * inv);
                q1[c] = quantize(c, (aa * bx - ab * ax) * inv);
            }
            if constexpr(Radius > 0) {
                search_channel<0, Colors, Radius>(n, sum[0], q0[0], q1[0]);
                search_channel<1, Colors, Radius>(n, sum[1], q0[1], q1[1]);
                search_channel<2, Colors, Radius>(n, sum[2], q0[2], q1[2]);
            }
            return true;
        }

        // Fits endpoints to the indices and judges them, for as long as the error falls.
        template<u32 Colors, i32 Radius>
        SLOP_GPU void refine_mode(Solution current, u32 iterations) {
            for(u32 it = 0; it < iterations; ++it) {
                i32 q0[3];
                i32 q1[3];
                if(!fit_endpoints<Colors, Radius>(current.index, q0, q1)) { return; }
                Solution next;
                evaluate(q0, q1, static_cast<i32>(Colors), next);
                if(!(next.error < current.error)) { return; }
                current = next;
                consider(current);
                if(current.error <= 0.0f || current.colors != static_cast<i32>(Colors)) { return; }
            }
        }

        template<i32 Radius>
        SLOP_GPU void refine(const Solution& start, u32 iterations) {
            if(start.colors == 4) {
                refine_mode<4, Radius>(start, iterations);
                return;
            }
            if constexpr(K != Kind::half) {
                if(start.colors == 3) { refine_mode<3, Radius>(start, iterations); }
            }
        }

        // ---- Single colours ----

        SLOP_GPU void solid_candidates(const i32 (&colour)[3]) {
            i32 single[3];
            i32 t0[3];
            i32 t1[3];
            i32 h0[3];
            i32 h1[3];
            for(u32 c = 0; c < 3; ++c) {
                single[c] = nearest_field(c, colour[c]);
                const u32 v = solid_tables.v[c][clamp_i(colour[c], 0, 255)];
                t0[c] = static_cast<i32>(v & 0xFFu);
                t1[c] = static_cast<i32>((v >> 8) & 0xFFu);
                h0[c] = static_cast<i32>((v >> 16) & 0xFFu);
                h1[c] = static_cast<i32>(v >> 24);
            }
            Solution s;
            evaluate(single, single, four ? 4 : 3, s);
            consider(s);
            if(four) {
                // (In BC1 equal endpoints would be another mode.)
                bool pending = K != Kind::half && pack565(t0) == pack565(t1);
                for(u32 c = 0; c < 3; ++c) {
                    const i32 m = t0[c];
                    if(pending && m >= 1 && m + 2 <= max_field(c)) {
                        t0[c] = m - 1;
                        t1[c] = m + 2;
                        pending = false;
                    }
                    if(pending && m >= 2 && m + 1 <= max_field(c)) {
                        t0[c] = m + 1;
                        t1[c] = m - 2;
                        pending = false;
                    }
                }
                evaluate(t0, t1, 4, s);
                consider(s);
            }
            if(three) {
                evaluate(h0, h1, 3, s);
                consider(s);
            }
        }

        // ---- Realtime ----

        SLOP_GPU void principal_axis() {
            i32 s[3] = {0, 0, 0};
            i32 ss[6] = {0, 0, 0, 0, 0, 0};
            for(u32 i = 0; i < 16; ++i) {
                const i32 r = counted(i) ? channel(0, i) : 0;
                const i32 g = counted(i) ? channel(1, i) : 0;
                const i32 b = counted(i) ? channel(2, i) : 0;
                s[0] += r;
                s[1] += g;
                s[2] += b;
                ss[0] += r * r;
                ss[1] += r * g;
                ss[2] += r * b;
                ss[3] += g * g;
                ss[4] += g * b;
                ss[5] += b * b;
            }
            for(u32 c = 0; c < 3; ++c) {
                mean[c] = static_cast<f32>(s[c]) / static_cast<f32>(opaque_count);
                total[c] = s[c];
            }
            constexpr u32 entry[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
            f32 cov[3][3];
            for(u32 a = 0; a < 3; ++a) {
                for(u32 b = 0; b < 3; ++b) { cov[a][b] = static_cast<f32>(opaque_count * ss[entry[a][b]] - s[a] * s[b]) * p.scale[a] * p.scale[b]; }
            }
            f32 largest = cov[0][0];
            const bool one = cov[1][1] > largest;
            if(one) { largest = cov[1][1]; }
            const bool two = cov[2][2] > largest;
            if(two) { largest = cov[2][2]; }
            const bool usable = largest > 0.0f;  // otherwise keep (1, 1, 1)
            const f32 unit = 1.0f / largest;
            for(auto& row : cov) {
                for(f32& e : row) { e = e * unit; }
            }
            f32 v[3];
            for(u32 r = 0; r < 3; ++r) { v[r] = two ? cov[r][2] : (one ? cov[r][1] : cov[r][0]); }
            for(u32 it = 0; it < power_iterations; ++it) {
                f32 next[3];
                for(u32 r = 0; r < 3; ++r) { next[r] = cov[r][0] * v[0] + cov[r][1] * v[1] + cov[r][2] * v[2]; }
                for(u32 r = 0; r < 3; ++r) { v[r] = next[r]; }
            }
            const bool nonzero = fabsf(v[0]) + fabsf(v[1]) + fabsf(v[2]) > 0.0f;
            for(u32 c = 0; c < 3; ++c) { axis[c] = usable && nonzero ? v[c] : 1.0f; }
        }

        SLOP_GPU void realtime() {
            u32 reference = 0;
            for(u32 i = 16; i-- > 0;) {
                if(counted(i)) { reference = rgba[i]; }
            }
            u32 differs = 0;
            for(u32 i = 0; i < 16; ++i) {
                if(counted(i)) { differs |= rgba[i] ^ reference; }
            }
            solid = valid && (differs & 0x00FFFFFFu) == 0;
            if(solid) {
                const i32 colour[3] = {static_cast<i32>(reference & 0xFFu), static_cast<i32>((reference >> 8) & 0xFFu), static_cast<i32>((reference >> 16) & 0xFFu)};
                solid_candidates(colour);
            }
            if(!valid || solid) { return; }

            principal_axis();
            const f32 a0 = axis[0] * p.scale[0];
            const f32 a1 = axis[1] * p.scale[1];
            const f32 a2 = axis[2] * p.scale[2];
            f32 t[16];
            f32 low_t = infinity;
            f32 high_t = -infinity;
            for(u32 i = 0; i < 16; ++i) {
                t[i] = x[0][i] * a0 + x[1][i] * a1 + x[2][i] * a2;
                if(counted(i)) {
                    if(t[i] < low_t) { low_t = t[i]; }
                    if(high_t < t[i]) { high_t = t[i]; }
                }
            }
            u32 lo = 0;
            u32 hi = 0;
            for(u32 i = 16; i-- > 0;) {
                if(counted(i) && t[i] == low_t) { lo = rgba[i]; }
                if(counted(i) && t[i] == high_t) { hi = rgba[i]; }
            }
            for(u32 c = 0; c < 3; ++c) {
                low[c] = nearest_field(c, static_cast<i32>((lo >> (8 * c)) & 0xFFu));
                high[c] = nearest_field(c, static_cast<i32>((hi >> (8 * c)) & 0xFFu));
            }
            const i32 colors = four ? 4 : 3;
            if(high_t > low_t) {
                const auto top = static_cast<f32>(colors - 1);
                const f32 to_index = top / (high_t - low_t);
                Solution start;
                start.colors = colors;
                for(u32 i = 0; i < 16; ++i) {
                    f32 k = floorf((t[i] - low_t) * to_index + 0.5f);
                    k = k < 0.0f ? 0.0f : (top < k ? top : k);
                    start.index |= static_cast<u32>(static_cast<i32>(k)) << (2 * i);
                }
                refine<0>(start, realtime_iterations);
            }
            if(!(best.error < infinity)) {
                Solution s;
                evaluate(low, high, colors, s);
                consider(s);
            }
        }

        // ---- Fast, Balanced ----

        SLOP_GPU void fast() { refine<refine_radius>(best, fast_iterations); }

        SLOP_GPU void balanced_front() {
            if(four && three) {
                Solution start;
                evaluate(low, high, 3, start);
                consider(start);
                refine<refine_radius>(start, three_color_iterations);
            }
            if(best.error <= flat_gate * gate_unit) {
                const f32 before = best.error;
                i32 colour[3];
                for(u32 c = 0; c < 3; ++c) { colour[c] = static_cast<i32>(mean[c] + 0.5f); }
                solid_candidates(colour);
                if(best.error < before) { refine<refine_radius>(best, fast_iterations); }
            }
        }

        // ---- Cluster fit ----

        // Refines the solution with these pixel indices, for the split a scan found.
        template<u32 Colors>
        SLOP_GPU void refine_index_as(u32 index) {
            Solution start;
            start.colors = static_cast<i32>(Colors);
            start.index = index;
            refine_mode<Colors, refine_radius>(start, split_iterations);
        }
        SLOP_GPU void refine_index(u32 index) {
            if(K == Kind::half || four) {
                refine_index_as<4>(index);
            } else {
                refine_index_as<3>(index);
            }
        }

        // ---- Production ----

        SLOP_GPU void hill_climb() {
            for(u32 step = 0; step < hill_climb_steps && best.error > 0.0f; ++step) {
                const i32 colors = best.colors == 1 ? (four ? 4 : 3) : best.colors;
                Solution step_best = best;
                for(u32 move = 0; move < 12; ++move) {
                    const u32 c = move / 4;
                    i32 q0[3] = {best.q0[0], best.q0[1], best.q0[2]};
                    i32 q1[3] = {best.q1[0], best.q1[1], best.q1[2]};
                    i32& f = (move & 2) == 0 ? q0[c] : q1[c];
                    f += (move & 1) == 0 ? -1 : 1;
                    if(f < 0 || f > max_field(c)) { continue; }
                    Solution s;
                    evaluate(q0, q1, colors, s);
                    if(s.error < step_best.error) { step_best = s; }
                }
                if(!(step_best.error < best.error)) { return; }
                best = step_best;
            }
        }

        // ---- The block ----

        [[nodiscard]] SLOP_GPU auto store() const -> uint2 {
            if(!valid) { return make_uint2(0u, 0xFFFFFFFFu); }  // no counted pixel: transparent black
            const u32 c0 = pack565(best.q0);
            const u32 c1 = pack565(best.q1);
            const bool four_colors = best.colors == 4;
            const bool swap = four_colors ? c0 < c1 : c1 < c0;
            const u32 last = four_colors ? 3 : 2;
            u32 bits = 0;
            for(u32 i = 0; i < 16; ++i) {
                u32 k = index_at(best.index, i);
                if(swap) { k = last - k; }
                const u32 hi = k >> 1;
                const u32 lo = k & 1u;
                const u32 code = four_colors ? ((hi ^ lo) << 1) | hi : (lo << 1) | hi;
                bits |= (counted(i) ? code : 3u) << (2 * i);
            }
            return make_uint2(swap ? c1 | (c0 << 16) : c0 | (c1 << 16), bits);
        }
    };
}
