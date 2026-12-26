#pragma once

// One block of the BC7 encoder on the GPU: src/bc7.cpp written for a thread. The stages, their order and what they do are
// described there and in bc7.hpp; here are the differences.
//
// Both encoders must give the same bytes, so a float operation that decides something is the same operation in the same
// order as there (and the compiler may not fuse any, see cmake/cuda.cmake). Where this code computes something another way,
// the result is exact both ways:
//   - Unit: every channel weight is 0 or 1. Then the error of a pixel is an integer of at most 4 * 255^2 and that of a block
//     one below 2^24, which a float holds: however it is added up, it is the float the CPU encoder has. The judge finds the
//     nearest entry and its index with one minimum over 16 * error + index. The pixels less their mean are multiples of 1/16,
//     and their products exact as well.
//   - The sums of the least squares are multiples of 1/4096, and exact with any weights.
//   - A palette entry comes from operations that round to an integer (entry_of).
//
// Opaque: the block's alpha is 255 everywhere. The code for the others takes alpha as a fourth channel, also where it is
// constant: it then adds zeros, which change nothing.

#include "common.cuh"

#include "bc7.hpp"
#include "bc7_tables.hpp"
#include "bc7_tuning.hpp"

namespace slop::detail::bc7::gpu {
    using namespace slop::detail::gpu;
    using namespace tuning;

    constexpr f32 no_error = std::numeric_limits<f32>::infinity();
    constexpr f32 f32_max = std::numeric_limits<f32>::max();
    constexpr f32 bias = 12582912.0f;  // 1.5 * 2^23: adding it to a float of less than 2^22 rounds that to an integer

    // ---- Tables ----

    __constant__ constexpr PartitionTable partitions = partition_table;
    __constant__ constexpr OneColourTable one_colour = one_colour_table;
    __constant__ constexpr SolidTable solid = solid_table;

    // The interpolation weights of 2-, 3- and 4-bit indices as fractions, [bits - 2][index].
    struct IndexWeights {
        f32 w[3][16] = {};
    };
    __constant__ constexpr IndexWeights index_weights = [] {
        IndexWeights t;
        for(u32 k = 0; k < 16; ++k) {
            t.w[0][k] = k < 4 ? static_cast<f32>(weights2[k]) / 64.0f : 0.0f;
            t.w[1][k] = k < 8 ? static_cast<f32>(weights3[k]) / 64.0f : 0.0f;
            t.w[2][k] = static_cast<f32>(weights4[k]) / 64.0f;
        }
        return t;
    }();

    // ---- Small things ----

    // std::min and std::max: which operand comes out matters where one is not a number, which happens only with extreme weights.
    template<bool Unit>
    [[nodiscard]] SLOP_GPU auto min_of(f32 a, f32 b) -> f32 {
        if constexpr(Unit) {
            return fminf(a, b);
        } else {
            return b < a ? b : a;
        }
    }
    template<bool Unit>
    [[nodiscard]] SLOP_GPU auto max_of(f32 a, f32 b) -> f32 {
        if constexpr(Unit) {
            return fmaxf(a, b);
        } else {
            return a < b ? b : a;
        }
    }
    template<bool Unit>
    [[nodiscard]] SLOP_GPU auto to_byte_range(f32 v) -> f32 {
        if constexpr(Unit) {
            return fminf(fmaxf(v, 0.0f), 255.0f);
        } else {
            return v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
        }
    }
    [[nodiscard]] SLOP_GPU auto byte_of(u32 word, u32 k) -> f32 { return static_cast<f32>((word >> (8 * k)) & 0xFFu); }

    // Sums of 16 values in the CPU encoder's order.
    template<typename Value>
    [[nodiscard]] SLOP_GPU auto sum16(Value v) -> f32 {
        f32 h[4];
#pragma unroll
        for(u32 i = 0; i < 4; ++i) { h[i] = (v(i) + v(i + 8)) + (v(i + 4) + v(i + 12)); }
        return (h[0] + h[2]) + (h[1] + h[3]);
    }
    // The same of products (Unit: exact ones).
    template<bool Unit>
    [[nodiscard]] SLOP_GPU auto dot16(const f32 (&a)[16], const f32 (&b)[16]) -> f32 {
        if constexpr(Unit) {
            f32 h[4];
#pragma unroll
            for(u32 i = 0; i < 4; ++i) { h[i] = fmaf(a[i], b[i], a[i + 8] * b[i + 8]) + fmaf(a[i + 4], b[i + 4], a[i + 12] * b[i + 12]); }
            return (h[0] + h[2]) + (h[1] + h[3]);
        } else {
            return sum16([&](u32 i) { return a[i] * b[i]; });
        }
    }
    template<bool Unit>
    [[nodiscard]] SLOP_GPU auto min16(const f32 (&v)[16]) -> f32 {
        f32 h[4];
#pragma unroll
        for(u32 i = 0; i < 4; ++i) { h[i] = min_of<Unit>(min_of<Unit>(v[i], v[i + 8]), min_of<Unit>(v[i + 4], v[i + 12])); }
        return min_of<Unit>(min_of<Unit>(h[0], h[2]), min_of<Unit>(h[1], h[3]));
    }
    template<bool Unit>
    [[nodiscard]] SLOP_GPU auto max16(const f32 (&v)[16]) -> f32 {
        f32 h[4];
#pragma unroll
        for(u32 i = 0; i < 4; ++i) { h[i] = max_of<Unit>(max_of<Unit>(v[i], v[i + 8]), max_of<Unit>(v[i + 4], v[i + 12])); }
        return max_of<Unit>(max_of<Unit>(h[0], h[2]), max_of<Unit>(h[1], h[3]));
    }

    // ---- Candidates ----

    // The best candidate of a mode, 8 words in memory:
    //   0     partition | rotation << 8 | isel << 10 | mode << 12 | p-bits << 16 (bit 16 + e is endpoint e's) | summit_bit
    //   1-4   an endpoint's R, G, B and alpha fields each, a byte per field; with three subsets the RGB fields of a subset's
    //         two endpoints in one word, 5 bits each, in words 1-3
    //   3-4   modes 4 and 5: the alpha field's indices, 4 bits each
    //   5-6   the indices, 4 bits each
    //   7     the error
    // The anchors are in order: no anchor's index has its top bit set.
    struct Packed {
        uint4 a;
        uint4 b;
        [[nodiscard]] SLOP_GPU auto error() const -> f32 { return __uint_as_float(b.w); }
        [[nodiscard]] SLOP_GPU auto mode() const -> u32 { return (a.x >> 12) & 7u; }
        [[nodiscard]] SLOP_GPU auto partition() const -> u32 { return a.x & 63u; }
        [[nodiscard]] SLOP_GPU auto p_bits() const -> u32 { return (a.x >> 16) & 63u; }
    };
    constexpr u32 summit_bit = 1u << 24;  // a hill climb ended here: another one (without paired moves) would find nothing
    [[nodiscard]] SLOP_GPU auto none() -> Packed { return {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, __float_as_uint(no_error))}; }

    [[nodiscard]] SLOP_GPU auto pack_pair(u32 a, u32 b) -> u32 {
        const auto three = [](u32 q) { return (q & 31u) | ((q >> 3) & 0x3E0u) | ((q >> 6) & 0x7C00u); };
        return three(a) | (three(b) << 15);
    }
    [[nodiscard]] SLOP_GPU auto unpack_three(u32 v) -> u32 { return (v & 31u) | ((v & 0x3E0u) << 3) | ((v & 0x7C00u) << 6); }

    // The modes with one index set: S subsets.
    template<u32 S>
    [[nodiscard]] SLOP_GPU auto pack(u32 mode, u32 partition, const u32 (&q)[2 * S], u32 p, const u32 (&index)[2], f32 error) -> Packed {
        Packed c;
        c.a.x = partition | (mode << 12) | (p << 16);
        if constexpr(S == 3) {
            c.a.y = pack_pair(q[0], q[1]);
            c.a.z = pack_pair(q[2], q[3]);
            c.a.w = pack_pair(q[4], q[5]);
            c.b.x = 0;
        } else {
            c.a.y = q[0];
            c.a.z = q[1];
            c.a.w = S == 2 ? q[2 % (2 * S)] : 0;
            c.b.x = S == 2 ? q[3 % (2 * S)] : 0;
        }
        c.b.y = index[0];
        c.b.z = index[1];
        c.b.w = __float_as_uint(error);
        return c;
    }
    template<u32 S>
    SLOP_GPU void unpack(const Packed& c, u32 (&q)[2 * S]) {
        if constexpr(S == 3) {
            q[0] = unpack_three(c.a.y);
            q[1] = unpack_three(c.a.y >> 15);
            q[2] = unpack_three(c.a.z);
            q[3] = unpack_three(c.a.z >> 15);
            q[4] = unpack_three(c.a.w);
            q[5] = unpack_three(c.a.w >> 15);
        } else {
            q[0] = c.a.y;
            q[1] = c.a.z;
            if constexpr(S == 2) {
                q[2] = c.a.w;
                q[3] = c.b.x;
            }
        }
    }

    // A mode with what the code asks of it.
    template<u32 M>
    struct ModeInfo {
        static constexpr u32 subsets = modes[M].subsets;
        static constexpr u32 partition_bits = modes[M].partition_bits;
        static constexpr u32 one_colour_table = one_colour_first[M];
        static constexpr u32 bits = modes[M].color_bits;
        static constexpr u32 alpha_bits = modes[M].alpha_bits;
        static constexpr u32 index_bits = modes[M].index_bits;
        static constexpr u32 entries = 1u << index_bits;
        static constexpr u32 top = entries - 1;
        static constexpr bool shared = modes[M].pbits == PBits::Shared;
        static constexpr bool unique = modes[M].pbits == PBits::Unique;
        static constexpr u32 p_bits = shared || unique ? 1 : 0;
        static constexpr u32 combos = unique ? 4 : (shared ? 2 : 1);  // choices of a subset's p-bits
        static constexpr u32 ends = 2 * subsets;
        static_assert(alpha_bits == 0 || alpha_bits == bits);
    };

    // The decoded endpoint, a byte per channel, of its fields and p-bit in a mode with one index set.
    template<u32 M>
    [[nodiscard]] SLOP_GPU auto decode_end(u32 q, u32 p) -> u32 {
        using I = ModeInfo<M>;
        constexpr u32 n = I::bits + I::p_bits;
        constexpr u32 each = 0x01010101u;
        const u32 code = I::p_bits != 0 ? (q << 1) | ((p & 1u) * each) : q;
        // The top bits repeated below: what the shift brings from the next byte is masked out.
        const u32 v = n == 8 ? code : ((code << (8 - n)) | ((code >> (2 * n - 8)) & (((1u << (8 - n)) - 1) * each)));
        return I::alpha_bits == 0 ? v | 0xFF000000u : v;
    }
    // Modes 4 and 5.
    [[nodiscard]] SLOP_GPU auto decode_split(u32 mode, u32 q) -> u32 {
        const u32 colour = mode == 4 ? ((q << 3) & 0xF8F8F8u) | ((q >> 2) & 0x070707u) : ((q << 1) & 0xFEFEFEu) | ((q >> 6) & 0x010101u);
        const u32 alpha = q >> 24;
        return colour | ((mode == 4 ? (alpha << 2) | (alpha >> 4) : alpha) << 24);
    }

    // One channel of a palette: ((64 - w) a + w b + 32) >> 6. a holds the end plus 1/128 and d the difference of the ends: the
    // sum is then exact and never half way between two integers.
    struct Ends {
        f32 a;
        f32 d;
    };
    [[nodiscard]] SLOP_GPU auto ends_of(u32 a, u32 b, u32 channel) -> Ends {
        const f32 from = byte_of(a, channel);
        return {from + 1.0f / 128.0f, byte_of(b, channel) - from};
    }
    [[nodiscard]] SLOP_GPU auto entry_of(const Ends& e, f32 weight) -> f32 { return (fmaf(weight, e.d, e.a) + bias) - bias; }

    // The pixels of the subsets of a partition.
    template<u32 S>
    struct Subsets {
        u32 one = 0;  // bit i: pixel i is in subset 1
        u32 two = 0;
        SLOP_GPU explicit Subsets(u32 partition) {
            if constexpr(S == 2) { one = static_cast<u32>(partitions.one[0][partition]); }
            if constexpr(S == 3) {
                const auto words = static_cast<u32>(partitions.words[1][partition]);
                one = words & 0xFFFFu;
                two = words >> 16;
            }
        }
        [[nodiscard]] SLOP_GPU auto of(u32 r) const -> u32 { return r == 0 ? ~(one | two) & 0xFFFFu : (r == 1 ? one : two); }
        // Pixel i's value of three.
        template<typename T>
        [[nodiscard]] SLOP_GPU auto pick(u32 i, T v0, T v1, T v2) const -> T {
            if constexpr(S == 1) { return v0; }
            const T v = ((one >> i) & 1u) != 0 ? v1 : v0;
            if constexpr(S == 2) { return v; }
            return ((two >> i) & 1u) != 0 ? v2 : v;
        }
    };

    // The indices of the subsets in `swapped` (bit r) turned round.
    template<u32 S, u32 Top>
    SLOP_GPU void turn(u32 partition, u32 swapped, u32 (&index)[2]) {
        constexpr u32 all = Top * 0x11111111u;
#pragma unroll
        for(u32 h = 0; h < 2; ++h) {
            if constexpr(S == 1) {
                index[h] ^= swapped != 0 ? all : 0u;
            } else {
                const auto one = static_cast<u32>(partitions.nibbles[S - 2][h][partition]);
                const u32 two = S == 3 ? static_cast<u32>(partitions.nibbles[2][h][partition]) : 0u;
                u32 flip = (swapped & 1u) != 0 ? ~(one | two) : 0u;
                flip |= (swapped & 2u) != 0 ? one : 0u;
                flip |= (swapped & 4u) != 0 ? two : 0u;
                index[h] ^= flip & all;
            }
        }
    }
    [[nodiscard]] SLOP_GPU auto index_at(const u32 (&index)[2], u32 i) -> u32 { return ((i < 8 ? index[0] : index[1]) >> (4 * (i & 7u))) & 15u; }
    // The subsets whose anchor has an index in the upper half, bit r for subset r.
    template<u32 M>
    [[nodiscard]] SLOP_GPU auto upper_anchors(u32 partition, const u32 (&index)[2]) -> u32 {
        using I = ModeInfo<M>;
        const auto upper = [&](u32 pixel) { return index_at(index, pixel) >> (I::index_bits - 1); };
        u32 swapped = (index[0] >> (I::index_bits - 1)) & 1u;
        if constexpr(I::subsets == 2) { swapped |= upper(static_cast<u32>(partitions.anchor1[0][partition])) << 1; }
        if constexpr(I::subsets == 3) {
            const auto anchors = static_cast<u32>(partitions.anchors3[partition]);
            swapped |= upper(anchors & 0xFFu) << 1;
            swapped |= upper(anchors >> 8) << 2;
        }
        return swapped;
    }

    // ---- The block ----

    template<bool Unit, bool Opaque>
    struct Block {
        static constexpr u32 channels = Opaque ? 3 : 4;
        const KernelParams& p;
        u32 px[16];
        f32 x[channels][16];

        SLOP_GPU explicit Block(const KernelParams& params) : p(params) {}
        SLOP_GPU void load(const Source& source, u32 id) {
            load_block(source, id, px);
            spread();
        }
        SLOP_GPU void spread() {
#pragma unroll
            for(u32 c = 0; c < channels; ++c) {
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { x[c][i] = byte_of(px[i], c); }
            }
        }
        [[nodiscard]] SLOP_GPU auto value(u32 c, u32 i) const -> f32 {
            if constexpr(Opaque) {
                return c == 3 ? 255.0f : x[c % 3][i];
            } else {
                return x[c][i];
            }
        }
    };

    // ---- The judge ----

    // A candidate's error, and its subsets' (with one subset only the whole), its indices, and which anchors are in the upper
    // half.
    template<u32 S>
    struct Verdict {
        f32 error;
        f32 part[S];
        u32 index[2];
    };

    // The modes with one index set. ends: the decoded endpoints.
    template<u32 M, bool Unit, bool Opaque>
    SLOP_GPU void judge(const Block<Unit, Opaque>& b, const Subsets<ModeInfo<M>::subsets>& in, const u32 (&ends)[ModeInfo<M>::ends], Verdict<ModeInfo<M>::subsets>& v) {
        using I = ModeInfo<M>;
        constexpr u32 S = I::subsets;
        constexpr bool with_alpha = I::alpha_bits != 0;
        constexpr u32 C = with_alpha && !Opaque ? 4 : 3;
        const KernelParams& p = b.p;
        const f32(&weights)[16] = index_weights.w[I::index_bits - 2];
        const auto end = [&](u32 r, u32 which) {
            if constexpr(S == 1) { return ends[which]; }
            const u32 e = r == 0 ? ends[which] : ends[(2 + which) % I::ends];
            if constexpr(S == 3) { return r == 2 ? ends[4 + which] : e; }
            return e;
        };
        f32 low[16];
        if constexpr(Unit) {
#pragma unroll 1
            for(u32 r = 0; r < S; ++r) {
                const u32 from = end(r, 0);
                const u32 to = end(r, 1);
                Ends e[4];
#pragma unroll
                for(u32 c = 0; c < (with_alpha ? 4 : 3); ++c) { e[c] = ends_of(from, to, c); }
                f32 key[16];
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { key[i] = no_error; }
#pragma unroll 1
                for(u32 k = 0; k < I::entries; ++k) {
                    // 16 * (the entry's distance less the pixel's own square) + k, as a function of the pixel.
                    f32 constant = 0.0f;
                    f32 slope[4];
#pragma unroll
                    for(u32 c = 0; c < C; ++c) {
                        const f32 entry = entry_of(e[c], weights[k]);
                        const f32 weighted = p.w[c] * entry;
                        constant = fmaf(weighted, entry, constant);
                        slope[c] = -32.0f * weighted;
                    }
                    if constexpr(with_alpha && Opaque) {
                        const f32 d = entry_of(e[3], weights[k]) - 255.0f;
                        constant = fmaf(p.w[3] * d, d, constant);
                    }
                    constant = fmaf(constant, 16.0f, static_cast<f32>(k));
#pragma unroll
                    for(u32 i = 0; i < 16; ++i) {
                        f32 t = constant;
#pragma unroll
                        for(u32 c = 0; c < C; ++c) { t = fmaf(slope[c], b.x[c][i], t); }
                        key[i] = fminf(key[i], t);
                    }
                }
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { low[i] = r == 0 || in.pick(i, 0u, 1u, 2u) == r ? key[i] : low[i]; }
            }
            u32 total = 0;
            u32 part[3] = {0, 0, 0};
            v.index[0] = 0;
            v.index[1] = 0;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                f32 t = low[i];
#pragma unroll
                for(u32 c = 0; c < C; ++c) { t = fmaf(16.0f * p.w[c] * b.x[c][i], b.x[c][i], t); }
                if constexpr(!with_alpha && !Opaque) {
                    const f32 d = 255.0f - b.x[3][i];
                    t = fmaf(16.0f * p.w[3] * d, d, t);
                }
                const u32 key = __float_as_uint(t + bias);
                v.index[i >> 3] |= (key & 15u) << (4 * (i & 7u));
                const u32 error = key & 0x3FFFF0u;
                total += error;
                if constexpr(S >= 2) { part[1] += ((in.one >> i) & 1u) != 0 ? error : 0u; }
                if constexpr(S >= 3) { part[2] += ((in.two >> i) & 1u) != 0 ? error : 0u; }
            }
            part[0] = total - part[1] - part[2];
            v.error = static_cast<f32>(total >> 4);
#pragma unroll
            for(u32 r = 0; r < S; ++r) { v.part[r] = static_cast<f32>(part[r] >> 4); }
        } else {
            // Alpha is part of the choice only where some subset's two ends differ in it.
            const f32 w3 = p.w[3];
            bool chosen = false;
            if constexpr(with_alpha) {
                u32 differ = ends[0] ^ ends[1];
                if constexpr(S == 2) { differ |= ends[2] ^ ends[3]; }
                chosen = (differ >> 24) != 0 && w3 != 0.0f;
            }
            u32 at[16];
#pragma unroll 1
            for(u32 r = 0; r < S; ++r) {
                const u32 from = end(r, 0);
                const u32 to = end(r, 1);
                Ends e[4];
#pragma unroll
                for(u32 c = 0; c < (with_alpha ? 4 : 3); ++c) { e[c] = ends_of(from, to, c); }
                f32 lowest[16];
                u32 which[16];
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    lowest[i] = no_error;
                    which[i] = 0;
                }
#pragma unroll 1
                for(u32 k = 0; k < I::entries; ++k) {
                    f32 entry[4];
#pragma unroll
                    for(u32 c = 0; c < (with_alpha ? 4 : 3); ++c) { entry[c] = entry_of(e[c], weights[k]); }
#pragma unroll
                    for(u32 i = 0; i < 16; ++i) {
                        const f32 d0 = entry[0] - b.x[0][i];
                        const f32 d1 = entry[1] - b.x[1][i];
                        const f32 d2 = entry[2] - b.x[2][i];
                        f32 t = (p.w[0] * (d0 * d0)) + (p.w[1] * (d1 * d1));
                        t = t + (p.w[2] * (d2 * d2));
                        if constexpr(with_alpha) {
                            const f32 d3 = entry[3] - b.value(3, i);
                            t = chosen ? t + (w3 * (d3 * d3)) : t;
                        }
                        const bool less = t < lowest[i];
                        lowest[i] = less ? t : lowest[i];
                        which[i] = less ? k : which[i];
                    }
                }
                const f32 alpha = byte_of(from, 3);  // where it does not depend on the entry
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    if(r != 0 && in.pick(i, 0u, 1u, 2u) != r) { continue; }
                    const f32 d = alpha - b.value(3, i);
                    low[i] = lowest[i] + ((chosen ? 0.0f : w3) * (d * d));
                    at[i] = which[i];
                }
            }
            v.error = sum16([&](u32 i) { return low[i]; });
            if constexpr(S == 1) {
                v.part[0] = v.error;
            } else {
#pragma unroll
                for(u32 r = 0; r < S; ++r) {
                    const u32 members = in.of(r);
                    v.part[r] = sum16([&](u32 i) { return ((members >> i) & 1u) != 0 ? low[i] : 0.0f; });
                }
            }
            v.index[0] = 0;
            v.index[1] = 0;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { v.index[i >> 3] |= at[i] << (4 * (i & 7u)); }
        }
    }

    // ---- Fitting ----

    // The principal axis of the block over N channels, x(j, i) channel j of pixel i, root[j] the square root of its weight:
    // the direction in weighted coordinates. t: each pixel's projection.
    template<u32 N>
    struct Axis {
        f32 mean[N];
        f32 v[N];
        f32 lo;
        f32 hi;
    };
    // Weighted coordinates about the mean.
    template<bool Unit, u32 N, typename Value>
    SLOP_GPU void centre(Value x, const f32 (&root)[N], f32 (&mean)[N], f32 (&y)[N][16]) {
#pragma unroll
        for(u32 j = 0; j < N; ++j) {
            mean[j] = sum16([&](u32 i) { return x(j, i); }) * (1.0f / 16.0f);
            const f32 offset = -(root[j] * mean[j]);
#pragma unroll
            for(u32 i = 0; i < 16; ++i) { y[j][i] = Unit ? fmaf(root[j], x(j, i), offset) : root[j] * (x(j, i) - mean[j]); }
        }
    }
    // Their projections on a direction.
    template<bool Unit, u32 N>
    SLOP_GPU void project(const f32 (&y)[N][16], const f32 (&v)[N], f32 inv_vv, f32 (&t)[16]) {
#pragma unroll
        for(u32 i = 0; i < 16; ++i) {
            f32 dot = y[0][i] * v[0];
#pragma unroll
            for(u32 j = 1; j < N; ++j) { dot = dot + (y[j][i] * v[j]); }
            t[i] = dot * inv_vv;
        }
    }
    template<u32 N>
    [[nodiscard]] SLOP_GPU auto squared_length(const f32 (&v)[N]) -> f32 {
        f32 vv = v[0] * v[0];
#pragma unroll
        for(u32 j = 1; j < N; ++j) { vv = vv + (v[j] * v[j]); }
        return vv;
    }
    template<bool Unit, u32 N, typename Value>
    SLOP_GPU void principal_axis(Value x, const f32 (&root)[N], Axis<N>& ax) {
        f32 y[N][16];
        centre<Unit>(x, root, ax.mean, y);
#pragma unroll
        for(u32 j = 0; j < N; ++j) { ax.v[j] = 0.0f; }
        ax.lo = 0.0f;
        ax.hi = 0.0f;
        f32 m[N][N];
#pragma unroll
        for(u32 j = 0; j < N; ++j) {
#pragma unroll
            for(u32 k = j; k < N; ++k) {
                m[j][k] = dot16<Unit>(y[j], y[k]);
                m[k][j] = m[j][k];
            }
        }
        f32 trace = m[0][0];
#pragma unroll
        for(u32 j = 1; j < N; ++j) { trace = trace + m[j][j]; }
        if(!(trace > 0.0f)) { return; }
        const f32 inv_trace = 1.0f / trace;
        // The column of the largest diagonal entry, the first of equals.
        f32 v[N];
        f32 largest = m[0][0];
#pragma unroll
        for(u32 k = 0; k < N; ++k) { v[k] = m[k][0]; }
#pragma unroll
        for(u32 j = 1; j < N; ++j) {
            const bool larger = m[j][j] > largest;
            largest = larger ? m[j][j] : largest;
#pragma unroll
            for(u32 k = 0; k < N; ++k) { v[k] = larger ? m[k][j] : v[k]; }
        }
#pragma unroll
        for(u32 j = 0; j < N; ++j) {
            v[j] = v[j] * inv_trace;
#pragma unroll
            for(u32 k = j; k < N; ++k) {
                m[j][k] = m[j][k] * inv_trace;
                m[k][j] = m[j][k];
            }
        }
#pragma unroll
        for(u32 iteration = 0; iteration < 3; ++iteration) {
            f32 u[N];
#pragma unroll
            for(u32 j = 0; j < N; ++j) {
                u[j] = m[j][0] * v[0];
#pragma unroll
                for(u32 k = 1; k < N; ++k) { u[j] = u[j] + (m[j][k] * v[k]); }
            }
#pragma unroll
            for(u32 j = 0; j < N; ++j) { v[j] = u[j]; }
        }
        const f32 vv = squared_length(v);
        if(!(vv > 0.0f)) { return; }
        f32 t[16];
        project<Unit>(y, v, 1.0f / vv, t);
        ax.lo = min16<Unit>(t);
        ax.hi = max16<Unit>(t);
#pragma unroll
        for(u32 j = 0; j < N; ++j) { ax.v[j] = v[j]; }
    }
    // The ends of an axis in channel j.
    template<bool Unit, u32 N>
    SLOP_GPU void line_of(const Axis<N>& ax, u32 j, f32 root, f32& a, f32& b) {
        const f32 u = Unit ? ax.v[j] : (root > 0.0f ? ax.v[j] / root : 0.0f);
        a = to_byte_range<Unit>(ax.mean[j] + (u * ax.lo));
        b = to_byte_range<Unit>(ax.mean[j] + (u * ax.hi));
    }

    // The least squares of one set of indices, over some of the pixels: add() each pixel's interpolation weight (0 .. 64), then
    // solve() a channel. Sums of integers: the CPU encoder's times powers of two.
    struct LeastSquares {
        f32 aa;
        f32 ab;
        f32 bb;
        f32 inv_det;
        bool solvable;
        // From the pixel count, the sum of the weights and that of their squares.
        SLOP_GPU LeastSquares(f32 n, f32 w, f32 ww) {
            aa = fmaf(4096.0f, n, fmaf(-128.0f, w, ww));
            ab = fmaf(64.0f, w, -ww);
            bb = ww;
            const f32 det = (aa * bb) - (ab * ab);
            solvable = det > 1e-4f * aa * bb;
            inv_det = 1.0f / det;
        }
        // From the sums of the values and of the weighted values.
        template<bool Unit>
        SLOP_GPU void solve(f32 x, f32 wx, f32& a, f32& b) const {
            const f32 xb = wx;
            const f32 xa = fmaf(64.0f, x, -wx);
            a = to_byte_range<Unit>((((xa * bb) - (xb * ab)) * inv_det) * 64.0f);
            b = to_byte_range<Unit>((((xb * aa) - (xa * ab)) * inv_det) * 64.0f);
        }
    };

    // ---- Quantization ----

    // The field of `bits` bits (and p-bit `pbit` after it, with HP = 1) nearest to target, and its squared distance.
    template<u32 HP>
    SLOP_GPU void nearest_field(f32 target, i32 bits, i32 pbit, u32& field, f32& error) {
        const i32 n = bits + static_cast<i32>(HP);
        const i32 top = (1 << bits) - 1;
        const f32 x = target * (static_cast<f32>((1 << n) - 1) * (1.0f / 255.0f));
        const f32 estimate = HP != 0 ? (x - static_cast<f32>(pbit)) * 0.5f : x;
        const f32 from = (estimate < 0.0f ? 0.0f : estimate) + 0.5f;
        const i32 rounded = from == from ? static_cast<i32>(from) : std::numeric_limits<i32>::min();
        error = no_error;
        i32 best = 0;
#pragma unroll
        for(i32 delta = -1; delta <= 1; ++delta) {
            const i32 q = min(max(static_cast<i32>(static_cast<u32>(rounded) + static_cast<u32>(delta)), 0), top);
            const i32 code = (q << HP) | (HP != 0 ? pbit : 0);
            const f32 d = static_cast<f32>((code << (8 - n)) | (code >> ((2 * n) - 8))) - target;
            const f32 e = d * d;
            const bool better = e < error;
            error = better ? e : error;
            best = better ? q : best;
        }
        field = static_cast<u32>(best);
    }

    // One end of a line in a mode with one index set: the nearest fields with p-bit 0 and 1, and their weighted distances.
    template<u32 M>
    SLOP_GPU void quantize_end(const KernelParams& p, const f32 (&end)[4], u32 (&q)[2], f32 (&error)[2]) {
        using I = ModeInfo<M>;
#pragma unroll
        for(u32 pbit = 0; pbit < 1 + I::p_bits; ++pbit) {
            q[pbit] = 0;
            f32 e[4];
#pragma unroll
            for(u32 c = 0; c < (I::alpha_bits != 0 ? 4 : 3); ++c) {
                u32 field;
                f32 distance;
                nearest_field<I::p_bits>(end[c], static_cast<i32>(I::bits), static_cast<i32>(pbit), field, distance);
                q[pbit] |= field << (8 * c);
                e[c] = p.w[c] * distance;
            }
            error[pbit] = (e[0] + e[1]) + e[2];
            if constexpr(I::alpha_bits != 0) { error[pbit] = error[pbit] + e[3]; }
        }
        if constexpr(I::p_bits == 0) {
            q[1] = q[0];
            error[1] = error[0];
        }
    }

    // ---- A fit in the modes with one index set ----

    // Which subsets of a partition are of one colour (in the channels the mode codes), bit r for subset r; and the first pixel
    // of each.
    template<u32 S>
    [[nodiscard]] SLOP_GPU auto flat_subsets(const u32 (&px)[16], const Subsets<S>& in, bool with_alpha, u32 (&first)[S]) -> u32 {
        const u32 compared = with_alpha ? 0xFFFFFFFFu : 0x00FFFFFFu;
        u32 flat = 0;
        u32 any[S];
        u32 every[S];
#pragma unroll
        for(u32 r = 0; r < S; ++r) {
            any[r] = 0;
            every[r] = ~0u;
        }
#pragma unroll
        for(u32 i = 0; i < 16; ++i) {
            const u32 r = in.pick(i, 0u, 1u, 2u);
#pragma unroll
            for(u32 k = 0; k < S; ++k) {
                any[k] |= r == k ? px[i] : 0u;
                every[k] &= r == k ? px[i] : ~0u;
            }
        }
#pragma unroll
        for(u32 r = 0; r < S; ++r) {
            flat |= ((any[r] ^ every[r]) & compared) == 0 ? 1u << r : 0u;
            first[r] = any[r];
        }
        return flat;
    }

    // Subset r of one colour from the one-colour tables: the p-bits that miss it least.
    template<u32 M>
    SLOP_GPU void one_colour_fields(const KernelParams& p, u32 colour, u32& q0, u32& q1, u32& p0, u32& p1) {
        using I = ModeInfo<M>;
        constexpr u32 C = I::alpha_bits != 0 ? 4 : 3;
        u32 pick = 0;
        f32 lowest = no_error;
#pragma unroll 1
        for(u32 j = 0; j < I::combos; ++j) {
            f32 miss = 0.0f;
#pragma unroll
            for(u32 c = 0; c < C; ++c) { miss = miss + (p.w[c] * static_cast<f32>(static_cast<u32>(one_colour.entry[I::one_colour_table + j][(colour >> (8 * c)) & 0xFFu]) >> 16)); }
            if(miss < lowest) {
                lowest = miss;
                pick = j;
            }
        }
        q0 = 0;
        q1 = 0;
#pragma unroll
        for(u32 c = 0; c < C; ++c) {
            const auto pair = static_cast<u32>(one_colour.entry[I::one_colour_table + pick][(colour >> (8 * c)) & 0xFFu]);
            q0 |= (pair & 0xFFu) << (8 * c);
            q1 |= ((pair >> 8) & 0xFFu) << (8 * c);
        }
        p0 = I::unique ? pick & 1u : (I::shared ? pick : 0u);
        p1 = I::unique ? pick >> 1 : (I::shared ? pick : 0u);
    }

    // The lines of the subsets (line[2r] and line[2r + 1] the ends of subset r) quantized: with the nearest p-bits, or (search)
    // with every choice of each subset's and then the best of each. Each candidate is judged and replaces `best`, the mode's
    // best so far, when its error is lower. At the end the subsets of one colour in the best of these are packed exactly.
    template<u32 M, bool Unit, bool Opaque>
    SLOP_GPU void fit(const Block<Unit, Opaque>& b, u32 partition, const f32 (&line)[ModeInfo<M>::ends][4], bool search, Packed& best) {
        using I = ModeInfo<M>;
        constexpr u32 S = I::subsets;
        constexpr u32 all_p = (1u << I::ends) - 1;
        const Subsets<S> in{partition};
        u32 q[I::ends][2];
        f32 distance[I::ends][2];
#pragma unroll
        for(u32 e = 0; e < I::ends; ++e) { quantize_end<M>(b.p, line[e], q[e], distance[e]); }
        u32 nearest = 0;
        if constexpr(I::unique) {
#pragma unroll
            for(u32 e = 0; e < I::ends; ++e) { nearest |= distance[e][1] < distance[e][0] ? 1u << e : 0u; }
        } else if constexpr(I::shared) {
#pragma unroll
            for(u32 r = 0; r < S; ++r) { nearest |= (distance[2 * r][1] + distance[2 * r + 1][1]) < (distance[2 * r][0] + distance[2 * r + 1][0]) ? 3u << (2 * r) : 0u; }
        }
        u32 flat = 0;
        u32 colour[S];
        if constexpr(S > 1) { flat = flat_subsets(b.px, in, I::alpha_bits != 0, colour); }

        // The best of this fit, and of each subset the best choice of its p-bits.
        u32 won[I::ends];
        u32 won_p = 0;
        f32 won_error = no_error;
        f32 won_part[S];
        u32 choice[S];
        f32 choice_error[S];
#pragma unroll
        for(u32 r = 0; r < S; ++r) {
            choice[r] = 0;
            choice_error[r] = no_error;
        }
        const auto p_of = [](u32 j, u32 r) -> u32 { return (I::unique ? j : (j != 0 ? 3u : 0u)) << (2 * r); };

        constexpr u32 mixed_step = I::combos;
        constexpr u32 flat_step = I::combos + 1;
#pragma unroll 1
        for(u32 step = 0; step <= flat_step; ++step) {
            u32 to[I::ends];
            u32 bits = nearest;
            if(step < flat_step) {
                if(step > 0 && !search) { continue; }
                if(search) {
                    if(step == mixed_step) {
                        bool mixed = false;
#pragma unroll
                        for(u32 r = 1; r < S; ++r) { mixed = mixed || choice[r] != choice[0]; }
                        if(!mixed) { continue; }
                    }
                    bits = 0;
#pragma unroll
                    for(u32 r = 0; r < S; ++r) { bits |= p_of(step == mixed_step ? choice[r] : step, r); }
                    if constexpr(I::combos == 1) { bits = 0; }
                }
#pragma unroll
                for(u32 e = 0; e < I::ends; ++e) { to[e] = ((bits >> e) & 1u) != 0 ? q[e][1] : q[e][0]; }
            } else {
                if(flat == 0 || !(won_error > 0.0f)) { break; }
                bool any = false;
                bits = won_p;
#pragma unroll
                for(u32 r = 0; r < S; ++r) {
                    to[2 * r] = won[2 * r];
                    to[2 * r + 1] = won[2 * r + 1];
                    if(((flat >> r) & 1u) == 0 || !(won_part[r] > 0.0f)) { continue; }
                    u32 p0;
                    u32 p1;
                    one_colour_fields<M>(b.p, colour[r], to[2 * r], to[2 * r + 1], p0, p1);
                    bits = (bits & ~(3u << (2 * r))) | ((p0 | (p1 << 1)) << (2 * r));
                    any = true;
                }
                if(!any) { break; }
            }

            u32 ends[I::ends];
#pragma unroll
            for(u32 e = 0; e < I::ends; ++e) { ends[e] = decode_end<M>(to[e], bits >> e); }
            Verdict<S> v;
            judge<M>(b, in, ends, v);
            if constexpr(I::combos > 1) {
                if(search && step < mixed_step) {
#pragma unroll
                    for(u32 r = 0; r < S; ++r) {
                        const bool less = v.part[r] < choice_error[r];
                        choice_error[r] = less ? v.part[r] : choice_error[r];
                        choice[r] = less ? step : choice[r];
                    }
                }
            }
            // The anchors in order.
            const u32 swapped = upper_anchors<M>(partition, v.index);
#pragma unroll
            for(u32 r = 0; r < S; ++r) {
                if(((swapped >> r) & 1u) == 0) { continue; }
                const u32 t = to[2 * r];
                to[2 * r] = to[2 * r + 1];
                to[2 * r + 1] = t;
                const u32 pair = (bits >> (2 * r)) & 3u;
                bits = (bits & ~(3u << (2 * r))) | (((pair >> 1) | ((pair & 1u) << 1)) << (2 * r));
            }
            if(v.error < won_error) {
                won_error = v.error;
                won_p = bits;
#pragma unroll
                for(u32 e = 0; e < I::ends; ++e) { won[e] = to[e]; }
#pragma unroll
                for(u32 r = 0; r < S; ++r) { won_part[r] = v.part[r]; }
            }
            if(v.error < best.error()) {
                turn<S, I::top>(partition, swapped, v.index);
                best = pack<S>(M, partition, to, bits & all_p, v.index, v.error);
            }
        }
    }

    // The lines of least squares from a candidate's indices. False when no subset has any (each has one index only).
    template<u32 M, bool Unit, bool Opaque>
    [[nodiscard]] SLOP_GPU auto refined_lines(const Block<Unit, Opaque>& b, const Packed& c, f32 (&line)[ModeInfo<M>::ends][4]) -> bool {
        using I = ModeInfo<M>;
        constexpr u32 S = I::subsets;
        constexpr u32 C = I::alpha_bits != 0 && !Opaque ? 4 : 3;
        u32 q[I::ends];
        unpack<S>(c, q);
#pragma unroll
        for(u32 e = 0; e < I::ends; ++e) {
            const u32 end = decode_end<M>(q[e], c.p_bits() >> e);
#pragma unroll
            for(u32 k = 0; k < 4; ++k) { line[e][k] = k == 3 && Opaque ? 255.0f : byte_of(end, k); }
        }
        const Subsets<S> in{c.partition()};
        const u32 index[2] = {c.b.y, c.b.z};
        // Per subset: the pixels, the sums of the weights and their squares, and per channel those of the values and of the
        // weighted values. (Subset 0's from the block's.)
        constexpr u32 K = 3 + 2 * C;
        f32 sum[S][K];
#pragma unroll
        for(u32 r = 0; r < S; ++r) {
#pragma unroll
            for(u32 k = 0; k < K; ++k) { sum[r][k] = 0.0f; }
        }
#pragma unroll
        for(u32 i = 0; i < 16; ++i) {
            const f32 w = 64.0f * index_weights.w[I::index_bits - 2][index_at(index, i)];
#pragma unroll
            for(u32 r = 0; r < S; ++r) {
                const f32 one = r == 0 || in.pick(i, 0u, 1u, 2u) == r ? 1.0f : 0.0f;
                const f32 own = one * w;
                sum[r][0] = sum[r][0] + one;
                sum[r][1] = sum[r][1] + own;
                sum[r][2] = fmaf(own, w, sum[r][2]);
#pragma unroll
                for(u32 k = 0; k < C; ++k) {
                    sum[r][3 + 2 * k] = fmaf(one, b.x[k][i], sum[r][3 + 2 * k]);
                    sum[r][4 + 2 * k] = fmaf(own, b.x[k][i], sum[r][4 + 2 * k]);
                }
            }
        }
        bool any = false;
#pragma unroll
        for(u32 r = 1; r < S; ++r) {
#pragma unroll
            for(u32 k = 0; k < K; ++k) { sum[0][k] = sum[0][k] - sum[r][k]; }
        }
#pragma unroll
        for(u32 r = 0; r < S; ++r) {
            const LeastSquares system{sum[r][0], sum[r][1], sum[r][2]};
            any = any || system.solvable;
#pragma unroll
            for(u32 k = 0; k < C; ++k) {
                f32 from;
                f32 to;
                system.template solve<Unit>(sum[r][3 + 2 * k], sum[r][4 + 2 * k], from, to);
                line[2 * r][k] = system.solvable ? from : line[2 * r][k];
                line[2 * r + 1][k] = system.solvable ? to : line[2 * r + 1][k];
            }
        }
        return any;
    }

    // Least squares from the indices of the mode's best, up to `passes` times while that improves it.
    template<u32 M, bool Unit, bool Opaque>
    SLOP_GPU void refine(const Block<Unit, Opaque>& b, u32 passes, bool search, Packed& best) {
#pragma unroll 1
        for(u32 pass = 0; pass < passes; ++pass) {
            const f32 before = best.error();
            if(!(before > 0.0f) || before == no_error) { return; }
            f32 line[ModeInfo<M>::ends][4];
            if(!refined_lines<M>(b, best, line)) { return; }
            fit<M>(b, best.partition(), line, search, best);
            if(!(best.error() < before)) { return; }
        }
    }

    // ---- Modes 4 and 5 ----

    // A block with one channel rotated into the alpha field: the colour fields' channels, then the alpha field's. Rotation r
    // puts channel r - 1 there, and alpha into that channel's field.
    template<bool Unit>
    struct Rotated {
        f32 x[4][16];
        f32 w[4];
        f32 root[4];
        SLOP_GPU void set(const KernelParams& p, const u32 (&px)[16], u32 rotation) {
#pragma unroll
            for(u32 f = 0; f < 4; ++f) {
                const u32 channel = rotation == 0 || (f != 3 && f != rotation - 1) ? f : (f == 3 ? rotation - 1 : 3);
#pragma unroll
                for(u32 i = 0; i < 16; ++i) { x[f][i] = byte_of(px[i], channel); }
                w[f] = p.w[channel];
                root[f] = p.root_w[channel];
            }
        }
    };

    // The ends of the colour fields and of the alpha field (fields in the order of Rotated).
    using SplitLine = f32[2][4];

    // The lines a rotation starts from: the colour fields on their principal axis, the alpha field on its range.
    //
    // The CPU encoder takes the channels by their number, with alpha last wherever it is; the sums over the channels are in that
    // order.
    template<bool Unit>
    SLOP_GPU void split_lines(const Rotated<Unit>& f, u32 rotation, SplitLine& line) {
        // Channel j of the three: the colour fields in the order of the channels they hold.
        const auto field = [rotation](u32 j) -> u32 { return rotation == 0 || j + 1 < rotation ? j : (j == 2 ? rotation - 1 : j + 1); };
        const auto of = [&](u32 j, f32 v0, f32 v1, f32 v2) {
            const u32 at = field(j);
            return at == 0 ? v0 : (at == 1 ? v1 : v2);
        };
        const f32 root[3] = {of(0, f.root[0], f.root[1], f.root[2]), of(1, f.root[0], f.root[1], f.root[2]), of(2, f.root[0], f.root[1], f.root[2])};
        Axis<3> ax;
        principal_axis<Unit, 3>([&](u32 j, u32 i) { return of(j, f.x[0][i], f.x[1][i], f.x[2][i]); }, root, ax);
        f32 a[3];
        f32 b[3];
#pragma unroll
        for(u32 j = 0; j < 3; ++j) { line_of<Unit>(ax, j, root[j], a[j], b[j]); }
#pragma unroll
        for(u32 j = 0; j < 3; ++j) {
#pragma unroll
            for(u32 k = 0; k < 3; ++k) {
                if(field(j) == k) {
                    line[0][k] = a[j];
                    line[1][k] = b[j];
                }
            }
        }
        line[0][3] = min16<Unit>(f.x[3]);
        line[1][3] = max16<Unit>(f.x[3]);
    }

    struct SplitVerdict {
        f32 error;
        u32 index[2];   // the colour fields'
        u32 index2[2];  // the alpha field's
    };
    // Index widths of the colour fields and of the alpha field.
    [[nodiscard]] SLOP_GPU auto colour_bits(u32 mode, u32 isel) -> u32 { return mode == 4 && isel != 0 ? 3u : 2u; }
    [[nodiscard]] SLOP_GPU auto scalar_bits(u32 mode, u32 isel) -> u32 { return mode == 4 && isel == 0 ? 3u : 2u; }

    // ends: the decoded endpoints.
    template<bool Unit>
    SLOP_GPU void judge_split(const Rotated<Unit>& f, u32 bits, u32 bits2, const u32 (&ends)[2], SplitVerdict& v) {
        Ends e[4];
#pragma unroll
        for(u32 c = 0; c < 4; ++c) { e[c] = ends_of(ends[0], ends[1], c); }
        f32 low[16];
        f32 low2[16];
        u32 at[16];
        u32 at2[16];
#pragma unroll
        for(u32 i = 0; i < 16; ++i) {
            low[i] = no_error;
            low2[i] = no_error;
            at[i] = 0;
            at2[i] = 0;
        }
#pragma unroll 1
        for(u32 k = 0; k < 8; ++k) {
            if((k >> bits) == 0) {
                const f32 weight = index_weights.w[bits - 2][k];
                f32 entry[3];
#pragma unroll
                for(u32 c = 0; c < 3; ++c) { entry[c] = entry_of(e[c], weight); }
                if constexpr(Unit) {
                    f32 constant = 0.0f;
                    f32 slope[3];
#pragma unroll
                    for(u32 c = 0; c < 3; ++c) {
                        const f32 weighted = f.w[c] * entry[c];
                        constant = fmaf(weighted, entry[c], constant);
                        slope[c] = -32.0f * weighted;
                    }
                    constant = fmaf(constant, 16.0f, static_cast<f32>(k));
#pragma unroll
                    for(u32 i = 0; i < 16; ++i) { low[i] = fminf(low[i], fmaf(slope[2], f.x[2][i], fmaf(slope[1], f.x[1][i], fmaf(slope[0], f.x[0][i], constant)))); }
                } else {
#pragma unroll
                    for(u32 i = 0; i < 16; ++i) {
                        const f32 d0 = entry[0] - f.x[0][i];
                        const f32 d1 = entry[1] - f.x[1][i];
                        const f32 d2 = entry[2] - f.x[2][i];
                        const f32 t = ((f.w[0] * (d0 * d0)) + (f.w[1] * (d1 * d1))) + (f.w[2] * (d2 * d2));
                        const bool less = t < low[i];
                        low[i] = less ? t : low[i];
                        at[i] = less ? k : at[i];
                    }
                }
            }
            if((k >> bits2) == 0) {
                const f32 entry = entry_of(e[3], index_weights.w[bits2 - 2][k]);
                if constexpr(Unit) {
                    const f32 weighted = f.w[3] * entry;
                    const f32 constant = fmaf(weighted * 16.0f, entry, static_cast<f32>(k));
                    const f32 slope = -32.0f * weighted;
#pragma unroll
                    for(u32 i = 0; i < 16; ++i) { low2[i] = fminf(low2[i], fmaf(slope, f.x[3][i], constant)); }
                } else {
#pragma unroll
                    for(u32 i = 0; i < 16; ++i) {
                        const f32 d = entry - f.x[3][i];
                        const f32 t = f.w[3] * (d * d);
                        const bool less = t < low2[i];
                        low2[i] = less ? t : low2[i];
                        at2[i] = less ? k : at2[i];
                    }
                }
            }
        }
        v.index[0] = 0;
        v.index[1] = 0;
        v.index2[0] = 0;
        v.index2[1] = 0;
        if constexpr(Unit) {
            u32 total = 0;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                f32 t = low[i];
#pragma unroll
                for(u32 c = 0; c < 3; ++c) { t = fmaf(16.0f * f.w[c] * f.x[c][i], f.x[c][i], t); }
                const u32 key = __float_as_uint(t + bias);
                const u32 key2 = __float_as_uint(fmaf(16.0f * f.w[3] * f.x[3][i], f.x[3][i], low2[i]) + bias);
                v.index[i >> 3] |= (key & 15u) << (4 * (i & 7u));
                v.index2[i >> 3] |= (key2 & 15u) << (4 * (i & 7u));
                total += (key & 0x3FFFF0u) + (key2 & 0x3FFFF0u);
            }
            v.error = static_cast<f32>(total >> 4);
        } else {
            v.error = sum16([&](u32 i) { return low[i] + low2[i]; });
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                v.index[i >> 3] |= at[i] << (4 * (i & 7u));
                v.index2[i >> 3] |= at2[i] << (4 * (i & 7u));
            }
        }
    }

    // Judges fields in modes 4 and 5 and puts both anchors in order; replaces `best` when the error is lower. q: both ends'
    // fields. Returns the error; q comes back with the anchors in order.
    template<bool Unit>
    SLOP_GPU auto consider_split(const Rotated<Unit>& f, u32 mode, u32 rotation, u32 isel, u32 (&q)[2], Packed& best) -> f32 {
        const u32 bits = colour_bits(mode, isel);
        const u32 bits2 = scalar_bits(mode, isel);
        const u32 ends[2] = {decode_split(mode, q[0]), decode_split(mode, q[1])};
        SplitVerdict v;
        judge_split(f, bits, bits2, ends, v);
        const u32 other = (((v.index[0] >> (bits - 1)) & 1u) != 0 ? 0x00FFFFFFu : 0u) | (((v.index2[0] >> (bits2 - 1)) & 1u) != 0 ? 0xFF000000u : 0u);
        const u32 q0 = (q[0] & ~other) | (q[1] & other);
        q[1] = (q[1] & ~other) | (q[0] & other);
        q[0] = q0;
        if(v.error < best.error()) {
            const u32 turned = (other & 1u) != 0 ? ((1u << bits) - 1) * 0x11111111u : 0u;
            const u32 turned2 = (other >> 31) != 0 ? ((1u << bits2) - 1) * 0x11111111u : 0u;
            best.a = make_uint4((rotation << 8) | (isel << 10) | (mode << 12), q[0], q[1], v.index2[0] ^ turned2);
            best.b = make_uint4(v.index2[1] ^ turned2, v.index[0] ^ turned, v.index[1] ^ turned, __float_as_uint(v.error));
        }
        return v.error;
    }

    // Lines quantized and judged.
    template<bool Unit>
    SLOP_GPU void fit_split(const Rotated<Unit>& f, u32 mode, u32 rotation, u32 isel, const SplitLine& line, Packed& best) {
        u32 q[2] = {0, 0};
#pragma unroll
        for(u32 e = 0; e < 2; ++e) {
#pragma unroll
            for(u32 c = 0; c < 4; ++c) {
                u32 field;
                f32 distance;
                nearest_field<0>(line[e][c], c < 3 ? (mode == 4 ? 5 : 7) : (mode == 4 ? 6 : 8), 0, field, distance);
                q[e] |= field << (8 * c);
            }
        }
        (void)consider_split(f, mode, rotation, isel, q, best);
    }

    // The lines of least squares from a candidate's indices; false when there are none.
    template<bool Unit>
    [[nodiscard]] SLOP_GPU auto refined_split_lines(const Rotated<Unit>& f, const Packed& c, SplitLine& line) -> bool {
        const u32 mode = c.mode();
        const u32 isel = (c.a.x >> 10) & 1u;
        const u32 ends[2] = {decode_split(mode, c.a.y), decode_split(mode, c.a.z)};
        const u32 index[2] = {c.b.y, c.b.z};
        const u32 index2[2] = {c.a.w, c.b.x};
        bool any = false;
#pragma unroll
        for(u32 set = 0; set < 2; ++set) {
            const u32 bits = set == 0 ? colour_bits(mode, isel) : scalar_bits(mode, isel);
            f32 sum = 0.0f;
            f32 squares = 0.0f;
            f32 x[3] = {0.0f, 0.0f, 0.0f};
            f32 wx[3] = {0.0f, 0.0f, 0.0f};
            const u32 first = set == 0 ? 0 : 3;
            const u32 count = set == 0 ? 3 : 1;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                const f32 w = 64.0f * index_weights.w[bits - 2][index_at(set == 0 ? index : index2, i)];
                sum = sum + w;
                squares = fmaf(w, w, squares);
#pragma unroll
                for(u32 k = 0; k < count; ++k) {
                    x[k] = x[k] + f.x[first + k][i];
                    wx[k] = fmaf(w, f.x[first + k][i], wx[k]);
                }
            }
            const LeastSquares system{16.0f, sum, squares};
            any = any || system.solvable;
#pragma unroll
            for(u32 k = 0; k < count; ++k) {
                f32 from;
                f32 to;
                system.template solve<Unit>(x[k], wx[k], from, to);
                line[0][first + k] = system.solvable ? from : byte_of(ends[0], first + k);
                line[1][first + k] = system.solvable ? to : byte_of(ends[1], first + k);
            }
        }
        return any;
    }
    template<bool Unit>
    SLOP_GPU void refine_split(const Rotated<Unit>& f, u32 passes, Packed& best) {
#pragma unroll 1
        for(u32 pass = 0; pass < passes; ++pass) {
            const f32 before = best.error();
            if(!(before > 0.0f) || before == no_error) { return; }
            SplitLine line;
            if(!refined_split_lines(f, best, line)) { return; }
            fit_split(f, best.mode(), (best.a.x >> 8) & 3u, (best.a.x >> 10) & 1u, line, best);
            if(!(best.error() < before)) { return; }
        }
    }

    // ---- Partitions ----

    // What the estimates of all partitions start from. C channels; K sums per subset: the first moments, then the products c <= d.
    template<bool Unit, u32 C>
    struct Moments {
        static constexpr u32 K = C + C * (C + 1) / 2;
        f32 mean[C];
        f32 y[C][16];
        f32 total[K];
        f32 start[C];  // of the power iteration: the block's principal axis

        template<bool Opaque>
        SLOP_GPU void set(const Block<Unit, Opaque>& b, const f32 (&axis)[C]) {
            f32 root[C];
#pragma unroll
            for(u32 c = 0; c < C; ++c) { root[c] = b.p.root_w[c]; }
            centre<Unit>([&](u32 c, u32 i) { return b.x[c][i]; }, root, mean, y);
            u32 k = 0;
#pragma unroll
            for(u32 c = 0; c < C; ++c) { total[k++] = sum16([&](u32 i) { return y[c][i]; }); }
#pragma unroll
            for(u32 c = 0; c < C; ++c) {
#pragma unroll
                for(u32 d = c; d < C; ++d) { total[k++] = dot16<Unit>(y[c], y[d]); }
            }
            f32 length = squared_length(axis);
            const bool flat = !(length > 0.0f);
            length = flat ? static_cast<f32>(C) : length;
            const f32 inv_length = 1.0f / sqrtf(length);
#pragma unroll
            for(u32 c = 0; c < C; ++c) { start[c] = (flat ? 1.0f : axis[c]) * inv_length; }
        }
    };

    // The principal axes of a partition's subsets, and their ranges.
    template<bool Unit, u32 C, u32 S>
    struct Axes {
        f32 first[S][C];  // the first moments times 1 / pixels
        f32 dir[S][C];
        f32 off[S];
        f32 inv_norm[S];
        f32 lo[S];
        f32 hi[S];
        f32 off_axes;
        f32 t[16];

        SLOP_GPU void set(const Moments<Unit, C>& m, const Subsets<S>& in, u32 partition) {
            constexpr u32 K = Moments<Unit, C>::K;
            f32 sum[S][K];
#pragma unroll
            for(u32 r = 1; r < S; ++r) {
                const u32 members = r == 1 ? in.one : in.two;
#pragma unroll
                for(u32 k = 0; k < K; ++k) { sum[r][k] = 0.0f; }
#pragma unroll
                for(u32 i = 0; i < 16; ++i) {
                    if(((members >> i) & 1u) == 0) { continue; }
                    u32 k = 0;
#pragma unroll
                    for(u32 c = 0; c < C; ++c, ++k) { sum[r][k] = sum[r][k] + m.y[c][i]; }
#pragma unroll
                    for(u32 c = 0; c < C; ++c) {
#pragma unroll
                        for(u32 d = c; d < C; ++d, ++k) { sum[r][k] = Unit ? fmaf(m.y[c][i], m.y[d][i], sum[r][k]) : sum[r][k] + (m.y[c][i] * m.y[d][i]); }
                    }
                }
            }
#pragma unroll
            for(u32 k = 0; k < K; ++k) {
                sum[0][k] = m.total[k] - sum[1][k];
                if constexpr(S == 3) { sum[0][k] = sum[0][k] - sum[2][k]; }
            }
            off_axes = 0.0f;
#pragma unroll
            for(u32 r = 0; r < S; ++r) { subset(m, sum[r], partitions.inv[S - 2][r][partition], r); }
#pragma unroll
            for(u32 r = 0; r < S; ++r) {
                lo[r] = f32_max;
                hi[r] = -f32_max;
            }
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                const auto own = [&](const f32(&v)[S]) { return in.pick(i, v[0], v[1], v[S - 1]); };
                f32 dot = 0.0f;
#pragma unroll
                for(u32 c = 0; c < C; ++c) {
                    const f32 d = in.pick(i, dir[0][c], dir[1][c], dir[S - 1][c]);
                    dot = c == 0 ? m.y[c][i] * d : dot + (m.y[c][i] * d);
                }
                dot = dot - own(off);
                t[i] = dot;
                const u32 at = in.pick(i, 0u, 1u, 2u);
#pragma unroll
                for(u32 r = 0; r < S; ++r) {
                    if constexpr(Unit) {
                        lo[r] = fminf(lo[r], at == r ? dot : f32_max);
                        hi[r] = fmaxf(hi[r], at == r ? dot : -f32_max);
                    } else {
                        lo[r] = at == r && dot < lo[r] ? dot : lo[r];
                        hi[r] = at == r && dot > hi[r] ? dot : hi[r];
                    }
                }
            }
        }

        // Two steps of a power iteration from the block's axis; the direction is left unnormalised.
        SLOP_GPU void subset(const Moments<Unit, C>& m, const f32 (&sum)[Moments<Unit, C>::K], f32 inv_n, u32 r) {
            f32 s[C][C];
            u32 k = C;
#pragma unroll
            for(u32 c = 0; c < C; ++c) {
#pragma unroll
                for(u32 d = c; d < C; ++d) {
                    s[c][d] = sum[k++] - (sum[c] * (sum[d] * inv_n));
                    s[d][c] = s[c][d];
                }
            }
            const auto times = [&s](const f32(&v)[C], f32(&out)[C]) {
#pragma unroll
                for(u32 c = 0; c < C; ++c) {
                    out[c] = s[c][0] * v[0];
#pragma unroll
                    for(u32 d = 1; d < C; ++d) { out[c] = out[c] + (s[c][d] * v[d]); }
                }
            };
            f32 trace = s[0][0];
#pragma unroll
            for(u32 c = 1; c < C; ++c) { trace = trace + s[c][c]; }
            f32 e1[C];
            f32 e2[C];
            times(m.start, e1);
            times(e1, e2);
            const f32 inv_trace = trace > 0.0f ? 1.0f / trace : 0.0f;
#pragma unroll
            for(u32 c = 0; c < C; ++c) { e2[c] = e2[c] * inv_trace; }
            const f32 norm = squared_length(e2);
            f32 me[C];
            times(e2, me);
            f32 quad = e2[0] * me[0];
            f32 offset = (sum[0] * inv_n) * e2[0];
#pragma unroll
            for(u32 c = 1; c < C; ++c) {
                quad = quad + (e2[c] * me[c]);
                offset = offset + ((sum[c] * inv_n) * e2[c]);
            }
            const f32 inv = norm > 0.0f ? 1.0f / norm : 0.0f;
#pragma unroll
            for(u32 c = 0; c < C; ++c) {
                dir[r][c] = e2[c];
                first[r][c] = sum[c] * inv_n;
            }
            off[r] = offset;
            inv_norm[r] = inv;
            off_axes = off_axes + max_of<Unit>(trace - (quad * inv), 0.0f);
        }

        // The subsets' principal lines in the block's values.
        SLOP_GPU void lines(const Moments<Unit, C>& m, const KernelParams& p, f32 (&line)[2 * S][4]) const {
#pragma unroll
            for(u32 r = 0; r < S; ++r) {
                line[2 * r][3] = 255.0f;
                line[2 * r + 1][3] = 255.0f;
#pragma unroll
                for(u32 c = 0; c < C; ++c) {
                    const f32 inv_root = p.root_w[c] > 0.0f ? (Unit ? 1.0f : 1.0f / p.root_w[c]) : 0.0f;
                    const f32 centre = m.mean[c] + (first[r][c] * inv_root);
                    const f32 u = (dir[r][c] * inv_norm[r]) * inv_root;
                    line[2 * r][c] = to_byte_range<Unit>(centre + (u * lo[r]));
                    line[2 * r + 1][c] = to_byte_range<Unit>(centre + (u * hi[r]));
                }
            }
        }

        // The estimated errors with 2-bit and with 3-bit indices: the scatter off the axes, and the projections' distance
        // from levels spread evenly over their subset's range.
        SLOP_GPU void estimate(const Subsets<S>& in, f32& bits2, f32& bits3) const {
            f32 scale[S];
            f32 base[S];
            f32 weight[S];
#pragma unroll
            for(u32 r = 0; r < S; ++r) {
                const f32 range = hi[r] - lo[r];
                const f32 step = range * (1.0f / 3.0f);
                scale[r] = range > 0.0f ? 3.0f / range : 0.0f;
                base[r] = lo[r] * scale[r];
                weight[r] = (step * step) * inv_norm[r];
            }
            f32 e4 = 0.0f;
            f32 e8 = 0.0f;
#pragma unroll
            for(u32 i = 0; i < 16; ++i) {
                const auto own = [&](const f32(&v)[S]) { return in.pick(i, v[0], v[1], v[S - 1]); };
                const f32 f4 = (t[i] * own(scale)) - own(base);
                const f32 f8 = f4 * (7.0f / 3.0f);
                const f32 w = own(weight);
                const f32 r4 = f4 - floorf(f4 + 0.5f);
                const f32 r8 = f8 - floorf(f8 + 0.5f);
                e4 = e4 + ((r4 * r4) * w);
                e8 = e8 + ((r8 * r8) * w);
            }
            bits2 = off_axes + e4;
            bits3 = off_axes + (e8 * (9.0f / 49.0f));
        }
    };

    // A partition's place in a ranking: its score's bits without the lowest six, then its number. (Not a number: x86's.)
    [[nodiscard]] SLOP_GPU auto score_bits(f32 score) -> u32 { return score == score ? __float_as_uint(score) : 0xFFC00000u; }
    [[nodiscard]] SLOP_GPU auto rank_key(u32 bits, u32 partition) -> i32 { return static_cast<i32>((bits & ~63u) | partition); }

    // ---- The written block ----

    // Fields one after the other, from the lowest bit.
    struct BlockBits {
        u64 low = 0;
        u64 high = 0;
        u32 at = 0;
        SLOP_GPU void put(u64 v, u32 bits) {
            if(at < 64) { low |= v << at; }
            if(at >= 64) {
                high |= v << (at - 64);
            } else if(at + bits > 64) {
                high |= v >> (64 - at);
            }
            at += bits;
        }
        [[nodiscard]] SLOP_GPU auto words() const -> uint4 { return make_uint4(static_cast<u32>(low), static_cast<u32>(low >> 32), static_cast<u32>(high), static_cast<u32>(high >> 32)); }
    };
    // 16 indices of 4 bits each packed to `bits` bits each.
    template<u32 Bits>
    [[nodiscard]] SLOP_GPU auto squeeze(u32 low, u32 high) -> u64 {
        u64 v = (static_cast<u64>(high) << 32) | low;
        if constexpr(Bits == 3) {
            v = (v & 0x0707070707070707ull) | ((v >> 1) & 0x3838383838383838ull);
            v = (v & 0x003F003F003F003Full) | ((v >> 2) & 0x0FC00FC00FC00FC0ull);
            v = (v & 0x00000FFF00000FFFull) | ((v >> 4) & 0x00FFF00000FFF000ull);
            v = (v & 0x0000000000FFFFFFull) | ((v >> 8) & 0x0000FFFFFF000000ull);
        } else if constexpr(Bits == 2) {
            v = (v & 0x0303030303030303ull) | ((v >> 2) & 0x0C0C0C0C0C0C0C0Cull);
            v = (v & 0x000F000F000F000Full) | ((v >> 4) & 0x00F000F000F000F0ull);
            v = (v & 0x000000FF000000FFull) | ((v >> 8) & 0x0000FF000000FF00ull);
            v = (v & 0x000000000000FFFFull) | ((v >> 16) & 0x00000000FFFF0000ull);
        }
        return v;
    }
    // Without the top bit of the index at an anchor.
    [[nodiscard]] SLOP_GPU auto drop_bit(u64 v, u32 at) -> u64 {
        const u64 below = (u64{1} << at) - 1;
        return (v & below) | ((v >> 1) & ~below);
    }

    template<u32 M>
    [[nodiscard]] SLOP_GPU auto write(const Packed& c) -> uint4 {
        using I = ModeInfo<M>;
        constexpr u32 S = I::subsets;
        u32 q[I::ends];
        unpack<S>(c, q);
        BlockBits bits;
        bits.put(1u << M, M + 1);
        bits.put(c.partition(), I::partition_bits);
#pragma unroll
        for(u32 f = 0; f < (I::alpha_bits != 0 ? 4 : 3); ++f) {
#pragma unroll
            for(u32 e = 0; e < I::ends; ++e) { bits.put((q[e] >> (8 * f)) & ((1u << I::bits) - 1), I::bits); }
        }
        const u32 p = c.p_bits();
        if constexpr(I::shared) {
#pragma unroll
            for(u32 r = 0; r < S; ++r) { bits.put((p >> (2 * r)) & 1u, 1); }
        } else if constexpr(I::unique) {
            bits.put(p, I::ends);
        }
        constexpr u32 b = I::index_bits;
        u64 index = squeeze<b>(c.b.y, c.b.z);
        if constexpr(S == 2) { index = drop_bit(index, b * static_cast<u32>(partitions.anchor1[0][c.partition()]) + b - 1); }
        if constexpr(S == 3) {
            const auto anchors = static_cast<u32>(partitions.anchors3[c.partition()]);
            const u32 a1 = anchors & 0xFFu;
            const u32 a2 = anchors >> 8;
            index = drop_bit(index, b * max(a1, a2) + b - 1);
            index = drop_bit(index, b * min(a1, a2) + b - 1);
        }
        bits.put(drop_bit(index, b - 1), 16 * b - S);
        return bits.words();
    }
    [[nodiscard]] SLOP_GPU auto write_split(const Packed& c) -> uint4 {
        const u32 mode = c.mode();
        const u32 isel = (c.a.x >> 10) & 1u;
        const u32 q[2] = {c.a.y, c.a.z};
        const u32 bits_colour = mode == 4 ? 5 : 7;
        const u32 bits_alpha = mode == 4 ? 6 : 8;
        BlockBits bits;
        bits.put(1u << mode, mode + 1);
        bits.put((c.a.x >> 8) & 3u, 2);
        if(mode == 4) { bits.put(isel, 1); }
#pragma unroll
        for(u32 f = 0; f < 4; ++f) {
#pragma unroll
            for(u32 e = 0; e < 2; ++e) { bits.put((q[e] >> (8 * f)) & 0xFFu, f < 3 ? bits_colour : bits_alpha); }
        }
        // The 2-bit set comes first.
        const u32 index[2] = {c.b.y, c.b.z};
        const u32 index2[2] = {c.a.w, c.b.x};
        const bool other = mode == 4 && isel != 0;
        bits.put(drop_bit(squeeze<2>(other ? index2[0] : index[0], other ? index2[1] : index[1]), 1), 31);
        if(mode == 4) {
            bits.put(drop_bit(squeeze<3>(other ? index[0] : index2[0], other ? index[1] : index2[1]), 2), 47);
        } else {
            bits.put(drop_bit(squeeze<2>(index2[0], index2[1]), 1), 31);
        }
        return bits.words();
    }
    [[nodiscard]] SLOP_GPU auto write_block(const Packed& c) -> uint4 {
        switch(c.mode()) {
        case 0: return write<0>(c);
        case 1: return write<1>(c);
        case 2: return write<2>(c);
        case 3: return write<3>(c);
        case 6: return write<6>(c);
        case 7: return write<7>(c);
        default: return write_split(c);
        }
    }

    // A block of one colour in mode 5, without an error.
    [[nodiscard]] SLOP_GPU auto solid_block(const KernelParams& p, u32 colour) -> Packed {
        u32 q0 = colour & 0xFF000000u;
        u32 q1 = q0;
        f32 error = 0.0f;  // of the first entry
#pragma unroll
        for(u32 c = 0; c < 3; ++c) {
            const u32 v = (colour >> (8 * c)) & 0xFFu;
            const auto pair = static_cast<u32>(solid.entry[v]);
            q0 |= (pair & 0xFFu) << (8 * c);
            q1 |= (pair >> 8) << (8 * c);
            const u32 field = pair & 0xFFu;
            const f32 d = static_cast<f32>((field << 1) | (field >> 6)) - static_cast<f32>(v);
            error = error + (p.w[c] * (d * d));
        }
        const u32 index = error == 0.0f ? 0u : 0x11111111u;
        return {make_uint4(5u << 12, q0, q1, 0), make_uint4(0, index, index, 0)};
    }
}
