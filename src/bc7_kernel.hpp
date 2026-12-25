#pragma once

// The BC7 encoder on SIMD vectors (the tiers are in bc7.hpp). It gives the bytes of the scalar encoder (src/bc7.cpp),
// which it mirrors step by step.
//
// This header is compiled once per instruction set (src/bc7_kernel_<isa>.cpp, each with its own compiler flags), and
// src/bc7.cpp runs the widest kernel the CPU supports; src/kernel_prelude.hpp has the rules that make that safe (the
// same bytes everywhere, no shared code compiled for the wrong CPU).
//
// Every function of the scalar encoder that the kernel runs has a twin here with the same arithmetic: the same
// expressions in the same order (f32, no fused multiply-add, IEEE division and square root), std::min / std::max as
// the selects they are (min_of / max_of: the same operand on ties, so the same sign of zero), the same pairwise order
// in the sums of 16 values, the same ties to the lower index, and candidates judged in the same order (a candidate
// replaces the best only when its error is strictly lower). So every lane gives its block the scalar encoder's bytes.
//
// The scalar encoder's control flow is per block: gates on the error so far, the opaque and alpha branches, the
// partitions and rotations already tried, the mode of each best candidate. Here it stays per block, in plain code over
// a chunk's blocks (Encoder), which keeps every block's state between steps (BlockState). Each step of a stage lists
// the blocks that take it, and the list runs W blocks at a time, one per vector lane (Group): the lanes of a step all
// do the same work, so the vectors stay full however the blocks branch. A step whose mode differs from block to block
// (least squares on each block's best candidate) runs a list per mode. A block's bytes depend neither on the vector
// width nor on the other blocks.
//
// The hill climbs run the same way, one block per lane: each climb rank sorts its blocks into queues by mode (and index
// selection, and whether the alpha field moves), and a queue runs in one group. A lane whose climb has ended (a full
// cycle of steps kept nothing, or the sweep limit) takes the queue's next block at the end of a cycle, so the lanes stay
// busy while the climbs, which take from 1 to 8 cycles, end at different times.
//
// With integer weights summing to at most 16 (KernelParams::integer_weights: uniform weights, and {1, 1, 1, 0}), every
// error is an integer below 2^24, which a float holds exactly. The judge then works on 16-bit pairs (its palettes two
// channels per vpmullw, its errors by madd16: pmaddwd, or vpdpwssd with VNNI), sums the errors as integers, and gives
// the float judge's bits; other weights take the float judge. The kernel writes each block's bits itself
// (write_block), with the layout of bc7.cpp's writer.

#include "kernel_prelude.hpp"

#include "bc7.hpp"
#include "bc7_tables.hpp"
#include "bc7_tuning.hpp"

namespace slop::detail::bc7 {
    namespace {
        // SLOP_PROFILE(stage): adds the cycles to the end of the enclosing scope to profile_cycles[stage] (bc7.hpp).
#define SLOP_PROFILE(stage) SLOP_KERNEL_PROFILE_SCOPE(profile_cycles[::slop::detail::bc7::stage])

        using namespace tuning;

        constexpr f32 no_error = std::numeric_limits<f32>::infinity();
        constexpr f32 f32_max = std::numeric_limits<f32>::max();
        constexpr f32 f32_lowest = std::numeric_limits<f32>::lowest();
        constexpr i32 no_key = std::numeric_limits<i32>::max();

        // The lowest ranks of each ranking a block keeps: the most partitions a stage fits per mode (Production's 8).
        constexpr u32 ranks = kernel_ranks;
#if defined(SLOP_BC7_TUNING_IS_CONSTANT)
        static_assert(fast_parts2 <= ranks && fast_parts3 <= ranks && balanced_parts2 <= ranks && balanced_parts0 <= ranks && balanced_parts_m2 <= ranks);
        static_assert(high_parts2 <= ranks && high_parts0 <= ranks && high_parts_m2 <= ranks);
        static_assert(production_parts2 <= ranks && production_parts0 <= ranks && production_parts_m2 <= ranks);
        static_assert(realtime_rank >= ranks && fast_rank2_parts >= ranks && balanced_rank_parts >= ranks);
#endif

        // ---- Tables (plain arrays: the kernels call no std::array function at run time) ------------------------

        // Per partition: the pixels of subset 1 (two subsets, three subsets) and of subset 2 (three subsets), the
        // anchors of those subsets, and 1 / the pixel count of each subset (as the scalar encoder computes them).
        struct PartitionTable {
            i32 one[2][64] = {};
            i32 two[64] = {};
            i32 anchor1[2][64] = {};
            i32 anchor2[64] = {};
            f32 inv[2][3][64] = {};
            i32 nibbles[3][2][64] = {};  // 0xF per pixel of subset 1 (two subsets, three), subset 2 (three), per word
            // Packed for one lookup: one[0] | anchor1[0] << 16, one[1] | two << 16, and anchor1[1] | anchor2 << 8.
            i32 words[2][64] = {};
            i32 anchors3[64] = {};
        };
        constexpr PartitionTable partition_table = [] {
            PartitionTable t;
            for(u32 s = 0; s < 64; ++s) {
                t.one[0][s] = partitions2[s];
                t.one[1][s] = partitions3[0][s];
                t.two[s] = partitions3[1][s];
                t.anchor1[0][s] = anchors2[s];
                t.anchor1[1][s] = anchors3[0][s];
                t.anchor2[s] = anchors3[1][s];
                u32 n2 = 0;
                u32 n3a = 0;
                u32 n3b = 0;
                for(u32 i = 0; i < 16; ++i) {
                    n2 += (static_cast<u32>(partitions2[s]) >> i) & 1u;
                    n3a += (static_cast<u32>(partitions3[0][s]) >> i) & 1u;
                    n3b += (static_cast<u32>(partitions3[1][s]) >> i) & 1u;
                }
                t.inv[0][0][s] = 1.0f / static_cast<f32>(16 - n2);
                t.inv[0][1][s] = 1.0f / static_cast<f32>(n2);
                t.inv[1][0][s] = 1.0f / static_cast<f32>(16 - n3a - n3b);
                t.inv[1][1][s] = 1.0f / static_cast<f32>(n3a);
                t.inv[1][2][s] = 1.0f / static_cast<f32>(n3b);
                t.words[0][s] = t.one[0][s] | (t.anchor1[0][s] << 16);
                t.words[1][s] = t.one[1][s] | (t.two[s] << 16);
                t.anchors3[s] = t.anchor1[1][s] | (t.anchor2[s] << 8);
                const i32 members[3] = {partitions2[s], partitions3[0][s], partitions3[1][s]};
                for(u32 k = 0; k < 3; ++k) {
                    for(u32 i = 0; i < 16; ++i) {
                        if(((static_cast<u32>(members[k]) >> i) & 1u) != 0) { t.nibbles[k][i >> 3][s] = static_cast<i32>(static_cast<u32>(t.nibbles[k][i >> 3][s]) | (15u << (4 * (i & 7u)))); }
                    }
                }
            }
            return t;
        }();

        // The distinct values of an anchor table (anchor1[0], anchor1[1], anchor2): a lane's anchor is one of them, so
        // a select per value reads its index (2-subset anchors take 4 values, 3-subset ones 8 and 6).
        struct Distinct {
            u32 count = 0;
            u32 value[16] = {};
        };
        constexpr auto distinct_of(const i32 (&a)[64]) -> Distinct {
            Distinct d;
            for(u32 v = 0; v < 16; ++v) {
                bool seen = false;
                for(u32 s = 0; s < 64; ++s) { seen = seen || a[s] == static_cast<i32>(v); }
                if(seen) { d.value[d.count++] = v; }
            }
            return d;
        }
        constexpr Distinct anchor_values[3] = {distinct_of(partition_table.anchor1[0]), distinct_of(partition_table.anchor1[1]), distinct_of(partition_table.anchor2)};
        static_assert(anchor_values[0].count == 4 && anchor_values[1].count == 8 && anchor_values[2].count == 6);

        // Per partition, each subset's pixels in ascending order (two subsets: lists 0 and 1; three: lists 2, 3 and 4,
        // list 2 + r for subset r), and each pixel's subset. The ranking's estimates, which have the same partition in
        // every lane, walk these lists instead of masking all 16 pixels per subset.
        struct PartitionLists {
            u8 count[5][64] = {};
            u8 pixel[5][64][16] = {};
            u8 subset[2][64][16] = {};
        };
        constexpr PartitionLists partition_lists = [] {
            PartitionLists t;
            for(u32 s = 0; s < 64; ++s) {
                for(u32 i = 0; i < 16; ++i) {
                    const u32 r2 = (static_cast<u32>(partitions2[s]) >> i) & 1u;
                    const u32 r3 = ((static_cast<u32>(partitions3[0][s]) >> i) & 1u) != 0 ? 1u : (((static_cast<u32>(partitions3[1][s]) >> i) & 1u) != 0 ? 2u : 0u);
                    t.subset[0][s][i] = static_cast<u8>(r2);
                    t.subset[1][s][i] = static_cast<u8>(r3);
                    t.pixel[r2][s][t.count[r2][s]++] = static_cast<u8>(i);
                    t.pixel[2 + r3][s][t.count[2 + r3][s]++] = static_cast<u8>(i);
                }
            }
            return t;
        }();

        // The interpolation weights of 2-, 3- and 4-bit indices, [bits][index].
        constexpr i32 weight_table[5][16] = {{}, {}, {0, 21, 43, 64}, {0, 9, 18, 27, 37, 46, 55, 64}, {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64}};
        // The same by a multiply and a shift (no table, for an index per lane).
        [[nodiscard]] constexpr auto weight_of(u32 bits, i32 k) -> i32 {
            if(bits == 2) { return ((64 * k + 1) * 21846) >> 16; }
            if(bits == 3) { return ((64 * k + 3) * 9363) >> 16; }
            return ((64 * k + 7) * 4370) >> 16;
        }
        static_assert([] {
            for(u32 k = 0; k < 16; ++k) {
                if(weight_table[4][k] != weights4[k] || weight_of(4, static_cast<i32>(k)) != weights4[k]) { return false; }
                if(k < 8 && (weight_table[3][k] != weights3[k] || weight_of(3, static_cast<i32>(k)) != weights3[k])) { return false; }
                if(k < 4 && (weight_table[2][k] != weights2[k] || weight_of(2, static_cast<i32>(k)) != weights2[k])) { return false; }
            }
            return true;
        }());

        // The one-colour tables (bc7_tables.hpp) packed for gathers as q0 | q1 << 8 | miss << 16: mode 0 (p-bits 00, 10,
        // 01, 11), mode 1 (0, 1), mode 2, mode 3 (00 .. 11), mode 7 (00 .. 11).
        struct OneColourTable {
            i32 entry[15][256] = {};
        };
        constexpr OneColourTable one_colour_table = [] {
            OneColourTable t;
            const OneTable* tables[15] = {&one0_00, &one0_10, &one0_01, &one0_11, &one1_0, &one1_1, &one2, &one3_00, &one3_10, &one3_01, &one3_11, &one7_00,
                &one7_10, &one7_01, &one7_11};
            for(u32 j = 0; j < 15; ++j) {
                for(u32 v = 0; v < 256; ++v) {
                    const OnePair pair = (*tables[j])[v];
                    t.entry[j][v] = static_cast<i32>(static_cast<u32>(pair.q0) | (static_cast<u32>(pair.q1) << 8) | (static_cast<u32>(pair.miss) << 16));
                }
            }
            return t;
        }();
        constexpr u32 one_colour_first[8] = {0, 4, 6, 7, 0, 0, 0, 11};
        constexpr u32 one_colour_count[8] = {4, 2, 1, 4, 0, 0, 0, 4};

        // Solid colours (bc7_tables.hpp's solid5) packed as q0 | q1 << 8.
        struct SolidTable {
            i32 entry[256] = {};
        };
        constexpr SolidTable solid_table = [] {
            SolidTable t;
            for(u32 v = 0; v < 256; ++v) { t.entry[v] = static_cast<i32>(static_cast<u32>(solid5[v].q0) | (static_cast<u32>(solid5[v].q1) << 8)); }
            return t;
        }();

        // Per mode, for code that has the mode at run time.
        constexpr u32 subsets_of[8] = {3, 2, 3, 2, 1, 1, 1, 2};
        constexpr u32 index_bits_of[8] = {3, 3, 2, 2, 2, 2, 4, 2};
        constexpr bool no_pbits[8] = {false, false, true, false, true, true, false, false};
        static_assert([] {
            for(u32 m = 0; m < 8; ++m) {
                if(subsets_of[m] != modes[m].subsets || index_bits_of[m] != modes[m].index_bits || no_pbits[m] != (modes[m].pbits == PBits::None)) { return false; }
            }
            return true;
        }());
        // The ranking of a partitioned mode: two subsets with 3-bit indices (mode 1), with 2-bit (modes 3, 7); three
        // subsets with 3-bit (mode 0), with 2-bit (mode 2). Its estimates are those of its subset count, its index width
        // the second index of Partial.
        constexpr u32 kind_of[8] = {2, 0, 3, 1, 0, 0, 0, 1};
        constexpr u32 fallback_order[8] = {6, 5, 1, 3, 4, 7, 0, 2};
        // The hill climb's moves of an endpoint pair's field (climb_moves): one end, then both.
        constexpr i32 climb_moves[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}};

        // ---- A block's state between steps (plain values) -----------------------------------------------------

        // A candidate's meta word: partition | rotation << 8 | isel << 10 | mode << 12 | p-bits << 16 (bit 16 + e is
        // endpoint e's p-bit).
        constexpr i32 meta_rotation = 8;
        constexpr i32 meta_isel = 10;
        constexpr i32 meta_mode = 12;
        constexpr i32 meta_p = 16;

        // A judged candidate, as Group::Scored keeps it in 16 vectors, a word each.
        struct Scored1 {
            i32 meta;
            i32 q[6];  // per endpoint: its R, G and B fields and its alpha field, a byte each
            f32 error;
            f32 sub[3];     // per subset
            i32 index[2];   // 4 bits per pixel: pixels 0-7, 8-15 (colour, and alpha in modes 6 and 7)
            i32 index2[2];  // modes 4 and 5: the alpha field's indices
            i32 spare;
        };
        static_assert(sizeof(Scored1) == 64);

        [[nodiscard]] constexpr auto mode_of(const i32 meta) -> u32 { return static_cast<u32>(meta >> meta_mode) & 15u; }
        [[nodiscard]] constexpr auto isel_of(const i32 meta) -> u32 { return static_cast<u32>(meta >> meta_isel) & 3u; }

        [[nodiscard]] constexpr auto none1() -> Scored1 {
            Scored1 s{};
            s.error = no_error;
            return s;
        }

        // A subset count's partition estimates so far, kept as the lowest keys of each index width (3-bit, 2-bit).
        struct Partial {
            u32 estimated;  // partitions 0 .. estimated - 1
            i32 key[2][ranks];
            f32 score[2][ranks];
        };
        // A ranking as the scalar encoder's Ranking gives it: the partitions of the lowest ranks among its first size.
        struct Ranked {
            u32 size;
            u8 order[ranks];
            f32 score[ranks];  // their estimates
        };
        struct Summit {
            i32 meta;
            i32 q[6];
            bool pairs;
        };

        struct alignas(64) BlockState {
            Scored1 best;
            Scored1 mode_best[8];
            u64 tried[8];
            u64 tried_nearest[8];
            Partial partial[2];  // two subsets, three
            Ranked rank[4];
            f32 axis_v[4];    // the block's principal axis
            f32 whole[2][4];  // and its line: end a, end b
            Summit summits[8];
            u32 summit_count;
            u8 channels;  // the channels of the principal axes: 3 (RGB), or 4 when alpha varies
            u8 stray;     // the colour channel furthest off the block's axis
            bool opaque;
            bool solid;
            bool done;  // its error is 0
            u8 refined_mode;
        };

        // ---- The writer (bc7.cpp's write_mode, from a Scored1) --------------------------------------------------

        // The fields of a block, least significant bit first; each value cut to its width (BitWriter128).
        struct Bits128 {
            u64 lo = 0;
            u64 hi = 0;
            u32 at = 0;
            void put(u64 v, u32 n) {
                if(n == 0) { return; }
                v &= n >= 64 ? ~u64{0} : (u64{1} << n) - 1u;
                if(at >= 64) {
                    hi |= v << (at - 64);
                } else {
                    lo |= v << at;
                    if(at + n > 64) { hi |= v >> (64 - at); }
                }
                at += n;
            }
        };

        // The 16 indices of b bits each (from their nibbles), one after the other, without the top bit of the
        // anchors a0 < a1 < a2 (a1, a2 = 16: none).
        template<u32 b>
        [[nodiscard]] inline auto index_stream(u64 nibbles, u32 a1, u32 a2) -> u64 {
            u64 s = 0;
            if constexpr(b == 4) {
                s = nibbles;
            } else {
                for(u32 i = 0; i < 16; ++i) { s |= ((nibbles >> (4 * i)) & ((1u << b) - 1u)) << (b * i); }
            }
            const auto drop = [&](u32 a) {
                const u32 pos = (b * a) + b - 1;
                const u64 low = (u64{1} << pos) - 1u;
                s = (s & low) | ((s >> 1) & ~low);
            };
            if(a2 < 16) { drop(a2); }
            if(a1 < 16) { drop(a1); }
            drop(0);
            return s;
        }

        template<u32 M>
        void write_block(const Scored1& s, u8* out16) {
            constexpr Mode m = modes[M];
            constexpr u32 ends = 2u * m.subsets;
            const auto meta = static_cast<u32>(s.meta);
            const u32 partition = meta & 63u;
            const auto field = [&](u32 e, u32 f) -> u64 { return (static_cast<u32>(s.q[e]) >> (8 * f)) & 0xFFu; };
            Bits128 bits;
            bits.put(u64{1} << M, M + 1u);
            bits.put(partition, m.partition_bits);
            bits.put((meta >> meta_rotation) & 3u, m.rotation_bits);
            bits.put((meta >> meta_isel) & 3u, m.isel_bits);
            for(u32 f = 0; f < 3; ++f) {
                for(u32 e = 0; e < ends; ++e) { bits.put(field(e, f), m.color_bits); }
            }
            if constexpr(m.alpha_bits != 0) {
                for(u32 e = 0; e < ends; ++e) { bits.put(field(e, 3), m.alpha_bits); }
            }
            if constexpr(m.pbits == PBits::Shared) {
                for(u32 r = 0; r < m.subsets; ++r) { bits.put((meta >> (meta_p + (2 * r))) & 1u, 1); }
            } else if constexpr(m.pbits == PBits::Unique) {
                for(u32 e = 0; e < ends; ++e) { bits.put((meta >> (meta_p + e)) & 1u, 1); }
            }
            const u64 index = static_cast<u64>(static_cast<u32>(s.index[0])) | (static_cast<u64>(static_cast<u32>(s.index[1])) << 32);
            const u64 index2 = static_cast<u64>(static_cast<u32>(s.index2[0])) | (static_cast<u64>(static_cast<u32>(s.index2[1])) << 32);
            if constexpr(m.index2_bits == 0) {
                u32 a1 = 16;
                u32 a2 = 16;
                if constexpr(m.subsets == 2) { a1 = static_cast<u32>(partition_table.anchor1[0][partition]); }
                if constexpr(m.subsets == 3) {
                    a1 = static_cast<u32>(partition_table.anchor1[1][partition]);
                    a2 = static_cast<u32>(partition_table.anchor2[partition]);
                    if(a2 < a1) {
                        const u32 t = a1;
                        a1 = a2;
                        a2 = t;
                    }
                }
                bits.put(index_stream<m.index_bits>(index, a1, a2), (16u * m.index_bits) - m.subsets);
            } else {
                // The 2-bit set comes first: mode 4 with isel = 1 puts the alpha field's indices there.
                const bool swapped = M == 4 && ((meta >> meta_isel) & 3u) != 0;
                const u64 primary = swapped ? index2 : index;
                const u64 secondary = swapped ? index : index2;
                bits.put(index_stream<m.index_bits>(primary, 16, 16), (16u * m.index_bits) - 1u);
                bits.put(index_stream<m.index2_bits>(secondary, 16, 16), (16u * m.index2_bits) - 1u);
            }
            for(u32 i = 0; i < 8; ++i) {
                out16[i] = static_cast<u8>(bits.lo >> (8 * i));
                out16[8 + i] = static_cast<u8>(bits.hi >> (8 * i));
            }
        }

        // ---- Vector helpers --------------------------------------------------------------------------------------
        template<class Arch>
        struct Simd {
            using F = xsimd::batch<f32, Arch>;
            using I = xsimd::batch<i32, Arch>;
            using BF = xsimd::batch_bool<f32, Arch>;
            using BI = xsimd::batch_bool<i32, Arch>;
            static constexpr u32 W = static_cast<u32>(F::size);
            static_assert(W == I::size && W <= 16 && 16 % W == 0);

            [[nodiscard]] static auto to_bi(const BF& m) -> BI { return xsimd::batch_bool_cast<i32>(m); }
            [[nodiscard]] static auto to_bf(const BI& m) -> BF { return xsimd::batch_bool_cast<f32>(m); }
            [[nodiscard]] static auto to_f(const I& v) -> F { return xsimd::batch_cast<f32>(v); }
            [[nodiscard]] static auto to_i(const F& v) -> I { return xsimd::batch_cast<i32>(v); }  // truncates
            // std::min and std::max: (b < a) ? b : a and (a < b) ? b : a, never minps / maxps.
            [[nodiscard]] static auto min_of(const F& a, const F& b) -> F { return xsimd::select(b < a, b, a); }
            [[nodiscard]] static auto max_of(const F& a, const F& b) -> F { return xsimd::select(a < b, b, a); }
            // clamp_to (common.hpp): v < lo ? lo : (v > hi ? hi : v).
            [[nodiscard]] static auto clamp_of(const F& v, const F& lo, const F& hi) -> F { return xsimd::select(v < lo, lo, xsimd::select(v > hi, hi, v)); }
            [[nodiscard]] static auto bit(const I& v, u32 i) -> BI { return (v & I(static_cast<i32>(1u << i))) != I(0); }
            // 2^e for 0 <= e <= 30, from the exponent bits of a float (no variable shifts: SSE4.2 has none).
            [[nodiscard]] static auto pow2(const I& e) -> I { return to_i(xsimd::bitwise_cast<f32>((e + I(127)) << 23)); }

            static constexpr bool madd512 = std::is_base_of_v<xsimd::avx512bw, Arch>;
            static constexpr bool madd256 = std::is_base_of_v<xsimd::avx2, Arch>;
            static constexpr bool madd128 = std::is_base_of_v<xsimd::sse4_1, Arch>;
            static constexpr bool vnni512 = std::is_base_of_v<xsimd::avx512vnni<xsimd::avx512bw>, Arch>;
            static constexpr bool vnni256 = std::is_base_of_v<xsimd::avxvnni, Arch>;  // AVX-VNNI (VEX), on AVX2
            static constexpr bool has_madd = madd512 || madd256 || madd128;
            // a.lo * b.lo + a.hi * b.hi in every lane, the 16-bit halves of a 32-bit lane being signed (pmaddwd).
            [[nodiscard]] static auto madd16(const I& a, const I& b) -> I {
                if constexpr(madd512) {
#if XSIMD_WITH_AVX512BW
                    return I(_mm512_madd_epi16(a, b));
#endif
                } else if constexpr(madd256) {
#if XSIMD_WITH_AVX2
                    return I(_mm256_madd_epi16(a, b));
#endif
                } else if constexpr(madd128) {
#if XSIMD_WITH_SSE4_1
                    return I(_mm_madd_epi16(a, b));
#endif
                } else {
                    return (((a << 16) >> 16) * ((b << 16) >> 16)) + ((a >> 16) * (b >> 16));
                }
            }
            // acc + madd16(a, b), wrapping: one vpdpwssd with AVX-512 VNNI or AVX-VNNI (which does not saturate, so
            // gives the same bits).
            [[nodiscard]] static auto madd16_add(const I& acc, const I& a, const I& b) -> I {
                if constexpr(vnni512) {
#if XSIMD_WITH_AVX512VNNI_AVX512BW
                    return I(_mm512_dpwssd_epi32(acc, a, b));
#endif
                } else if constexpr(vnni256) {
#if XSIMD_WITH_AVXVNNI
                    return I(_mm256_dpwssd_avx_epi32(acc, a, b));
#endif
                } else {
                    return acc + madd16(a, b);
                }
            }
            // The 16-bit halves lo and hi of a 32-bit lane (each kept modulo 2^16).
            [[nodiscard]] static auto pair16(const I& lo, const I& hi) -> I { return (lo & I(0xFFFF)) | (hi << 16); }
            [[nodiscard]] static constexpr auto pair_of(i32 lo, i32 hi) -> i32 { return static_cast<i32>((static_cast<u32>(lo) & 0xFFFFu) | (static_cast<u32>(hi) << 16)); }
            // table[idx] per lane for a table of 64 entries (idx in [0, 64)): two vpermt2d and a blend on bit 5 of
            // the index with AVX-512, in place of a gather.
            template<class T>
            [[nodiscard]] static auto lookup64(const T (&table)[64], const I& idx) -> xsimd::batch<T, Arch> {
                static_assert(sizeof(T) == 4);
                if constexpr(madd512) {
#if XSIMD_WITH_AVX512BW
                    const auto* t = reinterpret_cast<const i32*>(table);
                    const __m512i lo = _mm512_permutex2var_epi32(_mm512_loadu_si512(t), idx, _mm512_loadu_si512(t + 16));
                    const __m512i hi = _mm512_permutex2var_epi32(_mm512_loadu_si512(t + 32), idx, _mm512_loadu_si512(t + 48));
                    return xsimd::bitwise_cast<T>(I(_mm512_mask_blend_epi32(_mm512_test_epi32_mask(idx, _mm512_set1_epi32(32)), lo, hi)));
#endif
                } else {
                    return xsimd::batch<T, Arch>::gather(table, idx);
                }
            }
            // The halves added, subtracted, multiplied (the low 16 bits of each product) and shifted right (signed),
            // each on its own (vpaddw, vpsubw, vpmullw, vpsraw).
            [[nodiscard]] static auto add16(const I& a, const I& b) -> I { return xsimd::bitwise_cast<i32>(xsimd::bitwise_cast<i16>(a) + xsimd::bitwise_cast<i16>(b)); }
            [[nodiscard]] static auto sub16(const I& a, const I& b) -> I { return xsimd::bitwise_cast<i32>(xsimd::bitwise_cast<i16>(a) - xsimd::bitwise_cast<i16>(b)); }
            [[nodiscard]] static auto mul16(const I& a, const I& b) -> I { return xsimd::bitwise_cast<i32>(xsimd::bitwise_cast<i16>(a) * xsimd::bitwise_cast<i16>(b)); }
            template<i32 n>
            [[nodiscard]] static auto sra16(const I& a) -> I { return xsimd::bitwise_cast<i32>(xsimd::bitwise_cast<i16>(a) >> n); }
            // Palette entries of both halves of a pair at once: the decoder's ((64 - w) a + w b + 32) >> 6 is
            // a + ((w (b - a) + 32) >> 6), as 64 a is a multiple of 64 (with a, b < 256 every half stays below 2^15).
            [[nodiscard]] static auto entry16(const I& a, const I& span, i32 weight) -> I {
                return add16(a, sra16<6>(add16(mul16(span, I(pair_of(weight, weight))), I(pair_of(32, 32)))));
            }

            // Sums of 16 values in the scalar encoder's pairwise order.
            [[nodiscard]] static auto sum16(const F (&v)[16]) -> F {
                F a[8];
                for(u32 i = 0; i < 8; ++i) { a[i] = v[i] + v[i + 8]; }
                F h[4];
                for(u32 i = 0; i < 4; ++i) { h[i] = a[i] + a[i + 4]; }
                return (h[0] + h[2]) + (h[1] + h[3]);
            }
            [[nodiscard]] static auto min16(const F (&v)[16]) -> F {
                F a[8];
                for(u32 i = 0; i < 8; ++i) { a[i] = min_of(v[i], v[i + 8]); }
                F h[4];
                for(u32 i = 0; i < 4; ++i) { h[i] = min_of(a[i], a[i + 4]); }
                return min_of(min_of(h[0], h[2]), min_of(h[1], h[3]));
            }
            [[nodiscard]] static auto max16(const F (&v)[16]) -> F {
                F a[8];
                for(u32 i = 0; i < 8; ++i) { a[i] = max_of(v[i], v[i + 8]); }
                F h[4];
                for(u32 i = 0; i < 4; ++i) { h[i] = max_of(a[i], a[i + 4]); }
                return max_of(max_of(h[0], h[2]), max_of(h[1], h[3]));
            }
        };

        // ---- One block per lane ----------------------------------------------------------------------------------
        template<class Arch>
        struct Group : Simd<Arch> {
            using V = Simd<Arch>;
            using typename V::F;
            using typename V::I;
            using typename V::BF;
            using typename V::BI;
            using V::W;
            using V::to_bi;
            using V::to_bf;
            using V::to_f;
            using V::to_i;
            using V::min_of;
            using V::max_of;
            using V::clamp_of;
            using V::bit;
            using V::sum16;
            using V::min16;
            using V::max16;

            struct Cand {
                I meta;
                I q[6];
            };
            struct Scored {
                Cand c;
                F error;
                F sub[3];
                I index[2];
                I index2[2];
            };
            struct Line {
                F a[4];
                F b[4];
            };
            struct Lines {
                Line l[3];  // per subset
            };
            // A principal axis (Axis in bc7.cpp).
            struct Axis {
                F mean[4];
                F v[4];
                F t[16];
                F lo;
                F hi;
            };
            // Per endpoint and p-bit value: the nearest fields (packed as in Cand::q) and their weighted error.
            struct Quant {
                I q[6][2];
                F err[6][2];
            };

            const KernelParams& p;
            const u32* const source;  // the chunk's pixels
            BlockState* const st;
            u32 n = 0;  // the lanes loaded first; the others repeat the last block
            u32 id[W] = {};
            u32 real = 0;  // bit l: lane l holds a block of its own, whose state the lane stores (the hill climbs
                           // reload lanes whose climb ended)
            BI live;       // the same, per lane
            F x[4][16];  // channel-major values
            I px[16];    // the pixels as loaded
            F alpha255[16];  // per pixel: the alpha error of modes 0-3, w_a (255 - a)^2
            // The exact integer judge (KernelParams::integer_weights), per pixel: the 16-bit pairs of -2 w x for R and
            // B, for G (alpha 0) and for G and A, and the sums of w x^2 over RGB and over RGBA. The pairs are the
            // pixel's bytes 0, 2 and 1, 3 (a mask, a shift and a mask), and the palettes pair their channels likewise.
            I ix_rb[16];
            I ix_g[16];
            I ix_ga[16];
            I icx3[16];
            I icx4[16];
            I iwx[4][16];  // -2 w x per channel
            I ia255[16];   // alpha255 as integers
            BI opaque;
            I channel_mask;  // 7, or 15 when alpha varies
            F w[4];
            // The step's candidates: the best, and the best of the step's mode.
            Scored best;
            Scored mb;
            u32 step_mode = 0;

            Group(const KernelParams& params, const u32* pixels, BlockState* state, const u16* ids, u32 count) : p(params), source(pixels), st(state), n(count) {
                for(u32 l = 0; l < W; ++l) { id[l] = ids[l < count ? l : count - 1]; }
                real = (1u << count) - 1u;
                for(u32 c = 0; c < 4; ++c) { w[c] = F(p.w[c]); }
                for(PartLanes& pl : lanes_cache) { pl.part = I(-1); }
                load_pixels();
            }

            // The lanes' blocks (id), as `real` has them.
            [[nodiscard]] auto lanes_of(u32 bits) const -> BI {
                alignas(64) i32 t[W];
                for(u32 l = 0; l < W; ++l) { t[l] = ((bits >> l) & 1u) != 0 ? -1 : 0; }
                return I::load_aligned(t) != I(0);
            }
            void load_pixels() {
                SLOP_PROFILE(stage_load);
                live = lanes_of(real);
                // A block's 16 pixels are contiguous: W rows of W pixels, transposed to one pixel of every lane per vector.
                const auto* from = reinterpret_cast<const i32*>(source);
                for(u32 tile = 0; tile < 16 / W; ++tile) {
                    I rows[W];
                    for(u32 b = 0; b < W; ++b) { rows[b] = I::load_unaligned(from + (static_cast<std::size_t>(id[b]) * 16) + (tile * W)); }
                    xsimd::transpose(rows, rows + W);
                    for(u32 k = 0; k < W; ++k) { px[(tile * W) + k] = rows[k]; }
                }
                alignas(64) i32 t[W];
                BI all255(true);
                for(u32 i = 0; i < 16; ++i) {
                    for(u32 c = 0; c < 4; ++c) { x[c][i] = to_f((px[i] >> static_cast<i32>(8 * c)) & I(0xFF)); }
                    const F d = F(255.0f) - x[3][i];
                    alpha255[i] = w[3] * (d * d);
                    all255 = all255 & (((px[i] >> 24) & I(0xFF)) == I(255));
                }
                opaque = all255;
                for(u32 l = 0; l < W; ++l) { t[l] = st[id[l]].channels == 4 ? 15 : 7; }
                channel_mask = I::load_aligned(t);
                if(p.integer_weights) {
                    // In 16-bit halves (|-2 w x| <= 8160, w x <= 4080): -2 w x by one vpmullw per pair, sum w x^2 by
                    // pmaddwd of the pair and its weighted copy.
                    const I m2_rb(V::pair_of(-2 * p.iw[0], -2 * p.iw[2]));
                    const I m2_ga(V::pair_of(-2 * p.iw[1], -2 * p.iw[3]));
                    const I w_rb(V::pair_of(p.iw[0], p.iw[2]));
                    const I w_g(V::pair_of(p.iw[1], 0));
                    const I w_ga(V::pair_of(p.iw[1], p.iw[3]));
                    for(u32 i = 0; i < 16; ++i) {
                        const I rb = px[i] & I(0x00FF00FF);
                        const I ga = (px[i] >> 8) & I(0x00FF00FF);
                        const I xrb = V::mul16(rb, m2_rb);
                        const I xga = V::mul16(ga, m2_ga);
                        ix_rb[i] = xrb;
                        ix_ga[i] = xga;
                        ix_g[i] = xga & I(0xFFFF);
                        iwx[0][i] = (xrb << 16) >> 16;
                        iwx[1][i] = (xga << 16) >> 16;
                        iwx[2][i] = xrb >> 16;
                        iwx[3][i] = xga >> 16;
                        const I crb = V::madd16(rb, V::mul16(rb, w_rb));
                        icx3[i] = crb + V::madd16(ga, V::mul16(ga, w_g));
                        icx4[i] = crb + V::madd16(ga, V::mul16(ga, w_ga));
                        const I d = I(255) - ((px[i] >> 24) & I(0xFF));
                        ia255[i] = I(p.iw[3]) * (d * d);
                    }
                }
            }

            // ---- Lanes <-> the blocks' state -------------------------------------------------------------------

            [[nodiscard]] auto arg(const u8* a) const -> I {
                alignas(64) i32 t[W];
                for(u32 l = 0; l < W; ++l) { t[l] = a[l < n ? l : n - 1]; }
                return I::load_aligned(t);
            }

            static void load_words(const i32* const (&rows)[W], I (&out)[16]) {
                for(u32 h = 0; h < 16 / W; ++h) {
                    I r[W];
                    for(u32 l = 0; l < W; ++l) { r[l] = I::load_unaligned(rows[l] + (h * W)); }
                    xsimd::transpose(r, r + W);
                    for(u32 k = 0; k < W; ++k) { out[(h * W) + k] = r[k]; }
                }
            }
            // The lanes of `lanes` (bits) only.
            static void store_words(const I (&in)[16], i32* const (&rows)[W], u32 lanes) {
                for(u32 h = 0; h < 16 / W; ++h) {
                    I r[W];
                    for(u32 k = 0; k < W; ++k) { r[k] = in[(h * W) + k]; }
                    xsimd::transpose(r, r + W);
                    for(u32 l = 0; l < W; ++l) {
                        if(((lanes >> l) & 1u) != 0) { r[l].store_unaligned(rows[l] + (h * W)); }
                    }
                }
            }

            // which: 8 for the best candidate, else the best of that mode.
            [[nodiscard]] auto slot(u32 l, u32 which) const -> Scored1* {
                BlockState& b = st[id[l]];
                return which == 8 ? &b.best : &b.mode_best[which];
            }
            [[nodiscard]] auto load(u32 which) const -> Scored {
                const i32* rows[W];
                for(u32 l = 0; l < W; ++l) { rows[l] = reinterpret_cast<const i32*>(slot(l, which)); }
                I v[16];
                load_words(rows, v);
                Scored s;
                s.c.meta = v[0];
                for(u32 e = 0; e < 6; ++e) { s.c.q[e] = v[1 + e]; }
                s.error = xsimd::bitwise_cast<f32>(v[7]);
                for(u32 r = 0; r < 3; ++r) { s.sub[r] = xsimd::bitwise_cast<f32>(v[8 + r]); }
                s.index[0] = v[11];
                s.index[1] = v[12];
                s.index2[0] = v[13];
                s.index2[1] = v[14];
                return s;
            }
            void store(const Scored& s, u32 which) const {
                i32* rows[W];
                for(u32 l = 0; l < W; ++l) { rows[l] = reinterpret_cast<i32*>(slot(l, which)); }
                I v[16];
                v[0] = s.c.meta;
                for(u32 e = 0; e < 6; ++e) { v[1 + e] = s.c.q[e]; }
                v[7] = xsimd::bitwise_cast<i32>(s.error);
                for(u32 r = 0; r < 3; ++r) { v[8 + r] = xsimd::bitwise_cast<i32>(s.sub[r]); }
                v[11] = s.index[0];
                v[12] = s.index[1];
                v[13] = s.index2[0];
                v[14] = s.index2[1];
                v[15] = I(0);
                store_words(v, rows, real);
            }
            // A step judges candidates of one mode: it keeps the best and the mode's best in the lanes.
            void begin(u32 mode) {
                step_mode = mode;
                best = load(8);
                mb = load(mode);
            }
            void end() const {
                store(best, 8);
                store(mb, step_mode);
            }

            void load_axis(F (&v)[4]) const {
                alignas(64) f32 t[W];
                for(u32 c = 0; c < 4; ++c) {
                    for(u32 l = 0; l < W; ++l) { t[l] = st[id[l]].axis_v[c]; }
                    v[c] = F::load_aligned(t);
                }
            }
            [[nodiscard]] auto whole_lines() const -> Lines {
                Lines l = zero_lines();
                alignas(64) f32 t[W];
                for(u32 c = 0; c < 4; ++c) {
                    for(u32 k = 0; k < W; ++k) { t[k] = st[id[k]].whole[0][c]; }
                    l.l[0].a[c] = F::load_aligned(t);
                    for(u32 k = 0; k < W; ++k) { t[k] = st[id[k]].whole[1][c]; }
                    l.l[0].b[c] = F::load_aligned(t);
                }
                return l;
            }
            void store_axis(const Axis& ax, const Line& whole, const I& stray) const {
                alignas(64) f32 t[W];
                alignas(64) i32 s[W];
                for(u32 c = 0; c < 4; ++c) {
                    ax.v[c].store_aligned(t);
                    for(u32 l = 0; l < n; ++l) { st[id[l]].axis_v[c] = t[l]; }
                    whole.a[c].store_aligned(t);
                    for(u32 l = 0; l < n; ++l) { st[id[l]].whole[0][c] = t[l]; }
                    whole.b[c].store_aligned(t);
                    for(u32 l = 0; l < n; ++l) { st[id[l]].whole[1][c] = t[l]; }
                }
                stray.store_aligned(s);
                for(u32 l = 0; l < n; ++l) { st[id[l]].stray = static_cast<u8>(s[l]); }
            }

            // ---- Candidates ------------------------------------------------------------------------------------

            [[nodiscard]] static auto none() -> Scored {
                Scored s;
                s.c.meta = I(0);
                for(u32 e = 0; e < 6; ++e) { s.c.q[e] = I(0); }
                s.error = F(no_error);
                for(u32 r = 0; r < 3; ++r) { s.sub[r] = F(0.0f); }
                for(u32 h = 0; h < 2; ++h) {
                    s.index[h] = I(0);
                    s.index2[h] = I(0);
                }
                return s;
            }
            [[nodiscard]] static auto zero_lines() -> Lines {
                Lines l;
                for(u32 r = 0; r < 3; ++r) {
                    for(u32 c = 0; c < 4; ++c) {
                        l.l[r].a[c] = F(0.0f);
                        l.l[r].b[c] = F(0.0f);
                    }
                }
                return l;
            }
            static void take(const BI& m, const Cand& from, Cand& to) {
                to.meta = xsimd::select(m, from.meta, to.meta);
                for(u32 e = 0; e < 6; ++e) { to.q[e] = xsimd::select(m, from.q[e], to.q[e]); }
            }
            static void take(const BI& m, const Scored& from, Scored& to) {
                take(m, from.c, to.c);
                const BF mf = to_bf(m);
                to.error = xsimd::select(mf, from.error, to.error);
                for(u32 r = 0; r < 3; ++r) { to.sub[r] = xsimd::select(mf, from.sub[r], to.sub[r]); }
                for(u32 h = 0; h < 2; ++h) {
                    to.index[h] = xsimd::select(m, from.index[h], to.index[h]);
                    to.index2[h] = xsimd::select(m, from.index2[h], to.index2[h]);
                }
            }

            [[nodiscard]] static auto partition_of(const I& meta) -> I { return meta & I(63); }
            [[nodiscard]] static auto rotation_of(const I& meta) -> I { return (meta >> meta_rotation) & I(3); }
            [[nodiscard]] static auto nibble(const I (&packed)[2], u32 i) -> I { return (packed[i >> 3] >> static_cast<i32>(4 * (i & 7u))) & I(15); }
            [[nodiscard]] static auto pack_nibbles(const I (&v)[16], u32 h) -> I {
                I out(0);
                for(u32 i = 0; i < 8; ++i) { out = out | (v[(8 * h) + i] << static_cast<i32>(4 * i)); }
                return out;
            }
            // at[anchor] per lane, for an anchor of the table anchor_values[K] holds the values of.
            template<u32 K>
            [[nodiscard]] static auto at_anchor(const I& anchor, const I (&at)[16]) -> I {
                constexpr Distinct d = anchor_values[K];
                I v = at[d.value[0]];
                for(u32 j = 1; j < d.count; ++j) { v = xsimd::select(anchor == I(static_cast<i32>(d.value[j])), at[d.value[j]], v); }
                return v;
            }
            // v[c] for a channel c per lane.
            [[nodiscard]] static auto pick_f(const I& c, const F& v0, const F& v1, const F& v2, const F& v3) -> F {
                return xsimd::select(to_bf(c == I(0)), v0, xsimd::select(to_bf(c == I(1)), v1, xsimd::select(to_bf(c == I(2)), v2, v3)));
            }
            // Subset 1's pixels and subset 2's, per lane.
            template<u32 NS>
            static void masks_of(const I& part, I& one, I& two) {
                one = I(0);
                two = I(0);
                if constexpr(NS >= 2) {
                    const I word = V::lookup64(partition_table.words[NS - 2], part);
                    one = word & I(0xFFFF);
                    if constexpr(NS == 3) { two = (word >> 16) & I(0xFFFF); }
                }
            }
            // A partition's lanes: subset 1's pixels and subset 2's, their anchors, and per index word the nibbles of
            // subset 1's pixels and of subset 2's (0xF each).
            struct PartLanes {
                I part;
                I one;
                I two;
                I anchor1;
                I anchor2;
                I nib1[2];
                I nib2[2];
            };
            template<u32 NS>
            [[nodiscard]] static auto part_lanes(const I& part) -> PartLanes {
                static_assert(NS >= 2);
                PartLanes pl;
                pl.part = part;
                masks_of<NS>(part, pl.one, pl.two);
                if constexpr(NS == 2) {
                    pl.anchor1 = V::lookup64(partition_table.words[0], part) >> 16;
                    pl.anchor2 = I(0);
                } else {
                    const I a = V::lookup64(partition_table.anchors3, part);
                    pl.anchor1 = a & I(0xFF);
                    pl.anchor2 = a >> 8;
                }
                for(u32 h = 0; h < 2; ++h) {
                    pl.nib1[h] = V::lookup64(partition_table.nibbles[NS - 2][h], part);
                    pl.nib2[h] = NS == 3 ? V::lookup64(partition_table.nibbles[2][h], part) : I(0);
                }
                return pl;
            }
            // part_lanes, kept while the lanes' partitions stay (a fit's candidates share theirs, as do a refine's
            // and a climb's).
            mutable PartLanes lanes_cache[2];
            template<u32 NS>
            [[nodiscard]] auto lanes_of(const I& part) const -> const PartLanes& {
                PartLanes& pl = lanes_cache[NS - 2];
                if(!xsimd::all(pl.part == part)) { pl = part_lanes<NS>(part); }
                return pl;
            }
            // masks_of through lanes_of.
            template<u32 NS>
            void masks_kept(const I& part, I& one, I& two) const {
                one = I(0);
                two = I(0);
                if constexpr(NS >= 2) {
                    const PartLanes& pl = lanes_of<NS>(part);
                    one = pl.one;
                    two = pl.two;
                }
            }
            static void member_lanes(const I& members, F (&in)[16]) {
                for(u32 i = 0; i < 16; ++i) { in[i] = xsimd::select(to_bf(bit(members, i)), F(1.0f), F(0.0f)); }
            }
            // The ascending list of the C channels of a mask, per lane.
            template<u32 C>
            static void channels_of(const I& mask, I (&list)[C]) {
                I count(0);
                for(u32 j = 0; j < C; ++j) { list[j] = I(0); }
                for(u32 c = 0; c < 4; ++c) {
                    const BI has = bit(mask, c);
                    for(u32 j = 0; j < C; ++j) { list[j] = xsimd::select(has & (count == I(static_cast<i32>(j))), I(static_cast<i32>(c)), list[j]); }
                    count = count + xsimd::select(has, I(1), I(0));
                }
            }

            // ---- Decoder model (bcdec / D3D) -------------------------------------------------------------------

            // decoded_of: the decoded endpoints, 0..255 (255 for the alpha of modes without alpha), endpoints 0 .. 2S - 1.
            template<u32 M>
            static void decoded(const Cand& c, I (&d)[6][4]) {
                constexpr Mode m = modes[M];
                constexpr u32 hp = m.pbits == PBits::None ? 0u : 1u;
                for(u32 e = 0; e < 2u * m.subsets; ++e) {
                    const I pb = (c.meta >> static_cast<i32>(meta_p + e)) & I(1);
                    for(u32 f = 0; f < 4; ++f) {
                        const u32 bits = f < 3 ? m.color_bits : m.alpha_bits;
                        if(bits == 0) {
                            d[e][f] = I(255);
                            continue;
                        }
                        const u32 nb = bits + hp;
                        const I q = (c.q[e] >> static_cast<i32>(8 * f)) & I(0xFF);
                        const I code = hp != 0 ? ((q << 1) | pb) : q;
                        d[e][f] = (code << static_cast<i32>(8 - nb)) | (code >> static_cast<i32>((2 * nb) - 8));
                    }
                }
            }

            // A palette entry, ((64 - weight) a + weight b + 32) >> 6, in floats (every value exact).
            [[nodiscard]] static auto entry(const F& a, const F& b, i32 weight) -> F {
                return xsimd::floor((((F(static_cast<f32>(64 - weight)) * a) + (F(static_cast<f32>(weight)) * b)) + F(32.0f)) * F(1.0f / 64.0f));
            }

            // nearest_joint: each pixel's nearest entry; with_alpha: the lanes of `alpha` count alpha inside the choice.
            template<u32 M, bool with_alpha, u32 NP>
            void nearest_joint(const F (&pal)[4][NP], const I& one, const I& two, const BI& alpha, const F (&extra)[16], F (&lowest)[16], I (&at)[16]) const {
                constexpr Mode m = modes[M];
                constexpr u32 NS = m.subsets;
                constexpr u32 E = 1u << m.index_bits;
                const BF alpha_f = to_bf(alpha);
                for(u32 i = 0; i < 16; ++i) {
                    BF m1(false);
                    BF m2(false);
                    if constexpr(NS >= 2) { m1 = to_bf(bit(one, i)); }
                    if constexpr(NS >= 3) { m2 = to_bf(bit(two, i)); }
                    F low(no_error);
                    I idx(0);
                    for(u32 k = 0; k < E; ++k) {
                        const auto pick = [&](u32 ch) {
                            F v = pal[ch][k];
                            if constexpr(NS >= 2) { v = xsimd::select(m1, pal[ch][E + k], v); }
                            if constexpr(NS >= 3) { v = xsimd::select(m2, pal[ch][(2 * E) + k], v); }
                            return v;
                        };
                        const F d0 = pick(0) - x[0][i];
                        const F d1 = pick(1) - x[1][i];
                        const F d2 = pick(2) - x[2][i];
                        F e = ((w[0] * (d0 * d0)) + (w[1] * (d1 * d1))) + (w[2] * (d2 * d2));
                        if constexpr(with_alpha) {
                            const F d3 = pick(3) - x[3][i];
                            e = xsimd::select(alpha_f, e + (w[3] * (d3 * d3)), e);
                        }
                        const BF less = e < low;
                        low = xsimd::select(less, e, low);
                        idx = xsimd::select(to_bi(less), I(static_cast<i32>(k)), idx);
                    }
                    lowest[i] = low + extra[i];
                    at[i] = idx;
                }
            }

            // decoded<M> for the modes whose alpha field is as wide as the colour fields (or absent: modes 0-3, 6, 7),
            // as 16-bit pairs: R and B, G and A (A 0 without alpha). The bytes of q pair up by a mask (fields 0, 2)
            // and a shift and a mask (fields 1, 3); the widening shifts then act on both halves at once, the mask
            // clearing what the right shift brings down from the high half.
            template<u32 M>
            static void decoded_pairs(const Cand& c, I (&rb)[6], I (&ga)[6]) {
                constexpr Mode m = modes[M];
                static_assert(m.alpha_bits == 0 || m.alpha_bits == m.color_bits);
                constexpr u32 hp = m.pbits == PBits::None ? 0u : 1u;
                constexpr i32 nb = static_cast<i32>(m.color_bits + hp);
                const I bytes(0x00FF00FF);
                for(u32 e = 0; e < 2u * m.subsets; ++e) {
                    const I pb = hp != 0 ? ((c.meta >> static_cast<i32>(meta_p + e)) & I(1)) * I(0x10001) : I(0);
                    const auto widen = [&](const I& q) {
                        const I code = hp != 0 ? ((q << 1) | pb) : q;
                        return ((code << (8 - nb)) | (code >> ((2 * nb) - 8))) & bytes;
                    };
                    rb[e] = widen(c.q[e] & bytes);
                    ga[e] = widen((c.q[e] >> 8) & bytes);
                    if constexpr(m.alpha_bits == 0) { ga[e] = ga[e] & I(0xFFFF); }
                }
            }

            // nearest_joint with integer weights (KernelParams::integer_weights), exactly, with the errors (extra
            // included) as integers: an entry's error e is an integer below 2^24, which is the float the float loop
            // computes in any order. Written out,
            // e = sum w p^2 - 2 sum w p x + sum w x^2; per entry the constant 16 sum w p^2 + k, plus two madd16 of
            // the pairs (16 p) and (-2 w x), gives 16 (e - sum w x^2) + k, whose least value is the least error at its
            // first entry: the strict-less loop's. With alpha (the lanes of `alpha`): alpha inside the choice. The
            // palette comes as pairs (R, B) and (G, A); the constant is two more madd16, (16 p) by (w p), onto k.
            template<u32 M>
            void nearest_joint_int(const I (&erb)[24], const I (&ega)[24], const BI (&in1)[16], const BI (&in2)[16], const BI& alpha, const I (&extra)[16], I (&lowest)[16], I (&at)[16]) const {
                constexpr Mode m = modes[M];
                constexpr u32 NS = m.subsets;
                constexpr u32 E = 1u << m.index_bits;
                constexpr bool has_alpha = m.alpha_bits != 0;
                const bool any_alpha = has_alpha && xsimd::any(alpha);
                const I w_rb(V::pair_of(p.iw[0], p.iw[2]));
                const I w_ga = any_alpha ? xsimd::select(alpha, I(V::pair_of(p.iw[1], p.iw[3])), I(V::pair_of(p.iw[1], 0))) : I(V::pair_of(p.iw[1], 0));
                I prb[NS * E];
                I pga[NS * E];
                I pc[NS * E];
                for(u32 j = 0; j < NS * E; ++j) {
                    prb[j] = erb[j] << 4;
                    pga[j] = ega[j] << 4;
                    pc[j] = V::madd16_add(V::madd16_add(I(static_cast<i32>(j % E)), prb[j], V::mul16(erb[j], w_rb)), pga[j], V::mul16(ega[j], w_ga));
                }
                for(u32 i = 0; i < 16; ++i) {
                    const I xga = any_alpha ? xsimd::select(alpha, ix_ga[i], ix_g[i]) : ix_g[i];
                    I low(std::numeric_limits<i32>::max());
                    for(u32 k = 0; k < E; ++k) {
                        I a = prb[k];
                        I b = pga[k];
                        I c = pc[k];
                        if constexpr(NS >= 2) {
                            a = xsimd::select(in1[i], prb[E + k], a);
                            b = xsimd::select(in1[i], pga[E + k], b);
                            c = xsimd::select(in1[i], pc[E + k], c);
                        }
                        if constexpr(NS >= 3) {
                            a = xsimd::select(in2[i], prb[(2 * E) + k], a);
                            b = xsimd::select(in2[i], pga[(2 * E) + k], b);
                            c = xsimd::select(in2[i], pc[(2 * E) + k], c);
                        }
                        low = xsimd::min(low, V::madd16_add(V::madd16_add(c, a, ix_rb[i]), b, xga));
                    }
                    const I cx = any_alpha ? xsimd::select(alpha, icx4[i], icx3[i]) : icx3[i];
                    lowest[i] = ((low >> 4) + cx) + extra[i];
                    at[i] = low & I(15);
                }
            }

            static void swap_ends(Cand& c, u32 r, const BI& swap) {
                const I q0 = c.q[2 * r];
                const I q1 = c.q[(2 * r) + 1];
                c.q[2 * r] = xsimd::select(swap, q1, q0);
                c.q[(2 * r) + 1] = xsimd::select(swap, q0, q1);
                const auto b0 = static_cast<i32>(meta_p + (2 * r));
                const I pa = (c.meta >> b0) & I(1);
                const I pb = (c.meta >> (b0 + 1)) & I(1);
                const I swapped = (c.meta & I(static_cast<i32>(~(3u << b0)))) | (pb << b0) | (pa << (b0 + 1));
                c.meta = xsimd::select(swap, swapped, c.meta);
            }

            // evaluate_joint: the judge in the modes with one index set (0-3, 6, 7).
            template<u32 M>
            [[nodiscard]] auto evaluate_joint(const Cand& c) const -> Scored {
                SLOP_PROFILE(stage_in_evaluate);
                constexpr Mode m = modes[M];
                constexpr u32 NS = m.subsets;
                constexpr u32 E = 1u << m.index_bits;
                constexpr i32 top = static_cast<i32>(E) - 1;
                constexpr u32 channels = m.alpha_bits != 0 ? 4u : 3u;
                I drb[6];
                I dga[6];
                decoded_pairs<M>(c, drb, dga);
                const I part = partition_of(c.meta);
                const PartLanes* pl = nullptr;
                I one(0);
                I two(0);
                if constexpr(NS >= 2) {
                    pl = &lanes_of<NS>(part);
                    one = pl->one;
                    two = pl->two;
                }
                // The palette's alpha depends on the entry only when some subset's two alpha endpoints differ (and
                // counts only when its weight is not 0).
                BI alpha(false);
                if constexpr(m.alpha_bits != 0) {
                    if(p.w[3] != 0.0f) {
                        for(u32 r = 0; r < NS; ++r) { alpha = alpha | ((dga[2 * r] >> 16) != (dga[(2 * r) + 1] >> 16)); }
                    }
                }
                // The palette, as pairs: entry k of subset r at r E + k (every value an integer below 256, which the
                // float judge's palette holds exactly).
                I erb[24];
                I ega[24];
                for(u32 r = 0; r < NS; ++r) {
                    const I span_rb = V::sub16(drb[(2 * r) + 1], drb[2 * r]);
                    const I span_ga = V::sub16(dga[(2 * r) + 1], dga[2 * r]);
                    for(u32 k = 0; k < E; ++k) {
                        erb[(r * E) + k] = V::entry16(drb[2 * r], span_rb, weight_table[m.index_bits][k]);
                        ega[(r * E) + k] = V::entry16(dga[2 * r], span_ga, weight_table[m.index_bits][k]);
                    }
                }
                const bool exact = p.integer_weights && V::has_madd;
                BI in1[16];
                BI in2[16];
                for(u32 i = 0; i < 16; ++i) {
                    in1[i] = NS >= 2 ? bit(one, i) : BI(false);
                    in2[i] = NS >= 3 ? bit(two, i) : BI(false);
                }
                // Each pixel's error and nearest entry: integers in the exact judge (each pixel's error, and every
                // sum of them, below 2^24, so the floats' sums are these), floats in the other.
                I ilowest[16];
                F lowest[16];
                I at[16];
                if(exact) {
                    I extra[16];
                    if constexpr(m.alpha_bits == 0) {
                        for(u32 i = 0; i < 16; ++i) { extra[i] = ia255[i]; }
                    } else {
                        const I w3 = xsimd::select(alpha, I(0), I(p.iw[3]));
                        I a[3];
                        for(u32 r = 0; r < NS; ++r) { a[r] = dga[2 * r] >> 16; }
                        for(u32 i = 0; i < 16; ++i) {
                            I v = a[0];
                            if constexpr(NS >= 2) { v = xsimd::select(in1[i], a[1], v); }
                            if constexpr(NS >= 3) { v = xsimd::select(in2[i], a[2], v); }
                            const I diff = v - ((px[i] >> 24) & I(0xFF));
                            extra[i] = w3 * (diff * diff);
                        }
                    }
                    nearest_joint_int<M>(erb, ega, in1, in2, alpha, extra, ilowest, at);
                } else {
                    // The palette, in floats (every value an integer below 256, held exactly).
                    F pal[4][NS * E];
                    for(u32 j = 0; j < NS * E; ++j) {
                        pal[0][j] = to_f(erb[j] & I(0xFFFF));
                        pal[1][j] = to_f(ega[j] & I(0xFFFF));
                        pal[2][j] = to_f(erb[j] >> 16);
                        if constexpr(channels == 4) { pal[3][j] = to_f(ega[j] >> 16); }
                    }
                    F extra[16];
                    if constexpr(m.alpha_bits == 0) {
                        for(u32 i = 0; i < 16; ++i) { extra[i] = alpha255[i]; }
                    } else {
                        const F w3 = xsimd::select(to_bf(alpha), F(0.0f), w[3]);
                        F a[3];
                        for(u32 r = 0; r < NS; ++r) { a[r] = to_f(dga[2 * r] >> 16); }
                        for(u32 i = 0; i < 16; ++i) {
                            F v = a[0];
                            if constexpr(NS >= 2) { v = xsimd::select(to_bf(in1[i]), a[1], v); }
                            if constexpr(NS >= 3) { v = xsimd::select(to_bf(in2[i]), a[2], v); }
                            const F diff = v - x[3][i];
                            extra[i] = w3 * (diff * diff);
                        }
                    }
                    if constexpr(m.alpha_bits != 0) {
                        if(xsimd::any(alpha)) {
                            nearest_joint<M, true>(pal, one, two, alpha, extra, lowest, at);
                        } else {
                            nearest_joint<M, false>(pal, one, two, alpha, extra, lowest, at);
                        }
                    } else {
                        nearest_joint<M, false>(pal, one, two, alpha, extra, lowest, at);
                    }
                }
                Scored s;
                s.c = c;
                for(u32 r = 0; r < 3; ++r) { s.sub[r] = F(0.0f); }
                if(exact) {
                    I total = ilowest[0];
                    for(u32 i = 1; i < 16; ++i) { total = total + ilowest[i]; }
                    s.error = to_f(total);
                    if constexpr(NS >= 2) {
                        I sub1(0);
                        I sub2(0);
                        for(u32 i = 0; i < 16; ++i) {
                            sub1 = sub1 + xsimd::select(in1[i], ilowest[i], I(0));
                            if constexpr(NS >= 3) { sub2 = sub2 + xsimd::select(in2[i], ilowest[i], I(0)); }
                        }
                        s.sub[0] = to_f((total - sub1) - sub2);
                        s.sub[1] = to_f(sub1);
                        if constexpr(NS >= 3) { s.sub[2] = to_f(sub2); }
                    }
                } else {
                    s.error = sum16(lowest);
                    if constexpr(NS >= 2) {
                        for(u32 r = 0; r < NS; ++r) {
                            F part_e[16];
                            for(u32 i = 0; i < 16; ++i) {
                                const BI member = r == 0 ? ~(in1[i] | in2[i]) : (r == 1 ? in1[i] : in2[i]);
                                part_e[i] = xsimd::select(to_bf(member), lowest[i], F(0.0f));
                            }
                            s.sub[r] = sum16(part_e);
                        }
                    }
                }
                if constexpr(NS == 1) { s.sub[0] = s.error; }
                // The indices, packed, then flipped where a subset's ends swap: top - k = top ^ k, by XOR with a
                // nibble of `top` at each pixel of a swapped subset.
                I packed[2] = {pack_nibbles(at, 0), pack_nibbles(at, 1)};
                const I fill(top * 0x11111111);
                const BI swap0 = at[0] > I(top / 2);
                if constexpr(NS == 1) {
                    const I flip = xsimd::select(swap0, fill, I(0));
                    for(u32 h = 0; h < 2; ++h) { packed[h] = packed[h] ^ flip; }
                    swap_ends(s.c, 0, swap0);
                } else {
                    BI swap1;
                    BI swap2(false);
                    if constexpr(NS == 2) { swap1 = at_anchor<0>(pl->anchor1, at) > I(top / 2); }
                    if constexpr(NS == 3) {
                        swap1 = at_anchor<1>(pl->anchor1, at) > I(top / 2);
                        swap2 = at_anchor<2>(pl->anchor2, at) > I(top / 2);
                    }
                    const I f0 = xsimd::select(swap0, fill, I(0));
                    const I f1 = xsimd::select(swap1, fill, I(0));
                    const I f2 = xsimd::select(swap2, fill, I(0));
                    for(u32 h = 0; h < 2; ++h) {
                        I flip = f0 ^ ((f0 ^ f1) & pl->nib1[h]);
                        if constexpr(NS == 3) { flip = flip ^ ((f0 ^ f2) & pl->nib2[h]); }
                        packed[h] = packed[h] ^ flip;
                    }
                    swap_ends(s.c, 0, swap0);
                    swap_ends(s.c, 1, swap1);
                    if constexpr(NS == 3) { swap_ends(s.c, 2, swap2); }
                }
                s.index[0] = packed[0];
                s.index[1] = packed[1];
                s.index2[0] = I(0);
                s.index2[1] = I(0);
                return s;
            }

            // evaluate_split: modes 4 and 5, the colour fields and the alpha field each on their own indices.
            template<u32 M, u32 BV, u32 BS>
            [[nodiscard]] auto evaluate_split(const Cand& c) const -> Scored {
                SLOP_PROFILE(stage_in_evaluate);
                constexpr u32 EV = 1u << BV;
                constexpr u32 ES = 1u << BS;
                constexpr i32 top_v = static_cast<i32>(EV) - 1;
                constexpr i32 top_s = static_cast<i32>(ES) - 1;
                I d[6][4];
                decoded<M>(c, d);
                // Field f holds channel perm[f]: with rotation r, the alpha field holds channel r - 1 and that colour
                // field alpha.
                const I rot = rotation_of(c.meta);
                const BF r1 = to_bf(rot == I(1));
                const BF r2 = to_bf(rot == I(2));
                const BF r3 = to_bf(rot == I(3));
                const bool exact = p.integer_weights && V::has_madd;
                I ilowest[16];
                F lowest[16];
                I at[16];
                I at_s[16];
                if(exact) {
                    // The exact integer judge, as nearest_joint_int: the colour fields' error and the alpha field's,
                    // each 16 (e - sum w x^2) + k; their sum and the pixel's sum of w x^2 over RGBA is its error.
                    const BI i1 = to_bi(r1);
                    const BI i2 = to_bi(r2);
                    const BI i3 = to_bi(r3);
                    const I iw0 = xsimd::select(i1, I(p.iw[3]), I(p.iw[0]));
                    const I iw1 = xsimd::select(i2, I(p.iw[3]), I(p.iw[1]));
                    const I iw2 = xsimd::select(i3, I(p.iw[3]), I(p.iw[2]));
                    const I iws = xsimd::select(i1, I(p.iw[0]), xsimd::select(i2, I(p.iw[1]), xsimd::select(i3, I(p.iw[2]), I(p.iw[3]))));
                    // The palettes as 16-bit pairs (entry16): the colour fields 0 and 2 together, field 1 and the
                    // alpha field each with a 0 half; the constants by madd16 onto k.
                    const I a02 = V::pair16(d[0][0], d[0][2]);
                    const I span02 = V::sub16(V::pair16(d[1][0], d[1][2]), a02);
                    const I span1 = V::sub16(d[1][1], d[0][1]);
                    const I span_s = V::sub16(d[1][3], d[0][3]);
                    const I w02 = V::pair16(iw0, iw2);
                    I p02[EV];
                    I p1[EV];
                    I pcv[EV];
                    for(u32 k = 0; k < EV; ++k) {
                        const i32 wk = weight_table[BV][k];
                        const I e02 = V::entry16(a02, span02, wk);
                        const I e1 = V::entry16(d[0][1], span1, wk);
                        p02[k] = e02 << 4;
                        p1[k] = e1 << 4;
                        pcv[k] = V::madd16_add(V::madd16_add(I(static_cast<i32>(k)), p02[k], V::mul16(e02, w02)), p1[k], V::mul16(e1, iw1));
                    }
                    I ps_i[ES];
                    I pcs[ES];
                    for(u32 k = 0; k < ES; ++k) {
                        const I es = V::entry16(d[0][3], span_s, weight_table[BS][k]);
                        ps_i[k] = es << 4;
                        pcs[k] = V::madd16_add(I(static_cast<i32>(k)), ps_i[k], V::mul16(es, iws));
                    }
                    for(u32 i = 0; i < 16; ++i) {
                        const I x0 = xsimd::select(i1, iwx[3][i], iwx[0][i]);
                        const I x1 = xsimd::select(i2, iwx[3][i], iwx[1][i]);
                        const I x2 = xsimd::select(i3, iwx[3][i], iwx[2][i]);
                        const I xs = xsimd::select(i1, iwx[0][i], xsimd::select(i2, iwx[1][i], xsimd::select(i3, iwx[2][i], iwx[3][i])));
                        const I x02 = V::pair16(x0, x2);
                        const I x1v = x1 & I(0xFFFF);
                        const I xsv = xs & I(0xFFFF);
                        I low(std::numeric_limits<i32>::max());
                        for(u32 k = 0; k < EV; ++k) { low = xsimd::min(low, V::madd16_add(V::madd16_add(pcv[k], p02[k], x02), p1[k], x1v)); }
                        I low_s(std::numeric_limits<i32>::max());
                        for(u32 k = 0; k < ES; ++k) { low_s = xsimd::min(low_s, V::madd16_add(pcs[k], ps_i[k], xsv)); }
                        ilowest[i] = ((low >> 4) + (low_s >> 4)) + icx4[i];
                        at[i] = low & I(15);
                        at_s[i] = low_s & I(15);
                    }
                } else {
                    F pv[3][EV];
                    F ps[ES];
                    for(u32 f = 0; f < 3; ++f) {
                        const F a = to_f(d[0][f]);
                        const F b = to_f(d[1][f]);
                        for(u32 k = 0; k < EV; ++k) { pv[f][k] = entry(a, b, weight_table[BV][k]); }
                    }
                    {
                        const F a = to_f(d[0][3]);
                        const F b = to_f(d[1][3]);
                        for(u32 k = 0; k < ES; ++k) { ps[k] = entry(a, b, weight_table[BS][k]); }
                    }
                    const F w0 = xsimd::select(r1, w[3], w[0]);
                    const F w1 = xsimd::select(r2, w[3], w[1]);
                    const F w2 = xsimd::select(r3, w[3], w[2]);
                    const F ws = xsimd::select(r1, w[0], xsimd::select(r2, w[1], xsimd::select(r3, w[2], w[3])));
                    for(u32 i = 0; i < 16; ++i) {
                        const F x0 = xsimd::select(r1, x[3][i], x[0][i]);
                        const F x1 = xsimd::select(r2, x[3][i], x[1][i]);
                        const F x2 = xsimd::select(r3, x[3][i], x[2][i]);
                        const F xs = xsimd::select(r1, x[0][i], xsimd::select(r2, x[1][i], xsimd::select(r3, x[2][i], x[3][i])));
                        F low(no_error);
                        I idx(0);
                        for(u32 k = 0; k < EV; ++k) {
                            const F d0 = pv[0][k] - x0;
                            const F d1 = pv[1][k] - x1;
                            const F d2 = pv[2][k] - x2;
                            const F e = ((w0 * (d0 * d0)) + (w1 * (d1 * d1))) + (w2 * (d2 * d2));
                            const BF less = e < low;
                            low = xsimd::select(less, e, low);
                            idx = xsimd::select(to_bi(less), I(static_cast<i32>(k)), idx);
                        }
                        F low_s(no_error);
                        I idx_s(0);
                        for(u32 k = 0; k < ES; ++k) {
                            const F dd = ps[k] - xs;
                            const F e = ws * (dd * dd);
                            const BF less = e < low_s;
                            low_s = xsimd::select(less, e, low_s);
                            idx_s = xsimd::select(to_bi(less), I(static_cast<i32>(k)), idx_s);
                        }
                        lowest[i] = low + low_s;
                        at[i] = idx;
                        at_s[i] = idx_s;
                    }
                }
                Scored s;
                s.c = c;
                if(exact) {
                    I total = ilowest[0];
                    for(u32 i = 1; i < 16; ++i) { total = total + ilowest[i]; }
                    s.error = to_f(total);
                } else {
                    s.error = sum16(lowest);
                }
                s.sub[0] = s.error;
                s.sub[1] = F(0.0f);
                s.sub[2] = F(0.0f);
                // Packed, then flipped by XOR (as evaluate_joint).
                const BI swap_v = at[0] > I(top_v / 2);
                const BI swap_s = at_s[0] > I(top_s / 2);
                const I flip_v = xsimd::select(swap_v, I(top_v * 0x11111111), I(0));
                const I flip_s = xsimd::select(swap_s, I(top_s * 0x11111111), I(0));
                for(u32 h = 0; h < 2; ++h) {
                    s.index[h] = pack_nibbles(at, h) ^ flip_v;
                    s.index2[h] = pack_nibbles(at_s, h) ^ flip_s;
                }
                const I colour(0x00FFFFFF);
                const I alpha_field(static_cast<i32>(0xFF000000u));
                const I q0 = c.q[0];
                const I q1 = c.q[1];
                s.c.q[0] = (xsimd::select(swap_v, q1, q0) & colour) | (xsimd::select(swap_s, q1, q0) & alpha_field);
                s.c.q[1] = (xsimd::select(swap_v, q0, q1) & colour) | (xsimd::select(swap_s, q0, q1) & alpha_field);
                return s;
            }

            // evaluate: the judge of every candidate. X is mode 4's index selection.
            template<u32 M, u32 X>
            [[nodiscard]] auto evaluate(const Cand& c) const -> Scored {
                if constexpr(M == 4) {
                    if constexpr(X != 0) {
                        return evaluate_split<4, 3, 2>(c);
                    } else {
                        return evaluate_split<4, 2, 3>(c);
                    }
                } else if constexpr(M == 5) {
                    return evaluate_split<5, 2, 2>(c);
                } else {
                    return evaluate_joint<M>(c);
                }
            }

            void record(const Scored& s, const BI& active) {
                take(active & to_bi(s.error < mb.error), s, mb);
                take(active & to_bi(s.error < best.error), s, best);
            }
            template<u32 M, u32 X>
            auto consider(const Cand& c, const BI& active) -> Scored {
                const Scored s = evaluate<M, X>(c);
                record(s, active);
                return s;
            }

            // ---- Fitting -------------------------------------------------------------------------------------

            // principal_axis_of over all 16 pixels, the C channels of `list` (per lane).
            template<u32 C>
            [[nodiscard]] auto principal_axis(const I (&list)[C]) const -> Axis {
                SLOP_PROFILE(stage_in_lines);
                Axis ax;
                const F inv_n(1.0f / 16.0f);
                for(u32 c = 0; c < 4; ++c) { ax.mean[c] = sum16(x[c]) * inv_n; }
                F y[C][16];
                for(u32 j = 0; j < C; ++j) {
                    const F scale = pick_f(list[j], F(p.root_w[0]), F(p.root_w[1]), F(p.root_w[2]), F(p.root_w[3]));
                    const F mean = pick_f(list[j], ax.mean[0], ax.mean[1], ax.mean[2], ax.mean[3]);
                    for(u32 i = 0; i < 16; ++i) { y[j][i] = scale * (pick_f(list[j], x[0][i], x[1][i], x[2][i], x[3][i]) - mean); }
                }
                F mm[C][C];
                for(u32 j = 0; j < C; ++j) {
                    for(u32 k = j; k < C; ++k) {
                        F t[16];
                        for(u32 i = 0; i < 16; ++i) { t[i] = y[j][i] * y[k][i]; }
                        mm[j][k] = sum16(t);
                        mm[k][j] = mm[j][k];
                    }
                }
                F trace(0.0f);
                for(u32 j = 0; j < C; ++j) { trace = trace + mm[j][j]; }
                BF ok = trace > F(0.0f);
                const F inv_trace = F(1.0f) / trace;
                I column(0);
                F diag = mm[0][0];
                for(u32 j = 1; j < C; ++j) {
                    const BF gt = mm[j][j] > diag;
                    column = xsimd::select(to_bi(gt), I(static_cast<i32>(j)), column);
                    diag = xsimd::select(gt, mm[j][j], diag);
                }
                for(u32 j = 0; j < C; ++j) {
                    for(u32 k = 0; k < C; ++k) { mm[j][k] = mm[j][k] * inv_trace; }
                }
                F v[C];
                for(u32 j = 0; j < C; ++j) {
                    v[j] = mm[j][0];
                    for(u32 k = 1; k < C; ++k) { v[j] = xsimd::select(to_bf(column == I(static_cast<i32>(k))), mm[j][k], v[j]); }
                }
                for(u32 iteration = 0; iteration < 3; ++iteration) {
                    F u[C];
                    for(u32 j = 0; j < C; ++j) {
                        u[j] = F(0.0f);
                        for(u32 k = 0; k < C; ++k) { u[j] = u[j] + (mm[j][k] * v[k]); }
                    }
                    for(u32 j = 0; j < C; ++j) { v[j] = u[j]; }
                }
                F vv(0.0f);
                for(u32 j = 0; j < C; ++j) { vv = vv + (v[j] * v[j]); }
                ok = ok & (vv > F(0.0f));
                const F inv_vv = F(1.0f) / vv;
                for(u32 c = 0; c < 4; ++c) {
                    ax.v[c] = F(0.0f);
                    for(u32 j = 0; j < C; ++j) { ax.v[c] = xsimd::select(to_bf(list[j] == I(static_cast<i32>(c))), v[j], ax.v[c]); }
                    ax.v[c] = xsimd::select(ok, ax.v[c], F(0.0f));
                }
                for(u32 i = 0; i < 16; ++i) {
                    F dot(0.0f);
                    for(u32 j = 0; j < C; ++j) { dot = dot + (y[j][i] * v[j]); }
                    ax.t[i] = xsimd::select(ok, dot * inv_vv, F(0.0f));
                }
                ax.lo = xsimd::select(ok, min16(ax.t), F(0.0f));
                ax.hi = xsimd::select(ok, max16(ax.t), F(0.0f));
                return ax;
            }

            // line_of: the axis's extreme projections as endpoints.
            [[nodiscard]] auto line_of(const Axis& ax) const -> Line {
                Line line;
                for(u32 c = 0; c < 4; ++c) {
                    const F u = p.root_w[c] > 0.0f ? ax.v[c] / F(p.root_w[c]) : F(0.0f);
                    line.a[c] = clamp_of(ax.mean[c] + (u * ax.lo), F(0.0f), F(255.0f));
                    line.b[c] = clamp_of(ax.mean[c] + (u * ax.hi), F(0.0f), F(255.0f));
                }
                return line;
            }

            // stray_channel: the colour channel furthest off the block's axis.
            [[nodiscard]] auto stray_channel(const Axis& ax) const -> I {
                I worst(0);
                F worst_error(-1.0f);
                for(u32 c = 0; c < 3; ++c) {
                    F t[16];
                    for(u32 i = 0; i < 16; ++i) {
                        const F y = F(p.root_w[c]) * (x[c][i] - ax.mean[c]);
                        const F r = y - (ax.v[c] * ax.t[i]);
                        t[i] = r * r;
                    }
                    const F e = sum16(t);
                    const BF gt = e > worst_error;
                    worst_error = xsimd::select(gt, e, worst_error);
                    worst = xsimd::select(to_bi(gt), I(static_cast<i32>(c)), worst);
                }
                return worst;
            }

            // least_squares into one subset's line, in the channels of chmask (per lane); whether it applied.
            [[nodiscard]] auto least_squares(const F (&in)[16], const F (&beta)[16], const I& chmask, Line& line) const -> BI {
                SLOP_PROFILE(stage_in_lines);
                F alpha[16];
                for(u32 i = 0; i < 16; ++i) { alpha[i] = in[i] - beta[i]; }
                const auto dot = [](const F (&a)[16], const F (&b)[16]) {
                    F t[16];
                    for(u32 i = 0; i < 16; ++i) { t[i] = a[i] * b[i]; }
                    return sum16(t);
                };
                const F aa = dot(alpha, alpha);
                const F ab = dot(alpha, beta);
                const F bb = dot(beta, beta);
                const F det = (aa * bb) - (ab * ab);
                const BI ok = to_bi(det > ((F(1e-4f) * aa) * bb));
                if(!xsimd::any(ok)) { return ok; }
                const F inv_det = F(1.0f) / det;
                for(u32 c = 0; c < 4; ++c) {
                    const BI has = ok & bit(chmask, c);
                    if(!xsimd::any(has)) { continue; }
                    const F xa = dot(alpha, x[c]);
                    const F xb = dot(beta, x[c]);
                    const F a = clamp_of(((xa * bb) - (xb * ab)) * inv_det, F(0.0f), F(255.0f));
                    const F b = clamp_of(((xb * aa) - (xa * ab)) * inv_det, F(0.0f), F(255.0f));
                    line.a[c] = xsimd::select(to_bf(has), a, line.a[c]);
                    line.b[c] = xsimd::select(to_bf(has), b, line.b[c]);
                }
                return ok;
            }

            // decoded_lines: a candidate's decoded endpoints as lines per subset, in output channels.
            template<u32 M>
            [[nodiscard]] static auto decoded_lines(const Cand& c) -> Lines {
                constexpr Mode m = modes[M];
                I d[6][4];
                decoded<M>(c, d);
                Lines l = zero_lines();
                for(u32 r = 0; r < m.subsets; ++r) {
                    for(u32 e = 0; e < 2; ++e) {
                        const I (&de)[4] = d[(2 * r) + e];
                        I v[4] = {de[0], de[1], de[2], de[3]};
                        if constexpr(m.rotation_bits != 0) {
                            const I rot = rotation_of(c.meta);
                            const BI r1 = rot == I(1);
                            const BI r2 = rot == I(2);
                            const BI r3 = rot == I(3);
                            v[0] = xsimd::select(r1, de[3], de[0]);
                            v[1] = xsimd::select(r2, de[3], de[1]);
                            v[2] = xsimd::select(r3, de[3], de[2]);
                            v[3] = xsimd::select(r1, de[0], xsimd::select(r2, de[1], xsimd::select(r3, de[2], de[3])));
                        }
                        F (&out)[4] = e == 0 ? l.l[r].a : l.l[r].b;
                        for(u32 ch = 0; ch < 4; ++ch) { out[ch] = to_f(v[ch]); }
                    }
                }
                return l;
            }

            // ---- Quantization ----------------------------------------------------------------------------------

            // quantize_mode: per endpoint and p-bit value, the fields nearest the lines' ends (rotated for modes 4, 5).
            template<u32 M>
            [[nodiscard]] auto quantize(const Lines& lines, const I& rot) const -> Quant {
                SLOP_PROFILE(stage_in_quantize);
                constexpr Mode m = modes[M];
                constexpr i32 hp = m.pbits == PBits::None ? 0 : 1;
                constexpr u32 P = hp != 0 ? 2u : 1u;
                constexpr i32 alpha_bits = m.alpha_bits == 0 ? static_cast<i32>(m.color_bits) : static_cast<i32>(m.alpha_bits);
                constexpr bool rotates = m.rotation_bits != 0;
                BF r1(false);
                BF r2(false);
                BF r3(false);
                if constexpr(rotates) {
                    r1 = to_bf(rot == I(1));
                    r2 = to_bf(rot == I(2));
                    r3 = to_bf(rot == I(3));
                }
                // field f holds channel perm[f]
                const auto field_of = [&](const F (&v)[4], u32 f) -> F {
                    if constexpr(!rotates) {
                        return v[f];
                    } else {
                        if(f == 0) { return xsimd::select(r1, v[3], v[0]); }
                        if(f == 1) { return xsimd::select(r2, v[3], v[1]); }
                        if(f == 2) { return xsimd::select(r3, v[3], v[2]); }
                        return xsimd::select(r1, v[0], xsimd::select(r2, v[1], xsimd::select(r3, v[2], v[3])));
                    }
                };
                F wf[4];
                for(u32 f = 0; f < 4; ++f) { wf[f] = field_of(w, f); }
                if constexpr(m.alpha_bits == 0) { wf[3] = F(0.0f); }
                Quant out;
                for(u32 e = 0; e < 2u * m.subsets; ++e) {
                    const Line& ln = lines.l[e >> 1];
                    const F (&end)[4] = (e & 1u) != 0 ? ln.b : ln.a;
                    F target[4];
                    for(u32 f = 0; f < 4; ++f) { target[f] = field_of(end, f); }
                    for(u32 pb = 0; pb < P; ++pb) {
                        I packed(0);
                        F err[4];
                        for(u32 f = 0; f < 4; ++f) {
                            const i32 bits = f < 3 ? static_cast<i32>(m.color_bits) : alpha_bits;
                            const i32 nb = bits + hp;
                            const i32 top = (1 << bits) - 1;
                            const f32 scale = static_cast<f32>((1 << nb) - 1) * (1.0f / 255.0f);
                            const F xv = target[f] * F(scale);
                            const F estimate = hp != 0 ? (xv - F(static_cast<f32>(pb))) * F(0.5f) : xv;
                            const I rounded = to_i(max_of(estimate, F(0.0f)) + F(0.5f));
                            I best_q(0);
                            F best_e(no_error);
                            for(i32 delta = -1; delta <= 1; ++delta) {
                                const I field = xsimd::min(xsimd::max(rounded + I(delta), I(0)), I(top));
                                const I code = (field << hp) | I(static_cast<i32>(pb));
                                const F v = to_f((code << (8 - nb)) | (code >> ((2 * nb) - 8)));
                                const F dv = v - target[f];
                                const F e2 = dv * dv;
                                const BF better = e2 < best_e;
                                best_e = xsimd::select(better, e2, best_e);
                                best_q = xsimd::select(to_bi(better), field, best_q);
                            }
                            if(!(f == 3 && m.alpha_bits == 0)) { packed = packed | (best_q << static_cast<i32>(8 * f)); }
                            err[f] = wf[f] * best_e;
                        }
                        out.q[e][pb] = packed;
                        out.err[e][pb] = ((err[0] + err[1]) + err[2]) + err[3];
                    }
                    if constexpr(P == 1) {
                        out.q[e][1] = out.q[e][0];
                        out.err[e][1] = out.err[e][0];
                    }
                }
                return out;
            }

            // make: a candidate from per-endpoint p-bit choices.
            template<u32 M>
            [[nodiscard]] static auto make(const Quant& qt, const I& meta, const I (&pick)[6]) -> Cand {
                constexpr Mode m = modes[M];
                Cand c;
                c.meta = meta;
                for(u32 e = 0; e < 6; ++e) { c.q[e] = I(0); }
                for(u32 e = 0; e < 2u * m.subsets; ++e) {
                    c.q[e] = xsimd::select(pick[e] != I(0), qt.q[e][1], qt.q[e][0]);
                    if constexpr(m.pbits != PBits::None) { c.meta = c.meta | (pick[e] << static_cast<i32>(meta_p + e)); }
                }
                return c;
            }

            // one_colours: the subsets of `s` whose pixels are all one colour, packed from the one-colour tables.
            template<u32 M, u32 X>
            [[nodiscard]] auto one_colours(const Scored& s, BI active) -> Scored {
                constexpr Mode m = modes[M];
                constexpr u32 NS = m.subsets;
                if constexpr(NS < 2) {
                    return s;
                } else {
                    active = active & to_bi(s.error > F(0.0f));
                    if(!xsimd::any(active)) { return s; }
                    constexpr bool alpha = m.alpha_bits != 0;
                    constexpr u32 channels = alpha ? 4u : 3u;
                    constexpr i32 compared = alpha ? -1 : 0x00FFFFFF;
                    constexpr u32 first_table = one_colour_first[M];
                    constexpr u32 combos = one_colour_count[M];
                    I one;
                    I two;
                    masks_kept<NS>(partition_of(s.c.meta), one, two);
                    const I members[3] = {~(one | two) & I(0xFFFF), one, two};
                    Cand c = s.c;
                    BI any(false);
                    for(u32 r = 0; r < NS; ++r) {
                        BI ok = active & to_bi(s.sub[r] > F(0.0f));
                        if(!xsimd::any(ok)) { continue; }
                        const I in = members[r];
                        I first = px[15];
                        for(u32 k = 15; k-- > 0;) { first = xsimd::select(bit(in, k), px[k], first); }
                        const I colour = first & I(compared);
                        I same(0);
                        for(u32 i = 0; i < 16; ++i) { same = same | xsimd::select((px[i] & I(compared)) == colour, I(static_cast<i32>(1u << i)), I(0)); }
                        ok = ok & ((same & in) == in);
                        if(!xsimd::any(ok)) { continue; }
                        I v[4];
                        for(u32 ch = 0; ch < channels; ++ch) { v[ch] = (first >> static_cast<i32>(8 * ch)) & I(0xFF); }
                        I pick(0);
                        F lowest(no_error);
                        for(u32 j = 0; j < combos; ++j) {
                            F miss(0.0f);
                            for(u32 ch = 0; ch < channels; ++ch) {
                                const I e = I::gather(one_colour_table.entry[first_table + j], v[ch]);
                                miss = miss + (w[ch] * to_f((e >> 16) & I(0xFFFF)));
                            }
                            const BF less = miss < lowest;
                            lowest = xsimd::select(less, miss, lowest);
                            pick = xsimd::select(to_bi(less), I(static_cast<i32>(j)), pick);
                        }
                        for(u32 ch = 0; ch < channels; ++ch) {
                            const I pair = I::gather(one_colour_table.entry[first_table], (pick << 8) + v[ch]);
                            const I keep(static_cast<i32>(~(0xFFu << (8 * ch))));
                            const auto at = static_cast<i32>(8 * ch);
                            c.q[2 * r] = xsimd::select(ok, (c.q[2 * r] & keep) | ((pair & I(0xFF)) << at), c.q[2 * r]);
                            c.q[(2 * r) + 1] = xsimd::select(ok, (c.q[(2 * r) + 1] & keep) | (((pair >> 8) & I(0xFF)) << at), c.q[(2 * r) + 1]);
                        }
                        I p0(0);
                        I p1(0);
                        if constexpr(m.pbits == PBits::Shared) {
                            p0 = pick & I(1);
                            p1 = pick;
                        } else if constexpr(m.pbits == PBits::Unique) {
                            p0 = pick & I(1);
                            p1 = pick >> 1;
                        }
                        const auto b0 = static_cast<i32>(meta_p + (2 * r));
                        const I meta = (c.meta & I(static_cast<i32>(~(3u << b0)))) | (p0 << b0) | (p1 << (b0 + 1));
                        c.meta = xsimd::select(ok, meta, c.meta);
                        any = any | ok;
                    }
                    if(!xsimd::any(any)) { return s; }
                    const Scored t = consider<M, X>(c, any);
                    Scored out = s;
                    take(any & to_bi(t.error < s.error), t, out);
                    return out;
                }
            }

            // fit: the lines quantized, with the nearest p-bits or (search) every p-bit choice per subset; every
            // candidate judged; the best of them, then its subsets of one colour packed exactly.
            template<u32 M, u32 X>
            [[nodiscard]] auto fit(const Lines& lines, const I& part, const I& rot, bool search, const BI& active) -> Scored {
                constexpr Mode m = modes[M];
                constexpr u32 NS = m.subsets;
                const Quant qt = quantize<M>(lines, rot);
                const I meta = part | (rot << meta_rotation) | I(static_cast<i32>((X << meta_isel) | (M << meta_mode)));
                I pick[6];
                for(u32 e = 0; e < 6; ++e) { pick[e] = I(0); }
                if constexpr(m.pbits == PBits::None) {
                    return one_colours<M, X>(consider<M, X>(make<M>(qt, meta, pick), active), active);
                } else {
                    if(!search) {
                        for(u32 r = 0; r < NS; ++r) {
                            const u32 e0 = 2 * r;
                            const u32 e1 = e0 + 1;
                            if constexpr(m.pbits == PBits::Shared) {
                                const BF pp = (qt.err[e0][1] + qt.err[e1][1]) < (qt.err[e0][0] + qt.err[e1][0]);
                                pick[e0] = xsimd::select(to_bi(pp), I(1), I(0));
                                pick[e1] = pick[e0];
                            } else {
                                pick[e0] = xsimd::select(to_bi(qt.err[e0][1] < qt.err[e0][0]), I(1), I(0));
                                pick[e1] = xsimd::select(to_bi(qt.err[e1][1] < qt.err[e1][0]), I(1), I(0));
                            }
                        }
                        return one_colours<M, X>(consider<M, X>(make<M>(qt, meta, pick), active), active);
                    }
                    constexpr u32 combos = m.pbits == PBits::Shared ? 2u : 4u;
                    const auto picks_of = [&](u32 r, const I& j) {
                        if constexpr(m.pbits == PBits::Shared) {
                            pick[2 * r] = j;
                            pick[(2 * r) + 1] = j;
                        } else {
                            pick[2 * r] = j & I(1);
                            pick[(2 * r) + 1] = j >> 1;
                        }
                    };
                    Scored winner = none();
                    I choice[3] = {I(0), I(0), I(0)};
                    F choice_error[3] = {F(no_error), F(no_error), F(no_error)};
                    for(u32 j = 0; j < combos; ++j) {
                        for(u32 r = 0; r < NS; ++r) { picks_of(r, I(static_cast<i32>(j))); }
                        const Scored s = consider<M, X>(make<M>(qt, meta, pick), active);
                        take(to_bi(s.error < winner.error), s, winner);
                        for(u32 r = 0; r < NS; ++r) {
                            const BF better = s.sub[r] < choice_error[r];
                            choice_error[r] = xsimd::select(better, s.sub[r], choice_error[r]);
                            choice[r] = xsimd::select(to_bi(better), I(static_cast<i32>(j)), choice[r]);
                        }
                    }
                    BI mixed(false);
                    for(u32 r = 1; r < NS; ++r) { mixed = mixed | (choice[r] != choice[0]); }
                    const BI mx = mixed & active;
                    if(xsimd::any(mx)) {
                        for(u32 r = 0; r < NS; ++r) { picks_of(r, choice[r]); }
                        const Scored s = consider<M, X>(make<M>(qt, meta, pick), mx);
                        take(mx & to_bi(s.error < winner.error), s, winner);
                    }
                    return one_colours<M, X>(winner, active);
                }
            }

            // refine: least squares from the indices of s, in its mode, partition and rotation, while that improves it.
            template<u32 M, u32 X>
            void refine(Scored s, u32 passes, bool search, BI active) {
                constexpr Mode m = modes[M];
                constexpr u32 NS = m.subsets;
                for(u32 pass = 0; pass < passes; ++pass) {
                    active = active & to_bi(s.error != F(no_error)) & to_bi(s.error > F(0.0f));
                    if(!xsimd::any(active)) { return; }
                    Lines l = decoded_lines<M>(s.c);
                    BI any(false);
                    if constexpr(m.index2_bits == 0) {
                        // Alpha only where it is encoded and varies; an opaque block's alpha ends stay at 255.
                        I ls(7);
                        if constexpr(m.alpha_bits != 0) {
                            ls = xsimd::select(opaque, I(7), I(15));
                            for(u32 r = 0; r < NS; ++r) {
                                l.l[r].a[3] = xsimd::select(to_bf(opaque), F(255.0f), l.l[r].a[3]);
                                l.l[r].b[3] = xsimd::select(to_bf(opaque), F(255.0f), l.l[r].b[3]);
                            }
                        }
                        I one;
                        I two;
                        masks_kept<NS>(partition_of(s.c.meta), one, two);
                        const I members[3] = {~(one | two) & I(0xFFFF), one, two};
                        F wk[16];
                        for(u32 i = 0; i < 16; ++i) { wk[i] = to_f(weight_lane<m.index_bits>(nibble(s.index, i))) * F(1.0f / 64.0f); }
                        for(u32 r = 0; r < NS; ++r) {
                            F in[16];
                            member_lanes(members[r], in);
                            F beta[16];
                            for(u32 i = 0; i < 16; ++i) { beta[i] = in[i] * wk[i]; }
                            any = least_squares(in, beta, ls, l.l[r]) | any;
                        }
                    } else {
                        constexpr u32 BV = M == 4 && X == 0 ? 2u : (M == 4 ? 3u : 2u);
                        constexpr u32 BS = M == 4 && X == 0 ? 3u : 2u;
                        const I rot = rotation_of(s.c.meta);
                        const I scalar_bit = V::pow2(xsimd::select(rot == I(0), I(3), rot - I(1)));
                        F in[16];
                        for(u32 i = 0; i < 16; ++i) { in[i] = F(1.0f); }
                        F beta[16];
                        for(u32 i = 0; i < 16; ++i) { beta[i] = to_f(weight_lane<BV>(nibble(s.index, i))) * F(1.0f / 64.0f); }
                        any = least_squares(in, beta, I(15) & ~scalar_bit, l.l[0]) | any;
                        for(u32 i = 0; i < 16; ++i) { beta[i] = to_f(weight_lane<BS>(nibble(s.index2, i))) * F(1.0f / 64.0f); }
                        any = least_squares(in, beta, scalar_bit, l.l[0]) | any;
                    }
                    active = active & any;
                    if(!xsimd::any(active)) { return; }
                    const Scored t = fit<M, X>(l, partition_of(s.c.meta), rotation_of(s.c.meta), search, active);
                    active = active & to_bi(t.error < s.error);
                    take(active, t, s);
                }
            }

            template<u32 bits>
            [[nodiscard]] static auto weight_lane(const I& k) -> I {
                if constexpr(bits == 2) {
                    return (((k << 6) + I(1)) * I(21846)) >> 16;
                } else if constexpr(bits == 3) {
                    return (((k << 6) + I(3)) * I(9363)) >> 16;
                } else {
                    return (((k << 6) + I(7)) * I(4370)) >> 16;
                }
            }

            // ---- Hill climbs (bc7.cpp's climbed_joint, FieldScreen, climbed_split) ------------------------------
            // A lane climbs until its own climb ends (a full cycle of steps keeps nothing, or the sweep limit); the
            // lanes that have ended keep their candidate while the others go on.

            // A field of mode M decoded (decode_field): q with p-bit pb, field f.
            template<u32 M>
            [[nodiscard]] static auto decode_field(const I& q, const I& pb, u32 f) -> I {
                constexpr Mode m = modes[M];
                constexpr u32 hp = m.pbits == PBits::None ? 0u : 1u;
                const u32 bits = f < 3 ? m.color_bits : m.alpha_bits;
                if(bits == 0) { return I(255); }
                const u32 nb = bits + hp;
                const I code = hp != 0 ? ((q << 1) | pb) : q;
                return (code << static_cast<i32>(8 - nb)) | (code >> static_cast<i32>((2 * nb) - 8));
            }

            // climbed_joint<M> (modes 0-3, 6, 7) for the climbs of a queue of blocks: each field's moves screened in
            // every subset at once (FieldScreen), then the p-bit flips; the summit judged once. A lane whose climb
            // has ended (a full cycle of steps kept nothing, or the sweep limit) takes the next block of the queue
            // at the end of a cycle. alpha_field: the alpha field moves too (blocks with alpha in modes 6 and 7).
            // The first n blocks of the queue are the group's lanes.
            template<u32 M, u32 X>
            void climbs_joint(const u16* queue, u32 count, bool pairs, bool alpha_field) {
                constexpr Mode m = modes[M];
                constexpr u32 NS = m.subsets;
                constexpr u32 E = 1u << m.index_bits;
                constexpr u32 channels = m.alpha_bits != 0 ? 4u : 3u;
                constexpr bool has_p = m.pbits != PBits::None;
                const u32 move_count = pairs ? 8u : 4u;
                const u32 fields = m.alpha_bits != 0 && alpha_field ? 4u : 3u;
                const u32 steps = fields + (has_p ? 1u : 0u);
                const I steps_i(static_cast<i32>(steps));
                const I sweeps(static_cast<i32>(hill_climb_sweeps));
                begin(M);
                Cand c = mb.c;
                BF m1[16];
                BF m2[16];
                BF member[3][16];
                const auto subsets = [&] {
                    I one;
                    I two;
                    masks_kept<NS>(partition_of(c.meta), one, two);
                    for(u32 i = 0; i < 16; ++i) {
                        m1[i] = NS >= 2 ? to_bf(bit(one, i)) : BF(false);
                        m2[i] = NS >= 3 ? to_bf(bit(two, i)) : BF(false);
                        member[0][i] = ~(m1[i] | m2[i]);
                        member[1][i] = m1[i];
                        member[2][i] = m2[i];
                    }
                };
                subsets();
                // Pixel i's subset's value of v.
                const auto pick = [&](u32 i, const F (&v)[3]) -> F {
                    F r = v[0];
                    if constexpr(NS >= 2) { r = xsimd::select(m1[i], v[1], r); }
                    if constexpr(NS >= 3) { r = xsimd::select(m2[i], v[2], r); }
                    return r;
                };
                // Each subset's sum of the pixels' lowest errors (the scalar's 1 / 0 products, as selects).
                const auto sums = [&](const F (&lowest)[16], F (&out)[3]) {
                    for(u32 r = 0; r < 3; ++r) { out[r] = F(0.0f); }
                    for(u32 r = 0; r < NS; ++r) {
                        F t[16];
                        for(u32 i = 0; i < 16; ++i) { t[i] = xsimd::select(member[r][i], lowest[i], F(0.0f)); }
                        out[r] = sum16(t);
                    }
                };
                // FieldScreen::reset: per entry, each pixel's error in the channels other than f (the scalar adds
                // 0 * diff^2 = +0 for f, which leaves the sum as it is).
                F rest[E][16];
                const auto reset = [&](const I (&d)[6][4], u32 f) {
                    for(u32 k = 0; k < E; ++k) {
                        F ent[4][3];
                        for(u32 ch = 0; ch < channels; ++ch) {
                            for(u32 r = 0; r < 3; ++r) { ent[ch][r] = F(0.0f); }
                            for(u32 r = 0; r < NS; ++r) { ent[ch][r] = entry(to_f(d[2 * r][ch]), to_f(d[(2 * r) + 1][ch]), weight_table[m.index_bits][k]); }
                        }
                        for(u32 i = 0; i < 16; ++i) {
                            F e(0.0f);
                            for(u32 ch = 0; ch < channels; ++ch) {
                                if(ch == f) { continue; }
                                const F diff = pick(i, ent[ch]) - x[ch][i];
                                e = e + (w[ch] * (diff * diff));
                            }
                            rest[k][i] = e;
                        }
                    }
                };
                // FieldScreen::error: each subset's error with field f decoding to lo and hi.
                const auto screen_error = [&](const I (&lo)[3], const I (&hi)[3], u32 f, F (&out)[3]) {
                    F ent[E][3];
                    for(u32 k = 0; k < E; ++k) {
                        for(u32 r = 0; r < 3; ++r) { ent[k][r] = F(0.0f); }
                        for(u32 r = 0; r < NS; ++r) { ent[k][r] = entry(to_f(lo[r]), to_f(hi[r]), weight_table[m.index_bits][k]); }
                    }
                    const F wf = w[f];
                    F lowest[16];
                    for(u32 i = 0; i < 16; ++i) {
                        F low(no_error);
                        for(u32 k = 0; k < E; ++k) {
                            const F diff = pick(i, ent[k]) - x[f][i];
                            const F e = rest[k][i] + (wf * (diff * diff));
                            low = xsimd::select(e < low, e, low);
                        }
                        lowest[i] = low;
                    }
                    sums(lowest, out);
                };
                // FieldScreen::whole: each subset's error in every channel.
                const auto screen_whole = [&](const I (&d)[6][4], F (&out)[3]) {
                    F lowest[16];
                    for(u32 i = 0; i < 16; ++i) { lowest[i] = F(no_error); }
                    for(u32 k = 0; k < E; ++k) {
                        F ent[4][3];
                        for(u32 ch = 0; ch < channels; ++ch) {
                            for(u32 r = 0; r < 3; ++r) { ent[ch][r] = F(0.0f); }
                            for(u32 r = 0; r < NS; ++r) { ent[ch][r] = entry(to_f(d[2 * r][ch]), to_f(d[(2 * r) + 1][ch]), weight_table[m.index_bits][k]); }
                        }
                        for(u32 i = 0; i < 16; ++i) {
                            F e(0.0f);
                            for(u32 ch = 0; ch < channels; ++ch) {
                                const F diff = pick(i, ent[ch]) - x[ch][i];
                                e = e + (w[ch] * (diff * diff));
                            }
                            lowest[i] = xsimd::select(e < lowest[i], e, lowest[i]);
                        }
                    }
                    sums(lowest, out);
                };
                u32 next = n;
                I quiet(0);
                I used(0);  // cycles of steps run
                BI running = live;
                for(;;) {
                    const BI ended = running & ((quiet >= steps_i) | (used >= sweeps));
                    if(xsimd::any(ended)) {
                        static_cast<void>(consider<M, X>(c, ended));
                        add_summits(c, ended & (quiet >= steps_i), pairs);
                        running = running & ~ended;
                        const u32 fresh = refill(ended, queue, count, next);
                        if(fresh != 0) {
                            const BI f = lanes_of(fresh);
                            take(f, mb.c, c);
                            quiet = xsimd::select(f, I(0), quiet);
                            used = xsimd::select(f, I(0), used);
                            running = running | f;
                            subsets();
                        }
                    }
                    if(!xsimd::any(running)) { break; }
                    for(u32 step = 0; step < steps; ++step) {
                        const BI on = running & (quiet < steps_i);
                        if(!xsimd::any(on)) { break; }
                        BI changed(false);
                        if(step < fields) {
                            const u32 f = step;
                            const auto at = static_cast<i32>(8 * f);
                            const I top((1 << (f < 3 ? m.color_bits : m.alpha_bits)) - 1);
                            const I keep(static_cast<i32>(~(0xFFu << (8 * f))));
                            I d[6][4];
                            decoded<M>(c, d);
                            reset(d, f);
                            I lo[3] = {I(0), I(0), I(0)};
                            I hi[3] = {I(0), I(0), I(0)};
                            for(u32 r = 0; r < NS; ++r) {
                                lo[r] = d[2 * r][f];
                                hi[r] = d[(2 * r) + 1][f];
                            }
                            F current[3];
                            screen_error(lo, hi, f, current);
                            for(u32 mv = 0; mv < move_count; ++mv) {
                                I lo2[3] = {lo[0], lo[1], lo[2]};
                                I hi2[3] = {hi[0], hi[1], hi[2]};
                                I qa[3];
                                I qb[3];
                                BI moved[3] = {BI(false), BI(false), BI(false)};
                                BI any(false);
                                for(u32 r = 0; r < NS; ++r) {
                                    qa[r] = ((c.q[2 * r] >> at) & I(0xFF)) + I(climb_moves[mv][0]);
                                    qb[r] = ((c.q[(2 * r) + 1] >> at) & I(0xFF)) + I(climb_moves[mv][1]);
                                    moved[r] = on & (qa[r] >= I(0)) & (qb[r] >= I(0)) & (qa[r] <= top) & (qb[r] <= top) & to_bi(current[r] > F(0.0f));
                                    const I pa = (c.meta >> static_cast<i32>(meta_p + (2 * r))) & I(1);
                                    const I pb = (c.meta >> static_cast<i32>(meta_p + (2 * r) + 1)) & I(1);
                                    lo2[r] = xsimd::select(moved[r], decode_field<M>(qa[r], pa, f), lo[r]);
                                    hi2[r] = xsimd::select(moved[r], decode_field<M>(qb[r], pb, f), hi[r]);
                                    any = any | moved[r];
                                }
                                if(!xsimd::any(any)) { continue; }
                                F e[3];
                                screen_error(lo2, hi2, f, e);
                                for(u32 r = 0; r < NS; ++r) {
                                    const BI better = moved[r] & to_bi(e[r] < current[r]);
                                    c.q[2 * r] = xsimd::select(better, (c.q[2 * r] & keep) | (qa[r] << at), c.q[2 * r]);
                                    c.q[(2 * r) + 1] = xsimd::select(better, (c.q[(2 * r) + 1] & keep) | (qb[r] << at), c.q[(2 * r) + 1]);
                                    lo[r] = xsimd::select(better, lo2[r], lo[r]);
                                    hi[r] = xsimd::select(better, hi2[r], hi[r]);
                                    current[r] = xsimd::select(to_bf(better), e[r], current[r]);
                                    changed = changed | better;
                                }
                            }
                        } else if constexpr(has_p) {
                            // p-bit flips, screened by each subset's error in every channel.
                            I d[6][4];
                            decoded<M>(c, d);
                            F current[3];
                            screen_whole(d, current);
                            constexpr u32 flips = m.pbits == PBits::Unique ? 2u : 1u;
                            for(u32 e = 0; e < flips; ++e) {
                                Cand t = c;
                                for(u32 r = 0; r < NS; ++r) {
                                    const u32 flip = m.pbits == PBits::Unique ? 1u << (meta_p + (2 * r) + e) : 3u << (meta_p + (2 * r));
                                    t.meta = t.meta ^ I(static_cast<i32>(flip));
                                }
                                I dt[6][4];
                                decoded<M>(t, dt);
                                F flipped[3];
                                screen_whole(dt, flipped);
                                for(u32 r = 0; r < NS; ++r) {
                                    const BI better = on & to_bi(flipped[r] < current[r]);
                                    const I bits_r(static_cast<i32>(3u << (meta_p + (2 * r))));
                                    c.meta = xsimd::select(better, (c.meta & ~bits_r) | (t.meta & bits_r), c.meta);
                                    current[r] = xsimd::select(to_bf(better), flipped[r], current[r]);
                                    changed = changed | better;
                                }
                            }
                        }
                        quiet = xsimd::select(on, xsimd::select(changed, I(0), quiet + I(1)), quiet);
                    }
                    used = used + xsimd::select(running, I(1), I(0));
                }
            }

            // climbed_split (modes 4 and 5) for the climbs of a queue of blocks: every move judged; a climb is done
            // once a full cycle of fields keeps nothing. Lanes refill as in climbs_joint.
            template<u32 M, u32 X>
            void climbs_split(const u16* queue, u32 count, bool pairs) {
                constexpr Mode m = modes[M];
                const u32 move_count = pairs ? 8u : 4u;
                const I sweeps(static_cast<i32>(hill_climb_sweeps));
                begin(M);
                Scored s = mb;
                u32 next = n;
                I quiet(0);
                I used(0);
                BI running = live;
                for(;;) {
                    const BI flat = to_bi(~(s.error > F(0.0f)));
                    const BI ended = running & ((quiet >= I(4)) | flat | (used >= sweeps));
                    if(xsimd::any(ended)) {
                        add_summits(s.c, ended & ((quiet >= I(4)) | flat), pairs);
                        running = running & ~ended;
                        const u32 fresh = refill(ended, queue, count, next);
                        if(fresh != 0) {
                            const BI f = lanes_of(fresh);
                            take(f, mb, s);
                            quiet = xsimd::select(f, I(0), quiet);
                            used = xsimd::select(f, I(0), used);
                            running = running | f;
                        }
                    }
                    if(!xsimd::any(running)) { break; }
                    for(u32 f = 0; f < 4; ++f) {
                        const BI on = running & (quiet < I(4)) & to_bi(s.error > F(0.0f));
                        if(!xsimd::any(on)) { break; }
                        const auto at = static_cast<i32>(8 * f);
                        const I top((1 << (f < 3 ? m.color_bits : m.alpha_bits)) - 1);
                        const I keep(static_cast<i32>(~(0xFFu << (8 * f))));
                        BI changed(false);
                        for(u32 mv = 0; mv < move_count; ++mv) {
                            const I qa = ((s.c.q[0] >> at) & I(0xFF)) + I(climb_moves[mv][0]);
                            const I qb = ((s.c.q[1] >> at) & I(0xFF)) + I(climb_moves[mv][1]);
                            const BI ok = on & (qa >= I(0)) & (qb >= I(0)) & (qa <= top) & (qb <= top);
                            if(!xsimd::any(ok)) { continue; }
                            Cand c = s.c;
                            c.q[0] = xsimd::select(ok, (c.q[0] & keep) | (qa << at), c.q[0]);
                            c.q[1] = xsimd::select(ok, (c.q[1] & keep) | (qb << at), c.q[1]);
                            const Scored t = consider<M, X>(c, ok);
                            const BI better = ok & to_bi(t.error < s.error);
                            take(better, t, s);
                            changed = changed | better;
                        }
                        quiet = xsimd::select(on, xsimd::select(changed, I(0), quiet + I(1)), quiet);
                    }
                    used = used + xsimd::select(running, I(1), I(0));
                }
            }

            // The ended lanes store their candidates; each takes the next block of the queue, or leaves the group.
            // The lanes that took a block (bits), whose best and mode's best are loaded (mb is the climb's start).
            [[nodiscard]] auto refill(const BI& ended, const u16* queue, u32 count, u32& next) -> u32 {
                end();
                alignas(64) i32 e[W];
                xsimd::select(ended, I(1), I(0)).store_aligned(e);
                u32 fresh = 0;
                for(u32 l = 0; l < W; ++l) {
                    if(e[l] == 0) { continue; }
                    if(next < count) {
                        id[l] = queue[next++];
                        fresh |= 1u << l;
                    } else {
                        real &= ~(1u << l);
                    }
                }
                if(fresh != 0) {
                    load_pixels();
                    begin(step_mode);
                }
                return fresh;
            }

            // The lanes' summits into their blocks' lists (hill_climb).
            void add_summits(const Cand& c, const BI& reached, bool pairs) const {
                if(!xsimd::any(reached)) { return; }
                alignas(64) i32 meta[W];
                alignas(64) i32 q[6][W];
                alignas(64) i32 ok[W];
                c.meta.store_aligned(meta);
                for(u32 e = 0; e < 6; ++e) { c.q[e].store_aligned(q[e]); }
                xsimd::select(reached, I(1), I(0)).store_aligned(ok);
                for(u32 l = 0; l < W; ++l) {
                    if(ok[l] == 0 || ((real >> l) & 1u) == 0) { continue; }
                    BlockState& b = st[id[l]];
                    const u32 k = b.summit_count < 8 ? b.summit_count++ : 7u;
                    b.summits[k].meta = meta[l];
                    for(u32 e = 0; e < 6; ++e) { b.summits[k].q[e] = q[e][l]; }
                    b.summits[k].pairs = pairs;
                }
            }

            // ---- Steps -------------------------------------------------------------------------------------------

            // solid_candidate: mode 5 with every colour index 1 decoding the block's colour exactly.
            [[nodiscard]] auto solid_candidate() const -> Cand {
                Cand c;
                c.meta = I(5 << meta_mode);
                for(u32 e = 0; e < 6; ++e) { c.q[e] = I(0); }
                for(u32 f = 0; f < 3; ++f) {
                    const I pair = I::gather(solid_table.entry, (px[0] >> static_cast<i32>(8 * f)) & I(0xFF));
                    c.q[0] = c.q[0] | ((pair & I(0xFF)) << static_cast<i32>(8 * f));
                    c.q[1] = c.q[1] | (((pair >> 8) & I(0xFF)) << static_cast<i32>(8 * f));
                }
                const I a = (px[0] >> 24) & I(0xFF);
                c.q[0] = c.q[0] | (a << 24);
                c.q[1] = c.q[1] | (a << 24);
                return c;
            }

            // try_rotation's lines: the other channels on their principal axis, the rotated channel on its range.
            template<u32 C>
            [[nodiscard]] auto rotation_lines(const I& rot) const -> Lines {
                const I scalar = xsimd::select(rot == I(0), I(3), rot - I(1));
                I list[C];
                channels_of<C>(channel_mask & ~V::pow2(scalar), list);
                Line l0 = line_of(principal_axis<C>(list));
                F xs[16];
                for(u32 i = 0; i < 16; ++i) { xs[i] = pick_f(scalar, x[0][i], x[1][i], x[2][i], x[3][i]); }
                const F lo = min16(xs);
                const F hi = max16(xs);
                for(u32 c = 0; c < 4; ++c) {
                    const BF at = to_bf(scalar == I(static_cast<i32>(c)));
                    l0.a[c] = xsimd::select(at, lo, l0.a[c]);
                    l0.b[c] = xsimd::select(at, hi, l0.b[c]);
                }
                Lines l = zero_lines();
                l.l[0] = l0;
                return l;
            }

            // ---- Partition estimates (estimate_partitions, per partition) ----------------------------------------

            template<u32 C>
            struct EstimateBase {
                static constexpr u32 K = C + ((C * (C + 1)) / 2);  // first moments, then the products c <= d
                F mean[4];
                F v[K][16];
                F total[K];
                F start[C];
            };

            template<u32 C>
            void estimate_base(EstimateBase<C>& e, const F (&axis_v)[4]) const {
                constexpr u32 K = EstimateBase<C>::K;
                for(u32 c = 0; c < 4; ++c) { e.mean[c] = c < C ? sum16(x[c]) / F(16.0f) : F(0.0f); }
                for(u32 i = 0; i < 16; ++i) {
                    F y[C];
                    for(u32 c = 0; c < C; ++c) { y[c] = F(p.root_w[c]) * (x[c][i] - e.mean[c]); }
                    u32 k = 0;
                    for(u32 c = 0; c < C; ++c) { e.v[k++][i] = y[c]; }
                    for(u32 c = 0; c < C; ++c) {
                        for(u32 d = c; d < C; ++d) { e.v[k++][i] = y[c] * y[d]; }
                    }
                }
                for(u32 k = 0; k < K; ++k) { e.total[k] = sum16(e.v[k]); }
                // The start of the power iteration: the block's principal axis (any direction when the block has none).
                F length(0.0f);
                for(u32 c = 0; c < C; ++c) {
                    e.start[c] = axis_v[c];
                    length = length + (e.start[c] * e.start[c]);
                }
                const BF flat = ~(length > F(0.0f));
                for(u32 c = 0; c < C; ++c) { e.start[c] = xsimd::select(flat, F(1.0f), e.start[c]); }
                length = xsimd::select(flat, F(static_cast<f32>(C)), length);
                const F inv_length = F(1.0f) / xsimd::sqrt(length);
                for(u32 c = 0; c < C; ++c) { e.start[c] = e.start[c] * inv_length; }
            }

            struct Estimate {
                F bits2;
                F bits3;
            };

            // The subsets' principal lines of a partition per lane (estimate_partitions' lines; the ranking's
            // estimates themselves are estimate_uniform's).
            template<u32 C, u32 NS>
            void estimate_lines(const EstimateBase<C>& e, const I& part, Lines& lines) const {
                constexpr u32 K = EstimateBase<C>::K;
                // Subset 1's pixels and subset 2's, per lane.
                I one(0);
                I two(0);
                F inv[NS];
                masks_of<NS>(part, one, two);
                for(u32 r = 0; r < NS; ++r) { inv[r] = V::lookup64(partition_table.inv[NS - 2][r], part); }
                // The value of the subset that holds pixel i.
                const auto pick = [&](u32 i, const F (&arr)[NS]) -> F {
                    F v = arr[0];
                    if constexpr(NS >= 2) { v = xsimd::select(to_bf(bit(one, i)), arr[1], v); }
                    if constexpr(NS >= 3) { v = xsimd::select(to_bf(bit(two, i)), arr[2], v); }
                    return v;
                };
                // The moments of subsets 1 and 2, then of subset 0 (the rest). (The products by 0 the scalar encoder adds
                // are +0 or -0 and change no sum: a sum from +0 is never -0.)
                F sums[NS][K];
                for(u32 r = 1; r < NS; ++r) {
                    // Pixel i's value where it is in subset r, else +0 (no branch: the subsets differ per partition).
                    F in[16];
                    for(u32 i = 0; i < 16; ++i) { in[i] = xsimd::bitwise_cast<f32>(xsimd::select(bit(r == 1 ? one : two, i), I(-1), I(0))); }
                    for(u32 k = 0; k < K; ++k) {
                        F a(0.0f);
                        for(u32 i = 0; i < 16; ++i) { a = a + (e.v[k][i] & in[i]); }
                        sums[r][k] = a;
                    }
                }
                for(u32 k = 0; k < K; ++k) {
                    F rest = e.total[k] - sums[1][k];
                    if constexpr(NS == 3) { rest = rest - sums[2][k]; }
                    sums[0][k] = rest;
                }
                // subset_axis per subset.
                F dir[C][NS];
                F off[NS];
                F inv_norm[NS];
                for(u32 r = 0; r < NS; ++r) {
                    F mm[C][C];
                    u32 k = C;
                    for(u32 c = 0; c < C; ++c) {
                        for(u32 d = c; d < C; ++d) {
                            const F ee = sums[r][k++] - (sums[r][c] * (sums[r][d] * inv[r]));
                            mm[c][d] = ee;
                            mm[d][c] = ee;
                        }
                    }
                    F trace(0.0f);
                    for(u32 c = 0; c < C; ++c) { trace = trace + mm[c][c]; }
                    F e1[C];
                    for(u32 c = 0; c < C; ++c) {
                        e1[c] = F(0.0f);
                        for(u32 d = 0; d < C; ++d) { e1[c] = e1[c] + (mm[c][d] * e.start[d]); }
                    }
                    F e2[C];
                    for(u32 c = 0; c < C; ++c) {
                        e2[c] = F(0.0f);
                        for(u32 d = 0; d < C; ++d) { e2[c] = e2[c] + (mm[c][d] * e1[d]); }
                    }
                    const F inv_trace = xsimd::select(trace > F(0.0f), F(1.0f) / trace, F(0.0f));
                    F norm(0.0f);
                    for(u32 c = 0; c < C; ++c) {
                        e2[c] = e2[c] * inv_trace;
                        norm = norm + (e2[c] * e2[c]);
                    }
                    const F inv_q = xsimd::select(norm > F(0.0f), F(1.0f) / norm, F(0.0f));
                    F o(0.0f);
                    for(u32 c = 0; c < C; ++c) {
                        dir[c][r] = e2[c];
                        o = o + ((sums[r][c] * inv[r]) * e2[c]);
                    }
                    off[r] = o;
                    inv_norm[r] = inv_q;
                }
                // Each pixel's projection on its subset's axis, and the subsets' ranges.
                F lo[NS];
                F hi[NS];
                for(u32 r = 0; r < NS; ++r) {
                    lo[r] = F(f32_max);
                    hi[r] = F(f32_lowest);
                }
                for(u32 i = 0; i < 16; ++i) {
                    F pp(0.0f);
                    for(u32 c = 0; c < C; ++c) { pp = pp + (e.v[c][i] * pick(i, dir[c])); }
                    pp = pp - pick(i, off);
                    const BF in1 = to_bf(bit(one, i));
                    BF in0 = ~in1;
                    lo[1] = xsimd::select(in1 & (pp < lo[1]), pp, lo[1]);
                    hi[1] = xsimd::select(in1 & (pp > hi[1]), pp, hi[1]);
                    if constexpr(NS == 3) {
                        const BF in2 = to_bf(bit(two, i));
                        in0 = in0 & ~in2;
                        lo[2] = xsimd::select(in2 & (pp < lo[2]), pp, lo[2]);
                        hi[2] = xsimd::select(in2 & (pp > hi[2]), pp, hi[2]);
                    }
                    lo[0] = xsimd::select(in0 & (pp < lo[0]), pp, lo[0]);
                    hi[0] = xsimd::select(in0 & (pp > hi[0]), pp, hi[0]);
                }
                // The principal lines, in the block's values.
                for(u32 r = 0; r < NS; ++r) {
                    for(u32 c = 0; c < C; ++c) {
                        const f32 inv_root = p.root_w[c] > 0.0f ? 1.0f / p.root_w[c] : 0.0f;
                        const F mv = e.mean[c] + ((sums[r][c] * inv[r]) * F(inv_root));
                        const F u = (dir[c][r] * inv_norm[r]) * F(inv_root);
                        lines.l[r].a[c] = clamp_of(mv + (u * lo[r]), F(0.0f), F(255.0f));
                        lines.l[r].b[c] = clamp_of(mv + (u * hi[r]), F(0.0f), F(255.0f));
                    }
                }
            }

            // One partition's estimate (estimate_partitions), partition s in every lane. It runs on the partition's
            // pixel lists (partition_lists), not on per-pixel selects as estimate_lines does, with the same arithmetic
            // in the same order:
            //   - a subset's sums add its pixels' values in pixel order from +0, which is what the masked sums do (the
            //     masked-out terms are +0, and a sum from +0 is never -0, so they change nothing);
            //   - each subset's projections and range run over its own pixels in pixel order, the selects of the
            //     masked loop for that subset;
            //   - the snapping errors add in pixel order 0 .. 15, each pixel with its own subset's scale.
            template<u32 C, u32 NS>
            [[nodiscard]] auto estimate_uniform(const EstimateBase<C>& e, u32 s) const -> Estimate {
                constexpr u32 K = EstimateBase<C>::K;
                constexpr u32 first_list = NS == 2 ? 0u : 2u;
                const u8 (&sub_of)[16] = partition_lists.subset[NS - 2][s];
                F inv[NS];
                for(u32 r = 0; r < NS; ++r) { inv[r] = F(partition_table.inv[NS - 2][r][s]); }
                F sums[NS][K];
                for(u32 r = 1; r < NS; ++r) {
                    const u32 count = partition_lists.count[first_list + r][s];
                    const u8* pixel = partition_lists.pixel[first_list + r][s];
                    F a[K];
                    for(u32 k = 0; k < K; ++k) { a[k] = F(0.0f); }
                    for(u32 j = 0; j < count; ++j) {
                        const u32 i = pixel[j];
                        for(u32 k = 0; k < K; ++k) { a[k] = a[k] + e.v[k][i]; }
                    }
                    for(u32 k = 0; k < K; ++k) { sums[r][k] = a[k]; }
                }
                for(u32 k = 0; k < K; ++k) {
                    F rest = e.total[k] - sums[1][k];
                    if constexpr(NS == 3) { rest = rest - sums[2][k]; }
                    sums[0][k] = rest;
                }
                // subset_axis per subset (as estimate).
                F dir[C][NS];
                F off[NS];
                F inv_norm[NS];
                F off_axes(0.0f);
                for(u32 r = 0; r < NS; ++r) {
                    F mm[C][C];
                    u32 k = C;
                    for(u32 c = 0; c < C; ++c) {
                        for(u32 d = c; d < C; ++d) {
                            const F ee = sums[r][k++] - (sums[r][c] * (sums[r][d] * inv[r]));
                            mm[c][d] = ee;
                            mm[d][c] = ee;
                        }
                    }
                    F trace(0.0f);
                    for(u32 c = 0; c < C; ++c) { trace = trace + mm[c][c]; }
                    F e1[C];
                    for(u32 c = 0; c < C; ++c) {
                        e1[c] = F(0.0f);
                        for(u32 d = 0; d < C; ++d) { e1[c] = e1[c] + (mm[c][d] * e.start[d]); }
                    }
                    F e2[C];
                    for(u32 c = 0; c < C; ++c) {
                        e2[c] = F(0.0f);
                        for(u32 d = 0; d < C; ++d) { e2[c] = e2[c] + (mm[c][d] * e1[d]); }
                    }
                    const F inv_trace = xsimd::select(trace > F(0.0f), F(1.0f) / trace, F(0.0f));
                    F norm(0.0f);
                    for(u32 c = 0; c < C; ++c) {
                        e2[c] = e2[c] * inv_trace;
                        norm = norm + (e2[c] * e2[c]);
                    }
                    F quad(0.0f);
                    for(u32 c = 0; c < C; ++c) {
                        F me(0.0f);
                        for(u32 d = 0; d < C; ++d) { me = me + (mm[c][d] * e2[d]); }
                        quad = quad + (e2[c] * me);
                    }
                    const F inv_q = xsimd::select(norm > F(0.0f), F(1.0f) / norm, F(0.0f));
                    F o(0.0f);
                    for(u32 c = 0; c < C; ++c) {
                        dir[c][r] = e2[c];
                        o = o + ((sums[r][c] * inv[r]) * e2[c]);
                    }
                    off[r] = o;
                    inv_norm[r] = inv_q;
                    off_axes = off_axes + max_of(trace - (quad * inv_q), F(0.0f));
                }
                // Each pixel's projection on its subset's axis, and the subsets' ranges.
                F t[16];
                F scale[NS];
                F base[NS];
                F weight[NS];
                for(u32 r = 0; r < NS; ++r) {
                    const u32 count = partition_lists.count[first_list + r][s];
                    const u8* pixel = partition_lists.pixel[first_list + r][s];
                    F lo(f32_max);
                    F hi(f32_lowest);
                    for(u32 j = 0; j < count; ++j) {
                        const u32 i = pixel[j];
                        F pp(0.0f);
                        for(u32 c = 0; c < C; ++c) { pp = pp + (e.v[c][i] * dir[c][r]); }
                        pp = pp - off[r];
                        t[i] = pp;
                        lo = xsimd::select(pp < lo, pp, lo);
                        hi = xsimd::select(pp > hi, pp, hi);
                    }
                    // The snapping error's terms of the subset.
                    const F range = hi - lo;
                    const F sc = xsimd::select(range > F(0.0f), F(3.0f) / range, F(0.0f));
                    const F step = range * F(1.0f / 3.0f);
                    scale[r] = sc;
                    base[r] = lo * sc;
                    weight[r] = (step * step) * inv_norm[r];
                }
                F e4(0.0f);
                F e8(0.0f);
                for(u32 i = 0; i < 16; ++i) {
                    const u32 r = sub_of[i];
                    const F f4 = (t[i] * scale[r]) - base[r];
                    const F f8 = f4 * F(7.0f / 3.0f);
                    const F ww = weight[r];
                    const F r4 = f4 - xsimd::floor(f4 + F(0.5f));
                    const F r8 = f8 - xsimd::floor(f8 + F(0.5f));
                    e4 = e4 + ((r4 * r4) * ww);
                    e8 = e8 + ((r8 * r8) * ww);
                }
                return {off_axes + e4, off_axes + (e8 * F(9.0f / 49.0f))};
            }

            // lines_of: a partition's principal lines per lane (a constant alpha stays as it is).
            template<u32 C, u32 NS>
            [[nodiscard]] auto partition_lines(const I& part) const -> Lines {
                F axis_v[4];
                load_axis(axis_v);
                EstimateBase<C> base;
                estimate_base<C>(base, axis_v);
                Lines l = zero_lines();
                estimate_lines<C, NS>(base, part, l);
                for(u32 r = 0; r < NS; ++r) {
                    for(u32 c = C; c < 4; ++c) {
                        l.l[r].a[c] = x[c][0];
                        l.l[r].b[c] = x[c][0];
                    }
                }
                return l;
            }

            // A key into a block's lowest keys, kept in ascending order: each rank keeps the lower key and passes the
            // higher on (the keys differ; no_key passes through and changes nothing).
            static void insert(I (&key)[ranks], I k) {
                for(u32 j = 0; j < ranks; ++j) {
                    const I kj = key[j];
                    key[j] = xsimd::min(kj, k);
                    k = xsimd::max(kj, k);
                }
            }
            [[nodiscard]] static auto key_of(const F& score, u32 s) -> I {
                return (xsimd::bitwise_cast<i32>(max_of(score, F(0.0f))) & I(~63)) | I(static_cast<i32>(s));
            }
        };

        // ---- A chunk's blocks ------------------------------------------------------------------------------------
        template<class Arch>
        struct Encoder {
            using G = Group<Arch>;
            using F = typename G::F;
            using I = typename G::I;
            using BF = typename G::BF;
            using BI = typename G::BI;
            using Lines = typename G::Lines;
            static constexpr u32 W = G::W;

            // Blocks that take a step, each with an argument (a partition or a rotation) and a value (its estimate).
            struct List {
                u16 id[chunk];
                u8 arg[chunk];
                f32 val[chunk];
                u32 count = 0;
                void add(u32 b, u32 a = 0, f32 v = 0.0f) {
                    id[count] = static_cast<u16>(b);
                    arg[count] = static_cast<u8>(a);
                    val[count] = v;
                    ++count;
                }
            };

            const u32* pixels;  // the chunk's, 16 per block
            const KernelParams& p;
            BlockState* st;
            u32 n;
            f32 skip = 0.0f;  // the current stage's partition skip factor

            [[nodiscard]] auto allowed(u32 mode) const -> bool { return ((p.mask >> mode) & 1u) != 0; }
            // Modes 0-3 decode alpha as 255, so their error is at least that alpha error, which the scalar encoder
            // leaves at 0: the mode is useful while the error so far is above 0.
            [[nodiscard]] auto useful(u32 b, u32 mode) const -> bool { return allowed(mode) && (mode >= 4 || 0.0f < st[b].best.error); }

            template<class Fn>
            void each(const List& l, Fn&& fn) {
                for(u32 g = 0; g < l.count; g += W) {
                    G lanes{p, pixels, st, l.id + g, l.count - g < W ? l.count - g : W};
                    fn(lanes, l.arg + g);
                }
            }
            template<class Pred>
            [[nodiscard]] auto filter(const List& l, Pred&& pred) const -> List {
                List out;
                for(u32 k = 0; k < l.count; ++k) {
                    if(pred(l.id[k])) { out.add(l.id[k], l.arg[k], l.val[k]); }
                }
                return out;
            }
            // Runs fn.template operator()<M, X>() for a mode and mode 4's index selection known at run time.
            template<class Fn>
            static void dispatch(u32 mode, u32 isel, Fn&& fn) {
                switch(mode) {
                case 0: fn.template operator()<0, 0>(); break;
                case 1: fn.template operator()<1, 0>(); break;
                case 2: fn.template operator()<2, 0>(); break;
                case 3: fn.template operator()<3, 0>(); break;
                case 4:
                    if(isel != 0) {
                        fn.template operator()<4, 1>();
                    } else {
                        fn.template operator()<4, 0>();
                    }
                    break;
                case 5: fn.template operator()<5, 0>(); break;
                case 6: fn.template operator()<6, 0>(); break;
                default: fn.template operator()<7, 0>(); break;
                }
            }

            void setup() {
                for(u32 b = 0; b < n; ++b) {
                    BlockState& s = st[b];
                    const u32* px = pixels + (static_cast<std::size_t>(b) * 16);
                    bool opaque = true;
                    bool alpha_varies = false;
                    bool solid = true;
                    for(u32 i = 0; i < 16; ++i) {
                        opaque = opaque && px[i] >> 24 == 0xFFu;
                        alpha_varies = alpha_varies || (px[i] >> 24) != (px[0] >> 24);
                        solid = solid && px[i] == px[0];
                    }
                    s.channels = alpha_varies ? 4 : 3;
                    s.opaque = opaque;
                    s.solid = solid;
                    s.best = none1();
                    for(u32 m = 0; m < 8; ++m) {
                        s.mode_best[m] = none1();
                        s.tried[m] = 0;
                        s.tried_nearest[m] = 0;
                    }
                    for(u32 k = 0; k < 2; ++k) {
                        s.partial[k].estimated = 0;
                        for(u32 h = 0; h < 2; ++h) {
                            for(u32 r = 0; r < ranks; ++r) {
                                s.partial[k].key[h][r] = no_key;
                                s.partial[k].score[h][r] = 0.0f;
                            }
                        }
                    }
                    for(u32 k = 0; k < 4; ++k) { s.rank[k].size = 0; }
                    s.summit_count = 0;
                    s.stray = 0;
                    s.done = false;
                    s.refined_mode = 8;
                }
            }

            // ---- Steps ---------------------------------------------------------------------------------------

            // The block's principal axis and line, and its stray channel (block_axis, pure: taken for every block).
            void block_axes(const List& l) {
                const List l3 = filter(l, [&](u32 b) { return st[b].channels == 3; });
                const List l4 = filter(l, [&](u32 b) { return st[b].channels == 4; });
                each(l3, [&](G& g, const u8*) {
                    const I list[3] = {I(0), I(1), I(2)};
                    const auto ax = g.template principal_axis<3>(list);
                    g.store_axis(ax, g.line_of(ax), g.stray_channel(ax));
                });
                each(l4, [&](G& g, const u8*) {
                    const I list[4] = {I(0), I(1), I(2), I(3)};
                    const auto ax = g.template principal_axis<4>(list);
                    g.store_axis(ax, g.line_of(ax), g.stray_channel(ax));
                });
            }

            void consider_solid(const List& l) {
                each(l, [&](G& g, const u8*) {
                    g.begin(5);
                    static_cast<void>(g.template consider<5, 0>(g.solid_candidate(), g.live));
                    g.end();
                });
            }

            // Mode 6 on the block's principal line, then least squares; once per p-bit policy.
            void try_mode6(const List& l, bool search, u32 passes) {
                if(!allowed(6)) { return; }
                List t;
                for(u32 k = 0; k < l.count; ++k) {
                    BlockState& s = st[l.id[k]];
                    if((s.tried[6] & 1u) != 0 || (!search && (s.tried_nearest[6] & 1u) != 0)) { continue; }
                    if(search) { s.tried[6] |= 1u; }
                    s.tried_nearest[6] |= 1u;
                    t.add(l.id[k]);
                }
                each(t, [&](G& g, const u8*) {
                    g.begin(6);
                    const auto s = g.template fit<6, 0>(g.whole_lines(), I(0), I(0), search, g.live);
                    g.template refine<6, 0>(s, passes, search, g.live);
                    g.end();
                });
            }

            template<u32 M, u32 X, u32 C>
            void rotation_step(const List& l, u32 passes) {
                each(l, [&](G& g, const u8* args) {
                    g.begin(M);
                    const I rot = g.arg(args);
                    const auto s = g.template fit<M, X>(g.template rotation_lines<C>(rot), I(0), rot, false, g.live);
                    g.template refine<M, X>(s, passes, false, g.live);
                    g.end();
                });
            }

            // Mode 4 or 5 with a rotation (each list entry's argument) and index selection.
            template<u32 M>
            void try_rotation(const List& l, u32 isel, u32 passes) {
                if(!allowed(M)) { return; }
                List l2;
                List l3;
                for(u32 k = 0; k < l.count; ++k) {
                    BlockState& s = st[l.id[k]];
                    const u32 rot = l.arg[k];
                    const u64 bit = u64{1} << ((rot * 2) + isel);
                    if((s.tried[M] & bit) != 0) { continue; }
                    s.tried[M] |= bit;
                    s.tried_nearest[M] |= bit;
                    const u32 scalar = rot == 0 ? 3u : rot - 1;
                    const u32 mask = (s.channels == 4 ? 15u : 7u) & ~(1u << scalar);
                    const u32 count = (mask & 1u) + ((mask >> 1) & 1u) + ((mask >> 2) & 1u) + ((mask >> 3) & 1u);
                    (count == 2 ? l2 : l3).add(l.id[k], rot);
                }
                if(isel != 0) {
                    rotation_step<M, M == 4 ? 1u : 0u, 2>(l2, passes);
                    rotation_step<M, M == 4 ? 1u : 0u, 3>(l3, passes);
                } else {
                    rotation_step<M, 0, 2>(l2, passes);
                    rotation_step<M, 0, 3>(l3, passes);
                }
            }

            // Modes 4 and 5 on opaque blocks, as the bits of `set` say (see bc7.cpp).
            void try_rotations(const List& l, u32 set, u32 passes) {
                if(set == 0 || l.count == 0) { return; }
                List stray;
                List zero;
                for(u32 k = 0; k < l.count; ++k) {
                    stray.add(l.id[k], st[l.id[k]].stray + 1u);
                    zero.add(l.id[k], 0);
                }
                if((set & 1u) != 0) { try_rotation<5>(stray, 0, passes); }
                if((set & 2u) != 0) { try_rotation<4>(stray, 0, passes); }
                if((set & 4u) != 0) { try_rotation<4>(stray, 1, passes); }
                if((set & 8u) != 0) { try_rotation<5>(zero, 0, passes); }
                if((set & 16u) != 0) { try_rotation<4>(zero, 1, passes); }
            }

            // ranking(): each listed block's ranking of mode M ranked over at least its first `partitions`.
            template<u32 M>
            void ranking(const List& l, u32 partitions) {
                constexpr Mode m = modes[M];
                constexpr u32 NS = m.subsets;
                constexpr u32 kind = kind_of[M];
                constexpr u32 sub = m.index_bits == 3 ? 0u : 1u;
                const u32 rounded = (partitions + 15u) & ~15u;
                const u32 nn = rounded < (M == 0 ? 16u : 64u) ? rounded : (M == 0 ? 16u : 64u);
                List grow3;
                List grow4;
                for(u32 k = 0; k < l.count; ++k) {
                    BlockState& s = st[l.id[k]];
                    Ranked& rk = s.rank[kind];
                    if(rk.size >= nn) { continue; }
                    const Partial& pa = s.partial[NS - 2];
                    if(pa.estimated == nn) {
                        rk.size = nn;
                        for(u32 r = 0; r < ranks; ++r) {
                            rk.order[r] = static_cast<u8>(pa.key[sub][r] & 63);
                            rk.score[r] = pa.score[sub][r];
                        }
                        continue;
                    }
                    (s.channels == 4 ? grow4 : grow3).add(l.id[k]);
                }
                estimate_step<3, NS, kind, sub>(grow3, nn);
                estimate_step<4, NS, kind, sub>(grow4, nn);
            }

            // The partitions [estimated, nn) estimated into each lane's lowest keys, then its ranking taken from them; a
            // lane already past nn (its other ranking asked for more) ranks [0, nn) apart.
            template<u32 C, u32 NS, u32 kind, u32 sub>
            void estimate_step(const List& l, u32 nn) {
                each(l, [&](G& g, const u8*) {
                    SLOP_PROFILE(stage_in_estimate);
                    F axis_v[4];
                    g.load_axis(axis_v);
                    typename G::template EstimateBase<C> base;
                    g.template estimate_base<C>(base, axis_v);
                    alignas(64) i32 t[W];
                    u32 first = nn;
                    for(u32 k = 0; k < W; ++k) {
                        const Partial& pa = st[g.id[k]].partial[NS - 2];
                        const bool fresh = pa.estimated > nn;
                        t[k] = fresh ? -1 : static_cast<i32>(pa.estimated);
                        const u32 from = fresh ? 0u : pa.estimated;
                        first = from < first ? from : first;
                    }
                    const I from = I::load_aligned(t);
                    const BI fresh = from < I(0);
                    const bool any_fresh = xsimd::any(fresh);
                    I key[2][ranks];
                    for(u32 h = 0; h < 2; ++h) {
                        for(u32 r = 0; r < ranks; ++r) {
                            for(u32 k = 0; k < W; ++k) { t[k] = st[g.id[k]].partial[NS - 2].key[h][r]; }
                            key[h][r] = I::load_aligned(t);
                        }
                    }
                    I tkey[ranks];
                    for(u32 r = 0; r < ranks; ++r) { tkey[r] = I(no_key); }
                    // Each estimate is kept by partition; the keys go through the sorted lowest keys by min and max (the
                    // keys differ, so that is the insertion merge() does), and the scores are read back by partition.
                    alignas(64) f32 scores[2][64][W];
                    for(u32 s = first; s < nn; ++s) {
                        const auto est = g.template estimate_uniform<C, NS>(base, s);
                        est.bits3.store_aligned(scores[0][s]);
                        est.bits2.store_aligned(scores[1][s]);
                        const I k3 = G::key_of(est.bits3, s);
                        const I k2 = G::key_of(est.bits2, s);
                        const BI merge = ~fresh & (I(static_cast<i32>(s)) >= from);
                        G::insert(key[0], xsimd::select(merge, k3, I(no_key)));
                        G::insert(key[1], xsimd::select(merge, k2, I(no_key)));
                        if(any_fresh) { G::insert(tkey, xsimd::select(fresh, sub == 0 ? k3 : k2, I(no_key))); }
                    }
                    alignas(64) i32 kt[2][ranks][W];
                    alignas(64) i32 tk[ranks][W];
                    for(u32 r = 0; r < ranks; ++r) {
                        for(u32 h = 0; h < 2; ++h) { key[h][r].store_aligned(kt[h][r]); }
                        tkey[r].store_aligned(tk[r]);
                    }
                    xsimd::select(fresh, I(1), I(0)).store_aligned(t);
                    for(u32 k = 0; k < g.n; ++k) {
                        BlockState& s = st[g.id[k]];
                        Ranked& rk = s.rank[kind];
                        rk.size = nn;
                        if(t[k] != 0) {
                            for(u32 r = 0; r < ranks; ++r) {
                                const i32 kk = tk[r][k];
                                rk.order[r] = static_cast<u8>(kk & 63);
                                rk.score[r] = kk == no_key ? 0.0f : scores[sub][kk & 63][k];
                            }
                            continue;
                        }
                        Partial& pa = s.partial[NS - 2];
                        const u32 was = pa.estimated;
                        f32 score[2][ranks];
                        for(u32 h = 0; h < 2; ++h) {
                            for(u32 r = 0; r < ranks; ++r) {
                                const i32 kk = kt[h][r][k];
                                const u32 part = static_cast<u32>(kk & 63);
                                f32 v = 0.0f;
                                if(kk != no_key) {
                                    if(part >= was) {
                                        v = scores[h][part][k];
                                    } else {
                                        for(u32 q = 0; q < ranks; ++q) {
                                            if(pa.key[h][q] == kk) { v = pa.score[h][q]; }
                                        }
                                    }
                                }
                                score[h][r] = v;
                            }
                        }
                        pa.estimated = nn;
                        for(u32 h = 0; h < 2; ++h) {
                            for(u32 r = 0; r < ranks; ++r) {
                                pa.key[h][r] = kt[h][r][k];
                                pa.score[h][r] = score[h][r];
                            }
                        }
                        for(u32 r = 0; r < ranks; ++r) {
                            rk.order[r] = static_cast<u8>(pa.key[sub][r] & 63);
                            rk.score[r] = pa.score[sub][r];
                        }
                    }
                });
            }

            template<u32 M, u32 C>
            void partition_step(const List& l, bool search, u32 passes) {
                constexpr u32 NS = modes[M].subsets;
                each(l, [&](G& g, const u8* args) {
                    g.begin(M);
                    const I part = g.arg(args);
                    Lines lines;
                    {
                        SLOP_PROFILE(stage_in_lines);
                        lines = g.template partition_lines<C, NS>(part);
                    }
                    const auto s = g.template fit<M, 0>(lines, part, I(0), search, g.live);
                    g.template refine<M, 0>(s, passes, search, g.live);
                    g.end();
                });
            }

            // A partitioned mode on a partition's principal lines (each entry's argument, with its estimate as its
            // value), then least squares; each (mode, partition) once per p-bit policy.
            template<u32 M>
            void try_partition(const List& l, bool search, u32 passes) {
                constexpr bool exhaustive_mode = modes[M].pbits == PBits::None;
                const bool exhaustive = search || exhaustive_mode;
                List t3;
                List t4;
                for(u32 k = 0; k < l.count; ++k) {
                    BlockState& s = st[l.id[k]];
                    const u64 bit = u64{1} << l.arg[k];
                    if((s.tried[M] & bit) != 0 || (!exhaustive && (s.tried_nearest[M] & bit) != 0)) { continue; }
                    // The estimate leaves out the endpoints' precision, so it is seldom above the error of the fit.
                    if(skip != 0.0f && !(l.val[k] < s.best.error * skip)) { continue; }
                    if(exhaustive) { s.tried[M] |= bit; }
                    s.tried_nearest[M] |= bit;
                    (s.channels == 4 ? t4 : t3).add(l.id[k], l.arg[k]);
                }
                partition_step<M, 3>(t3, search, passes);
                partition_step<M, 4>(t4, search, passes);
            }

            // The ranking of rank r of each listed block (all have their ranking of mode M).
            template<u32 M>
            [[nodiscard]] auto at_rank(const List& l, u32 r) const -> List {
                List out;
                for(u32 k = 0; k < l.count; ++k) {
                    const Ranked& rk = st[l.id[k]].rank[kind_of[M]];
                    if(r < rk.size) { out.add(l.id[k], rk.order[r], rk.score[r]); }
                }
                return out;
            }

            // The best `count` partitions of a mode in ranking order.
            template<u32 M>
            void try_partitions(const List& l, u32 count, bool search, u32 passes) {
                if(!allowed(M)) { return; }
                const List u = filter(l, [&](u32 b) { return useful(b, M); });
                if(u.count == 0 || count == 0) { return; }
                ranking<M>(u, 64);
                for(u32 r = 0; r < count && r < ranks; ++r) { try_partition<M>(at_rank<M>(u, r), search, passes); }
            }

            // refine from each listed block's best candidate (from_best) or from its best of the entry's mode (arg).
            void refine_list(const List& l, bool from_best, u32 passes, bool search) {
                if(passes == 0 || l.count == 0) { return; }
                List buckets[9];
                for(u32 k = 0; k < l.count; ++k) {
                    const BlockState& s = st[l.id[k]];
                    const Scored1& start = from_best ? s.best : s.mode_best[l.arg[k]];
                    const u32 mode = mode_of(start.meta);
                    const u32 bucket = mode == 4 ? (isel_of(start.meta) != 0 ? 8u : 4u) : mode;
                    buckets[bucket].add(l.id[k], l.arg[k]);
                }
                for(u32 bucket = 0; bucket < 9; ++bucket) {
                    if(buckets[bucket].count == 0) { continue; }
                    dispatch(bucket == 8 ? 4u : bucket, bucket == 8 ? 1u : 0u, [&]<u32 M, u32 X>() {
                        each(buckets[bucket], [&](G& g, const u8*) {
                            g.begin(M);
                            const auto s = from_best ? g.best : g.mb;
                            g.template refine<M, X>(s, passes, search, g.live);
                            g.end();
                        });
                    });
                }
            }

            static void modes_by_error(const BlockState& s, u8 (&list)[8]) {
                for(u32 i = 0; i < 8; ++i) { list[i] = static_cast<u8>(i); }
                for(u32 i = 1; i < 8; ++i) {
                    const u8 mode = list[i];
                    const f32 error = s.mode_best[mode].error;
                    u32 j = i;
                    while(j > 0 && s.mode_best[list[j - 1]].error > error) {
                        list[j] = list[j - 1];
                        --j;
                    }
                    list[j] = mode;
                }
            }

            // The best `count` modes so far refined (refine_best).
            void refine_best(const List& l, u32 count, u32 passes, bool search) {
                u8 lists[chunk][8];
                bool stopped[chunk] = {};
                for(u32 k = 0; k < l.count; ++k) { modes_by_error(st[l.id[k]], lists[k]); }
                for(u32 r = 0; r < count && r < 8; ++r) {
                    List R;
                    for(u32 k = 0; k < l.count; ++k) {
                        if(stopped[k]) { continue; }
                        const u32 mode = lists[k][r];
                        if(!(st[l.id[k]].mode_best[mode].error < no_error)) {
                            stopped[k] = true;
                            continue;
                        }
                        R.add(l.id[k], mode);
                    }
                    refine_list(R, false, passes, search);
                }
            }

            // When the mask leaves out every mode Realtime tries: the first allowed of 6, 5, 1, 3, 4, 7, 0, 2.
            void fallback(const List& l) {
                if(l.count == 0) { return; }
                for(const u32 mode : fallback_order) {
                    if(!allowed(mode)) { continue; }
                    List zero;
                    for(u32 k = 0; k < l.count; ++k) { zero.add(l.id[k], 0); }
                    switch(mode) {
                    case 6: try_mode6(l, false, realtime_passes); break;
                    case 5: try_rotation<5>(zero, 0, realtime_passes); break;
                    case 4: try_rotation<4>(zero, 0, realtime_passes); break;
                    case 0: fallback_partition<0>(l); break;
                    case 1: fallback_partition<1>(l); break;
                    case 2: fallback_partition<2>(l); break;
                    case 3: fallback_partition<3>(l); break;
                    default: fallback_partition<7>(l); break;
                    }
                    return;
                }
            }
            template<u32 M>
            void fallback_partition(const List& l) {
                ranking<M>(l, 64);
                try_partition<M>(at_rank<M>(l, 0), false, realtime_passes);
            }

            void mark_done(const List& l) {
                for(u32 k = 0; k < l.count; ++k) {
                    BlockState& s = st[l.id[k]];
                    s.done = s.best.error == 0.0f;
                }
            }

            // ---- Stages (bc7.cpp's Encoder::stage_*) ---------------------------------------------------------

            void stage_realtime(const List& all) {
                SLOP_PROFILE(stage_realtime);
                skip = fast_skip;
                List live = all;
                if(allowed(5)) {
                    consider_solid(filter(all, [&](u32 b) { return st[b].solid; }));
                    live = filter(all, [&](u32 b) { return !(st[b].solid && st[b].best.error == 0.0f); });
                }
                block_axes(live);
                // Each mode fitted once, least squares on the better.
                try_mode6(live, false, 0);
                const List opaque = filter(live, [&](u32 b) { return st[b].opaque; });
                const List alpha = filter(live, [&](u32 b) { return !st[b].opaque; });
                const auto above = [&](f32 gate) { return [this, gate](u32 b) { return st[b].best.error > gate * 16.0f; }; };
                if(realtime_order != 0) { try_rotations(filter(opaque, above(realtime_gate45)), realtime_45, 0); }
                {
                    const List l1 = filter(opaque, [&](u32 b) { return useful(b, 1) && st[b].best.error > realtime_gate1 * 16.0f; });
                    if(l1.count != 0) {
                        ranking<1>(l1, realtime_rank);
                        try_partition<1>(at_rank<1>(l1, 0), false, 0);
                    }
                }
                if(realtime_order == 0) { try_rotations(filter(opaque, above(realtime_gate45)), realtime_45, 0); }
                {
                    List zero;
                    for(u32 k = 0; k < alpha.count; ++k) { zero.add(alpha.id[k], 0); }
                    try_rotation<5>(zero, 0, 0);
                }
                if(realtime_alpha7 != 0 && allowed(7)) {
                    const List l7 = filter(alpha, above(realtime_gate7));
                    if(l7.count != 0) {
                        ranking<7>(l7, realtime_rank);
                        try_partition<7>(at_rank<7>(l7, 0), false, 0);
                    }
                }
                fallback(filter(live, [&](u32 b) { return st[b].best.error == no_error; }));
                List refine_o;
                List refine_a;
                for(u32 k = 0; k < live.count; ++k) {
                    BlockState& s = st[live.id[k]];
                    const u32 passes = s.opaque ? realtime_passes : realtime_alpha_passes;
                    if(passes == 0) { continue; }
                    s.refined_mode = static_cast<u8>(mode_of(s.best.meta));
                    (s.opaque || realtime_passes == realtime_alpha_passes ? refine_o : refine_a).add(live.id[k]);
                }
                refine_list(refine_o, true, realtime_passes, false);
                refine_list(refine_a, true, realtime_alpha_passes, false);
                mark_done(all);
            }

            void stage_fast(const List& in) {
                SLOP_PROFILE(stage_fast);
                const List l = filter(in, [&](u32 b) { return !(st[b].best.error <= fast_gate * 16.0f); });
                if(l.count == 0) { return; }
                const bool search = fast_search != 0;
                const u32 passes = fast_refine == 0 ? fast_passes : 0u;
                if(fast_refine == 0) {
                    // The candidates Realtime fitted but did not refine.
                    constexpr u32 unrefined[3] = {6, 1, 5};
                    for(const u32 mode : unrefined) {
                        List r;
                        for(u32 k = 0; k < l.count; ++k) {
                            const BlockState& s = st[l.id[k]];
                            if(mode != s.refined_mode && s.mode_best[mode].error < no_error) { r.add(l.id[k], mode); }
                        }
                        refine_list(r, false, fast_passes, false);
                    }
                }
                const List opaque = filter(l, [&](u32 b) { return st[b].opaque; });
                const List alpha = filter(l, [&](u32 b) { return !st[b].opaque; });
                if(((fast_modes >> 6) & 1u) != 0) { try_mode6(opaque, search, passes); }
                for(u32 r = 0; r < fast_parts2; ++r) {
                    if(((fast_modes >> 1) & 1u) != 0) {
                        const List u = filter(opaque, [&](u32 b) { return useful(b, 1); });
                        if(u.count != 0) {
                            ranking<1>(u, fast_rank2_parts);
                            try_partition<1>(at_rank<1>(u, r), search, passes);
                        }
                    }
                    if(((fast_modes >> 3) & 1u) != 0) {
                        const List u = filter(opaque, [&](u32 b) { return useful(b, 3); });
                        if(u.count != 0) {
                            ranking<3>(u, fast_rank2_parts);
                            try_partition<3>(at_rank<3>(u, r), search, passes);
                        }
                    }
                }
                if((fast_modes & 1u) != 0) { try_partitions<0>(filter(opaque, [&](u32 b) { return st[b].best.error > fast_gate0 * 16.0f; }), fast_parts3, search, passes); }
                try_rotations(opaque, fast_45, passes);
                try_mode6(alpha, search, passes);
                if(allowed(7) && alpha.count != 0) {
                    for(u32 r = 0; r < fast_parts2; ++r) {
                        ranking<7>(alpha, fast_rank2_parts);
                        try_partition<7>(at_rank<7>(alpha, r), search, passes);
                    }
                }
                {
                    List zero;
                    for(u32 k = 0; k < alpha.count; ++k) { zero.add(alpha.id[k], 0); }
                    try_rotation<4>(zero, 0, passes);
                    try_rotation<4>(zero, 1, passes);
                }
                if(fast_refine != 0) {
                    u8 lists[chunk][8];
                    bool stopped[chunk] = {};
                    for(u32 k = 0; k < l.count; ++k) { modes_by_error(st[l.id[k]], lists[k]); }
                    for(u32 r = 0; r < fast_refine && r < 8; ++r) {
                        List R;
                        for(u32 k = 0; k < l.count; ++k) {
                            if(stopped[k]) { continue; }
                            const BlockState& s = st[l.id[k]];
                            const u32 mode = lists[k][r];
                            if(!(s.mode_best[mode].error < no_error)) {
                                stopped[k] = true;
                                continue;
                            }
                            if(mode != s.refined_mode || r > 0 || fast_refine_search != 0) { R.add(l.id[k], mode); }
                        }
                        refine_list(R, false, fast_passes, fast_refine_search != 0);
                    }
                }
                mark_done(l);
            }

            void stage_balanced(const List& in) {
                SLOP_PROFILE(stage_balanced);
                skip = balanced_skip;
                const List l = filter(in, [&](u32 b) { return !(st[b].best.error <= balanced_gate * 16.0f); });
                if(l.count == 0) { return; }
                const bool search = balanced_search != 0;
                const u32 passes = balanced_refine == 0 ? balanced_passes : 0u;
                const List opaque = filter(l, [&](u32 b) { return st[b].opaque; });
                const List alpha = filter(l, [&](u32 b) { return !st[b].opaque; });
                for(u32 r = 0; r < balanced_parts2; ++r) {
                    const List u1 = filter(opaque, [&](u32 b) { return useful(b, 1); });
                    if(u1.count != 0) {
                        ranking<1>(u1, balanced_rank_parts);
                        try_partition<1>(at_rank<1>(u1, r), search, passes);
                    }
                    const List u3 = filter(opaque, [&](u32 b) { return useful(b, 3); });
                    if(u3.count != 0) {
                        ranking<3>(u3, balanced_rank_parts);
                        try_partition<3>(at_rank<3>(u3, r), search, passes);
                    }
                }
                if(balanced_parts0 != 0) { try_partitions<0>(opaque, balanced_parts0, search, passes); }
                if(balanced_parts_m2 != 0) { try_partitions<2>(opaque, balanced_parts_m2, search, passes); }
                try_rotations(opaque, balanced_45, passes);
                try_partitions<7>(alpha, balanced_parts2, search, passes);
                for(u32 rotation = 0; rotation < 4; ++rotation) {
                    List rot;
                    for(u32 k = 0; k < alpha.count; ++k) { rot.add(alpha.id[k], rotation); }
                    try_rotation<5>(rot, 0, passes);
                    try_rotation<4>(rot, 0, passes);
                }
                // Nearly opaque blocks can still do well in the opaque modes.
                try_partitions<1>(alpha, balanced_parts2, search, passes);
                try_partitions<3>(alpha, balanced_parts2, search, passes);
                try_mode6(l, balanced_search6 != 0, passes);
                if(balanced_refine != 0) { refine_best(l, balanced_refine, balanced_passes, balanced_refine_search != 0); }
                climb_best(l, balanced_climbs, balanced_pairs != 0);
                mark_done(l);
            }

            void stage_high(const List& l) {
                SLOP_PROFILE(stage_high);
                skip = high_skip;
                if(l.count == 0) { return; }
                const bool search = high_search != 0;
                const u32 passes = high_refine == 0 ? high_passes : 0u;
                const List opaque = filter(l, [&](u32 b) { return st[b].opaque; });
                const List alpha = filter(l, [&](u32 b) { return !st[b].opaque; });
                try_partitions<1>(opaque, high_parts2, search, passes);
                try_partitions<3>(opaque, high_parts2, search, passes);
                if(high_parts0 != 0) { try_partitions<0>(opaque, high_parts0, search, passes); }
                if(high_parts_m2 != 0) { try_partitions<2>(opaque, high_parts_m2, search, passes); }
                try_partitions<7>(alpha, high_parts2, search, passes);
                try_partitions<1>(alpha, balanced_parts2, search, passes);
                try_partitions<3>(alpha, balanced_parts2, search, passes);
                for(u32 rotation = 0; rotation < 4; ++rotation) {
                    List rot;
                    for(u32 k = 0; k < l.count; ++k) { rot.add(l.id[k], rotation); }
                    try_rotation<5>(rot, 0, passes);
                    try_rotation<4>(rot, 0, passes);
                    try_rotation<4>(rot, 1, passes);
                }
                if(high_refine != 0) { refine_best(l, high_refine, high_passes, true); }
                climb_best(l, high_climbs, false);
                mark_done(l);
            }

            void stage_production(const List& l) {
                SLOP_PROFILE(stage_production);
                skip = production_skip;
                if(l.count == 0) { return; }
                const bool search = production_search != 0;
                const u32 passes = production_refine == 0 ? production_passes : 0u;
                try_partitions<1>(l, production_parts2, search, passes);
                try_partitions<3>(l, production_parts2, search, passes);
                try_partitions<7>(l, production_parts2, search, passes);
                try_partitions<0>(l, production_parts0, search, passes);
                try_partitions<2>(l, production_parts_m2, search, passes);
                if(production_refine != 0) { refine_best(l, production_refine, production_passes, true); }
                climb_best(l, production_climbs, production_pairs != 0);
            }

            // Whether a climb from s would start at a summit of an earlier climb (with pairs, one that moved pairs).
            [[nodiscard]] static auto at_summit(const BlockState& b, const Scored1& s, bool pairs) -> bool {
                for(u32 k = 0; k < b.summit_count; ++k) {
                    const Summit& c = b.summits[k];
                    bool same = c.meta == s.meta && (c.pairs || !pairs);
                    for(u32 e = 0; e < 6; ++e) { same = same && c.q[e] == s.q[e]; }
                    if(same) { return true; }
                }
                return false;
            }

            // The hill climbs from the best `count` modes so far (climb_best), rank by rank: a rank's climbs run
            // per mode (and index selection, and for modes 6 and 7 whether the alpha field moves).
            void climb_best(const List& l, u32 count, bool pairs) {
                SLOP_PROFILE(stage_climb);
                if(l.count == 0) { return; }
                u8 lists[chunk][8];
                bool stopped[chunk] = {};
                for(u32 k = 0; k < l.count; ++k) { modes_by_error(st[l.id[k]], lists[k]); }
                for(u32 r = 0; r < count && r < 8; ++r) {
                    List buckets[11];  // modes 0-7, mode 4 with isel 1, modes 6 and 7 on blocks with alpha
                    for(u32 k = 0; k < l.count; ++k) {
                        if(stopped[k]) { continue; }
                        const BlockState& s = st[l.id[k]];
                        const u32 mode = lists[k][r];
                        const Scored1& start = s.mode_best[mode];
                        if(start.error == no_error) {
                            stopped[k] = true;
                            continue;
                        }
                        if(!(start.error > 0.0f) || at_summit(s, start, pairs)) { continue; }
                        u32 bucket = mode;
                        if(mode == 4 && isel_of(start.meta) != 0) { bucket = 8; }
                        if((mode == 6 || mode == 7) && !s.opaque) { bucket = mode + 3; }
                        buckets[bucket].add(l.id[k], mode);
                    }
                    for(u32 bucket = 0; bucket < 11; ++bucket) {
                        if(buckets[bucket].count == 0) { continue; }
                        const u32 mode = bucket == 8 ? 4u : (bucket > 8 ? bucket - 3 : bucket);
                        const bool alpha_field = bucket > 8;
                        const List& q = buckets[bucket];
                        dispatch(mode, bucket == 8 ? 1u : 0u, [&]<u32 M, u32 X>() {
                            // One group for the bucket: a lane whose climb ends takes the bucket's next block.
                            G g{p, pixels, st, q.id, q.count < W ? q.count : W};
                            if constexpr(M == 4 || M == 5) {
                                g.template climbs_split<M, X>(q.id, q.count, pairs);
                            } else {
                                g.template climbs_joint<M, X>(q.id, q.count, pairs, alpha_field);
                            }
                        });
                    }
                }
            }

            [[nodiscard]] auto not_done(const List& l) const -> List {
                return filter(l, [&](u32 b) { return !st[b].done; });
            }

            void run() {
                setup();
                List all;
                for(u32 b = 0; b < n; ++b) { all.add(b); }
                stage_realtime(all);
                if(p.tier < Tier::Fast) { return; }
                List l = not_done(all);
                stage_fast(l);
                if(p.tier < Tier::Balanced) { return; }
                l = not_done(l);
                stage_balanced(l);
                if(p.tier < Tier::High) { return; }
                l = not_done(l);
                stage_high(l);
                if(p.tier < Tier::Production) { return; }
                l = not_done(l);
                stage_production(l);
            }

            void store(u8* out) const {
                SLOP_PROFILE(stage_store);
                for(u32 b = 0; b < n; ++b) {
                    const Scored1& s = st[b].best;
                    u8* o = out + (static_cast<std::size_t>(b) * 16);
                    switch(mode_of(s.meta)) {
                    case 0: write_block<0>(s, o); break;
                    case 1: write_block<1>(s, o); break;
                    case 2: write_block<2>(s, o); break;
                    case 3: write_block<3>(s, o); break;
                    case 4: write_block<4>(s, o); break;
                    case 5: write_block<5>(s, o); break;
                    case 6: write_block<6>(s, o); break;
                    default: write_block<7>(s, o); break;
                    }
                }
            }
        };

        template<class Arch>
        void encode_blocks_on(const u32* pixels, u32 count, const KernelParams& params, u8* out) {
            BlockState state[chunk];
            for(u32 base = 0; base < count; base += chunk) {
                const u32 n = count - base < chunk ? count - base : chunk;
                Encoder<Arch> e{pixels + (static_cast<std::size_t>(base) * 16), params, state, n};
                e.run();
                e.store(out + (static_cast<std::size_t>(base) * 16));
            }
        }
    }
}

#undef SLOP_PROFILE
