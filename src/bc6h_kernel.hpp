#pragma once

// The BC6H encoder on SIMD vectors (the tiers are in bc6h.hpp). It gives the bytes of the scalar encoder (src/bc6h.cpp),
// which it mirrors stage by stage.
//
// This header is compiled once per instruction set (src/bc6h_kernel_<isa>.cpp, each with its own compiler flags), and
// src/bc6h.cpp runs the widest kernel the CPU supports; src/kernel_prelude.hpp has the rules that make that safe (the
// same bytes everywhere, no shared code compiled for the wrong CPU).
//
// Every function of the scalar encoder that the kernel runs has a twin here with the same arithmetic: the same
// expressions in the same order (f32, no fused multiply-add, IEEE division and square root), std::min / std::max as
// the selects they are (min_of / max_of: the same operand on ties, so the same sign of zero), the same pairwise order
// in the sums of 16 values, the same ties to the lower index, and candidates judged in the same order (a candidate
// replaces the best only when its error is strictly lower). So every lane gives its block the scalar encoder's bytes.
//
// The work comes in passes over chunks of up to 256 blocks (encode_chunk), one block per vector lane (Group):
//   - Realtime, for every block.
//   - Fast (at that tier), or every stage from Fast on, for the blocks whose error is not 0 yet, packed into the lanes.
// A lane runs a stage only when its block does: the stages' gates, the tried modes and the ladders of modes that reach
// a line's ends are per-lane masks, and a step runs when some lane needs it. The shapes are tried in the order of their
// ranks only, so a block's state per shape lives in rank slots (12 at most, Production's count). The hill climbs of
// High and Production run one block at a time (Climber) with its 16 pixels in the lanes: their moves are many small
// steps, each judged before the next, and differ from block to block. A block's bytes depend neither on the vector
// width nor on the other blocks.

#include "kernel_prelude.hpp"

#include "bc6h.hpp"
#include "bc6h_tables.hpp"
#include "bc6h_tuning.hpp"

namespace slop::detail::bc6h {
    namespace {
        // SLOP_PROFILE(stage): adds the cycles to the end of the enclosing scope to profile_cycles[stage] (bc6h.hpp).
#define SLOP_PROFILE(stage) SLOP_KERNEL_PROFILE_SCOPE(profile_cycles[stage])

        using namespace tuning;

        constexpr f32 no_error = std::numeric_limits<f32>::infinity();
        constexpr f32 max_half = 31743.0f;  // 0x7BFF, the largest finite half, as bits (and as a magnitude)

        // The rank slots: a block's state per shape, for the shapes of ranks 0 .. slots - 1, the only ones it tries.
        constexpr u32 slots = 12;
#if defined(SLOP_BC6H_TUNING_IS_CONSTANT)
        static_assert(fast_shapes <= slots && balanced_shapes <= slots && production_shapes <= slots);
        static_assert(balanced_tweak_shapes <= balanced_shapes && production_tweak_shapes <= production_shapes);
#endif

        // ---- Tables (plain arrays: the kernels call no std::array function at run time) ------------------------

        // Per mode (index into bc6h::modes), for each signedness: the field precision as the decoder's unquantize
        // sees it, and the deltas. A field q in [1, top - 1] unquantizes to q * P + H: ((q << 16) + 0x8000) >> bits
        // (UF16) or ((q << 15) + 0x4000) >> (bits - 1) (SF16) exactly, as no mode has 13 to 15 bits; raw 16-bit fields
        // (mode 14) are P = 1, H = 0, top unquantizing to itself.
        // The per-lane lookups (Group::mode_data) read 16 entries; the last two are unused.
        constexpr u32 mode_pad = 16;
        struct ModeTable {
            i32 regions[mode_pad] = {};
            i32 bits[mode_pad] = {};
            i32 P[mode_pad] = {};
            i32 H[mode_pad] = {};
            i32 top[mode_pad] = {};   // the largest field magnitude
            i32 high[mode_pad] = {};  // what it unquantizes to
            f32 step[mode_pad] = {};  // the decoded step of one field: 2^(16 - bits) * 31/64 (UF16) or 31/32 (SF16)
            i32 scale[mode_pad] = {};  // the bits of 31 / step, a power of two: 2^(bits - 10) (UF16) or 2^(bits - 11) (SF16)
            i32 transformed[mode_pad] = {};      // 0 or -1
            i32 limit[3][mode_pad] = {};         // the deltas' reach: 1 << (delta bits - 1), per channel
            f32 reach[3][mode_pad] = {};         // Quantizer::may_fit's bound: step * (limit + 2)
        };

        constexpr auto make_mode_table(bool is_signed) -> ModeTable {
            ModeTable t;
            for(u32 m = 0; m < mode_count; ++m) {
                const Mode& mode = modes[m];
                const i32 bits = mode.base_bits;
                const bool raw = is_signed ? bits >= 16 : bits >= 15;
                t.regions[m] = mode.regions;
                t.bits[m] = bits;
                t.top[m] = is_signed ? (1 << (bits - 1)) - 1 : (1 << bits) - 1;
                t.P[m] = raw ? 1 : 1 << (16 - bits);
                t.H[m] = raw ? 0 : 1 << (15 - bits);
                t.high[m] = raw ? t.top[m] : (is_signed ? 0x7FFF : 0xFFFF);
                t.step[m] = static_cast<f32>(1 << (16 - bits)) * (is_signed ? 31.0f / 32.0f : 31.0f / 64.0f);
                t.scale[m] = std::bit_cast<i32>(static_cast<f32>(1 << bits) / (is_signed ? 2048.0f : 1024.0f));
                t.transformed[m] = mode.transformed ? -1 : 0;
                for(u32 c = 0; c < 3; ++c) {
                    t.limit[c][m] = 1 << (mode.delta_bits[c] - 1);
                    t.reach[c][m] = t.step[m] * (static_cast<f32>(t.limit[c][m]) + 2.0f);
                }
            }
            return t;
        }
        alignas(64) constexpr ModeTable mode_tables[2] = {make_mode_table(false), make_mode_table(true)};
        // nearest_field's m / step as (m / 31) * scale: step is 31 times a power of two, so the scale is exact.
        static_assert([] {
            for(const ModeTable& t : mode_tables) {
                for(u32 m = 0; m < mode_count; ++m) {
                    const f32 scale = std::bit_cast<f32>(t.scale[m]);
                    if(t.step[m] * scale != 31.0f || 31.0f / t.step[m] != scale) { return false; }
                }
            }
            return true;
        }());

        // The scalar encoder's unquantize (bc6h.cpp), for the checks below and the hill climbs.
        [[nodiscard]] constexpr auto unquantize(i32 q, i32 bits, bool is_signed) -> i32 {
            if(!is_signed) {
                if(bits >= 15) { return q; }
                if(q == 0) { return 0; }
                if(q == (1 << bits) - 1) { return 0xFFFF; }
                return ((q << 16) + 0x8000) >> bits;
            }
            if(bits >= 16) { return q; }
            const i32 m = q < 0 ? -q : q;
            i32 u = 0;
            if(m == 0) {
                u = 0;
            } else if(m >= (1 << (bits - 1)) - 1) {
                u = 0x7FFF;
            } else {
                u = ((m << 15) + 0x4000) >> (bits - 1);
            }
            return q < 0 ? -u : u;
        }

        [[nodiscard]] constexpr auto finish(i32 v, bool is_signed) -> i32 {
            if(!is_signed) { return (v * 31) >> 6; }
            return v < 0 ? -(((-v) * 31) >> 5) : (v * 31) >> 5;
        }

        [[nodiscard]] constexpr auto interpolate(i32 a, i32 b, i32 weight) -> i32 { return (a * (64 - weight) + b * weight + 32) >> 6; }

        // (The identity is exact algebra for any field; checked at both ends of every range.)
        static_assert([] {
            for(u32 s = 0; s < 2; ++s) {
                const ModeTable& t = mode_tables[s];
                for(u32 m = 0; m < mode_count; ++m) {
                    for(i32 j = 0; j < 256; ++j) {
                        const i32 field = j < 128 ? j : t.top[m] - (j - 128);
                        if(field < 0 || field > t.top[m]) { continue; }
                        for(u32 negate = 0; negate < (s == 1 ? 2u : 1u); ++negate) {
                            const i32 q = negate != 0 ? -field : field;
                            const i32 mag = q < 0 ? -q : q;
                            const i32 u = mag == 0 ? 0 : (mag >= t.top[m] ? t.high[m] : mag * t.P[m] + t.H[m]);
                            if((q < 0 ? -u : u) != unquantize(q, t.bits[m], s == 1)) { return false; }
                        }
                    }
                }
            }
            return true;
        }());

        // The shapes: region 1's pixels (bit i: pixel i), region 1's anchor, and for the ranking the pixels of region 1
        // in order and each region's 1 / pixel count.
        struct ShapeTable {
            i32 mask[shape_count] = {};
            i32 anchor[shape_count] = {};
            i32 nibbles1[2][shape_count] = {};  // per index word (pixels 8 j ..): 7 in the nibbles of region 1's pixels
            u8 pixel[shape_count][16] = {};
            u32 count[shape_count] = {};
            f32 inv_n[2][shape_count] = {};
        };
        constexpr ShapeTable shape_table = [] {
            ShapeTable t;
            for(u32 s = 0; s < shape_count; ++s) {
                t.mask[s] = shapes[s];
                t.anchor[s] = anchor2[s];
                u32 n1 = 0;
                for(u32 i = 0; i < 16; ++i) {
                    if(((shapes[s] >> i) & 1u) != 0) {
                        t.pixel[s][n1++] = static_cast<u8>(i);
                        t.nibbles1[i >> 3][s] |= 7 << (4 * (i & 7u));
                    }
                }
                t.count[s] = n1;
                t.inv_n[1][s] = 1.0f / static_cast<f32>(n1);
                t.inv_n[0][s] = 1.0f / static_cast<f32>(16 - n1);
            }
            return t;
        }();

        // The shapes in the lexicographic order of their region-1 pixel lists, with the length of the prefix each shares
        // with the one before: rank_shapes sums along the lists as a walk over their prefix tree, each shared prefix once.
        struct ShapeWalk {
            u8 shape[shape_count] = {};
            u8 shared[shape_count] = {};
            u32 adds = 0;
            u32 longest = 0;  // the most pixels in a list
        };
        constexpr ShapeWalk shape_walk = [] {
            ShapeWalk w;
            const auto less = [](u32 a, u32 b) {
                const u32 n = std::min(shape_table.count[a], shape_table.count[b]);
                for(u32 j = 0; j < n; ++j) {
                    if(shape_table.pixel[a][j] != shape_table.pixel[b][j]) { return shape_table.pixel[a][j] < shape_table.pixel[b][j]; }
                }
                return shape_table.count[a] < shape_table.count[b];
            };
            for(u32 s = 0; s < shape_count; ++s) { w.shape[s] = static_cast<u8>(s); }
            for(u32 i = 1; i < shape_count; ++i) {
                for(u32 j = i; j > 0 && less(w.shape[j], w.shape[j - 1]); --j) { std::swap(w.shape[j], w.shape[j - 1]); }
            }
            for(u32 t = 0; t < shape_count; ++t) {
                const u32 s = w.shape[t];
                u32 n = 0;
                if(t > 0) {
                    const u32 before = w.shape[t - 1];
                    while(n < shape_table.count[s] && n < shape_table.count[before] && shape_table.pixel[s][n] == shape_table.pixel[before][n]) { ++n; }
                }
                w.shared[t] = static_cast<u8>(n);
                w.adds += shape_table.count[s] - n;
                w.longest = std::max(w.longest, shape_table.count[s]);
            }
            return w;
        }();
        static_assert(shape_walk.adds == 158 && shape_walk.longest == 13);

        // Modes from the most precise down: one region (modes 14, 13, 12, 11), and two regions in groups of equal base
        // precision (modes 3-5, 1, 6, 7-9, 2, 10).
        constexpr u32 ladder1[4] = {13, 12, 11, 10};
        constexpr u32 ladder2[10] = {2, 3, 4, 0, 5, 6, 7, 8, 1, 9};
        constexpr i32 group2[10] = {0, 0, 0, 1, 2, 3, 3, 3, 4, 5};

        // The interpolation weights of the indices, by a multiply and a shift (no table): 4-bit and 3-bit indices.
        [[nodiscard]] constexpr auto weight4(i32 k) -> i32 { return ((64 * k + 7) * 4370) >> 16; }
        [[nodiscard]] constexpr auto weight3(i32 k) -> i32 { return ((64 * k + 3) * 9363) >> 16; }
        static_assert([] {
            for(i32 k = 0; k < 16; ++k) {
                if(weight4(k) != weights4[static_cast<u32>(k)]) { return false; }
            }
            for(i32 k = 0; k < 8; ++k) {
                if(weight3(k) != weights3[static_cast<u32>(k)]) { return false; }
            }
            return true;
        }());

        // Per palette entry k (in vector lanes): its weight, one region (weights4) or two (weights3 twice); whether it
        // is region 1's; and the bit of pixel k.
        alignas(64) constexpr i32 entry_weight[2][16] = {{0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64}, {0, 9, 18, 27, 37, 46, 55, 64, 0, 9, 18, 27, 37, 46, 55, 64}};
        alignas(64) constexpr i32 entry_upper[16] = {0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1};
        alignas(64) constexpr i32 pixel_bit[16] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
        static_assert([] {
            for(u32 k = 0; k < 16; ++k) {
                if(entry_weight[0][k] != weights4[k] || entry_weight[1][k] != weights3[k & 7u]) { return false; }
            }
            return true;
        }());

        // ---- One block, plain values (the hill climbs, the store) -------------------------------------------------

        struct Cand1 {
            i32 mode = 0;
            i32 shape = 0;
            i32 q[4][3] = {};
        };

        struct Scored1 {
            Cand1 c;
            f32 error = no_error;
            u8 index[16] = {};
        };

        [[nodiscard]] constexpr auto same_fields(const Cand1& a, const Cand1& b) -> bool {
            for(u32 e = 0; e < 4; ++e) {
                for(u32 ch = 0; ch < 3; ++ch) {
                    if(a.q[e][ch] != b.q[e][ch]) { return false; }
                }
            }
            return true;
        }

        // Where a block's earlier climbs ended (local optima of their moves), so a later stage does not climb them again.
        struct Summits {
            Cand1 c[4];
            bool pairs[4] = {};
            u32 count = 0;
        };

        // ---- Vector helpers --------------------------------------------------------------------------------------
        template<class Arch>
        struct Simd {
            using F = xsimd::batch<f32, Arch>;
            using I = xsimd::batch<i32, Arch>;
            using M = xsimd::batch_bool<f32, Arch>;
            using MI = xsimd::batch_bool<i32, Arch>;
            static constexpr u32 W = static_cast<u32>(F::size);
            static_assert(W == I::size && W <= 16 && 16 % W == 0);

            [[nodiscard]] static auto to_mi(const M& m) -> MI { return xsimd::batch_bool_cast<i32>(m); }
            [[nodiscard]] static auto to_m(const MI& m) -> M { return xsimd::batch_bool_cast<f32>(m); }
            [[nodiscard]] static auto to_f(const I& v) -> F { return xsimd::batch_cast<f32>(v); }
            [[nodiscard]] static auto to_i(const F& v) -> I { return xsimd::batch_cast<i32>(v); }  // truncates
            // std::min and std::max: (b < a) ? b : a and (a < b) ? b : a, never minps / maxps.
            [[nodiscard]] static auto min_of(const F& a, const F& b) -> F { return xsimd::select(b < a, b, a); }
            [[nodiscard]] static auto max_of(const F& a, const F& b) -> F { return xsimd::select(a < b, b, a); }
            // clamp_to (common.hpp): v < lo ? lo : (v > hi ? hi : v).
            [[nodiscard]] static auto clamp_of(const F& v, const F& lo, const F& hi) -> F { return xsimd::select(v < lo, lo, xsimd::select(v > hi, hi, v)); }
            [[nodiscard]] static auto bit(const I& v, u32 i) -> MI { return (v & I(static_cast<i32>(1u << i))) != I(0); }

            // ---- Integer instructions xsimd does not wrap (as in bc1_kernel.hpp) ----------------------------------
            using U = xsimd::batch<u32, Arch>;
            static constexpr bool madd512 = std::is_base_of_v<xsimd::avx512bw, Arch>;
            static constexpr bool madd256 = std::is_base_of_v<xsimd::avx2, Arch>;
            static constexpr bool madd128 = std::is_base_of_v<xsimd::sse4_1, Arch>;  // and pminud
            static constexpr bool vnni512 = std::is_base_of_v<xsimd::avx512vnni<xsimd::avx512bw>, Arch>;
            static constexpr bool vnni256 = std::is_base_of_v<xsimd::avxvnni, Arch>;  // AVX-VNNI (VEX), on AVX2
            static constexpr bool vnni = vnni512 || vnni256;                         // madd16_add is one vpdpwssd
#if defined(__aarch64__) || defined(_M_ARM64)
            static constexpr bool neon64 = std::is_base_of_v<xsimd::neon64, Arch>;
#else
            static constexpr bool neon64 = false;
#endif
            // The exact integer error (uniform weights) takes pmaddwd (three instructions on NEON) and an unsigned
            // minimum.
            static constexpr bool has_madd = madd512 || madd256 || madd128 || neon64;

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
#if defined(__aarch64__) || defined(_M_ARM64)
                    if constexpr(neon64) {
                        const int16x8_t a16 = vreinterpretq_s16_s32(a);
                        const int16x8_t b16 = vreinterpretq_s16_s32(b);
                        return I(vpaddq_s32(vmull_s16(vget_low_s16(a16), vget_low_s16(b16)), vmull_high_s16(a16, b16)));
                    }
#endif
                    return ((a << 16) >> 16) * ((b << 16) >> 16) + (a >> 16) * (b >> 16);
                }
            }
            // acc + madd16(a, b), wrapping: one vpdpwssd with AVX-512 VNNI or AVX-VNNI.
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
            // table[idx] per lane for a table of 16 entries (idx in [0, 16)): permutes in place of a gather.
            [[nodiscard]] static auto lookup16(const i32 (&table)[16], const I& idx) -> I {
                if constexpr(madd512) {
#if XSIMD_WITH_AVX512BW
                    return I(_mm512_permutexvar_epi32(idx, _mm512_loadu_si512(table)));
#endif
                } else if constexpr(madd256) {
#if XSIMD_WITH_AVX2
                    const __m256i lo = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(table)), idx);
                    const __m256i hi = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(table + 8)), idx);
                    const __m256 upper = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));  // bit 3 to the sign
                    return I(_mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(lo), _mm256_castsi256_ps(hi), upper)));
#endif
                } else {
                    return I::gather(table, idx);
                }
            }
            // The same for 32 entries (idx in [0, 32)).
            [[nodiscard]] static auto lookup32(const i32 (&table)[32], const I& idx) -> I {
                if constexpr(madd512) {
#if XSIMD_WITH_AVX512BW
                    return I(_mm512_permutex2var_epi32(_mm512_loadu_si512(table), idx, _mm512_loadu_si512(table + 16)));
#endif
                } else if constexpr(madd256) {
#if XSIMD_WITH_AVX2
                    __m256 part[4];
                    for(u32 k = 0; k < 4; ++k) { part[k] = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(table + (8 * k))), idx)); }
                    const __m256 bit3 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
                    const __m256 bit4 = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 27));
                    const __m256 lo = _mm256_blendv_ps(part[0], part[1], bit3);
                    const __m256 hi = _mm256_blendv_ps(part[2], part[3], bit3);
                    return I(_mm256_castps_si256(_mm256_blendv_ps(lo, hi, bit4)));
#endif
                } else {
                    return I::gather(table, idx);
                }
            }

            // The 16-bit halves subtracted separately, wrapping.
            [[nodiscard]] static auto sub16(const I& a, const I& b) -> I { return xsimd::bitwise_cast<i32>(xsimd::bitwise_cast<i16>(a) - xsimd::bitwise_cast<i16>(b)); }
            // The 16-bit halves (lo, hi) of 16 * lo and 16 * hi, each kept modulo 2^16.
            [[nodiscard]] static auto pack16(const I& lo, const I& hi) -> I { return ((lo << 4) & I(0xFFFF)) | (hi << 20); }
            // 2^e for 0 <= e <= 30, from the exponent bits of a float (no variable shifts: SSE4.2 has none).
            [[nodiscard]] static auto pow2(const I& e) -> I { return to_i(xsimd::bitwise_cast<f32>((e + I(127)) << 23)); }

            // W consecutive u16 at p, zero-extended to the lanes (vpmovzxwd).
            [[nodiscard]] static auto load_u16(const u16* p) -> I {
                if constexpr(madd512) {
#if XSIMD_WITH_AVX512BW
                    return I(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))));
#endif
                } else if constexpr(madd256) {
#if XSIMD_WITH_AVX2
                    return I(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
#endif
                } else if constexpr(madd128) {
#if XSIMD_WITH_SSE4_1
                    return I(_mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
#endif
                } else {
#if defined(__aarch64__) || defined(_M_ARM64)
                    if constexpr(neon64) { return I(vreinterpretq_s32_u32(vmovl_u16(vld1_u16(p)))); }
#endif
                    alignas(64) i32 t[W];
                    for(u32 l = 0; l < W; ++l) { t[l] = static_cast<i32>(p[l]); }
                    return I::load_aligned(t);
                }
            }

            // The 48 values of the blocks at ids (one per lane) as the encoder's integers (the bits for UF16, the
            // sign-magnitude value as a signed integer for SF16): value p (pixel p / 3, channel p % 3) of every lane in
            // v[p]. A block's 48 halves are contiguous: a W x W transpose per W of them.
            static void load_blocks(const u16* halves, const u32 (&ids)[W], bool is_signed, I (&v)[48]) {
                for(u32 t = 0; t < 48 / W; ++t) {
                    I rows[W];
                    for(u32 l = 0; l < W; ++l) { rows[l] = load_u16(halves + (static_cast<std::size_t>(ids[l]) * 48) + (t * W)); }
                    xsimd::transpose(rows, rows + W);
                    for(u32 k = 0; k < W; ++k) {
                        // SF16: sign-magnitude, h = 0x8000 + m is -m = 0x8000 - h.
                        v[(t * W) + k] = is_signed ? xsimd::select(rows[k] < I(0x8000), rows[k], I(0x8000) - rows[k]) : rows[k];
                    }
                }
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

        // ---- One block at a time, its 16 pixels in the lanes: the hill climbs ------------------------------------
        template<class Arch>
        struct Climber : Simd<Arch> {
            using S = Simd<Arch>;
            using typename S::F;
            using typename S::I;
            using typename S::M;
            using typename S::MI;
            using S::W;
            static constexpr u32 N = 16 / W;  // vectors per 16 values (pixels or palette entries)
            using typename S::U;
            struct Px {
                F v[N];
            };
            struct PxI {
                I v[N];
            };

            const KernelParams& p;
            const ModeTable& table;
            Px x[3];
            Scored1& best1;
            Scored1& best2;
            i32& best2_slot;
            Summits& summits;
            // For the exact screens (uniform weights, see Screen): the pixels' values, and per screen channel ch each
            // pixel's (16 x[ch + 1], 16 x[ch + 2]) and (16 x[ch], 0) as 16-bit halves (modulo 2^16).
            bool exact = false;
            i32 xv[3][16] = {};
            PxI pair16[3];
            PxI one16[3];
            i32 region_lo[2][3] = {};  // each region's least and greatest value per channel, for the climb's shape
            i32 region_hi[2][3] = {};

            Climber(const KernelParams& params, const f32 (&values)[3][16], Scored1& b1, Scored1& b2, i32& b2_slot, Summits& s)
                : p(params), table(mode_tables[params.is_signed ? 1 : 0]), best1(b1), best2(b2), best2_slot(b2_slot), summits(s) {
                for(u32 c = 0; c < 3; ++c) {
                    for(u32 j = 0; j < N; ++j) { x[c].v[j] = F::load_unaligned(values[c] + (j * W)); }
                }
                if constexpr(S::has_madd) {
                    exact = !p.weighted;
                    if(exact) {
                        for(u32 c = 0; c < 3; ++c) {
                            for(u32 i = 0; i < 16; ++i) { xv[c][i] = static_cast<i32>(values[c][i]); }
                        }
                        for(u32 ch = 0; ch < 3; ++ch) {
                            for(u32 j = 0; j < N; ++j) {
                                pair16[ch].v[j] = S::pack16(S::to_i(x[(ch + 1) % 3].v[j]), S::to_i(x[(ch + 2) % 3].v[j]));
                                one16[ch].v[j] = S::pack16(S::to_i(x[ch].v[j]), I(0));
                            }
                        }
                    }
                }
            }

            static constexpr bool zmm = std::is_base_of_v<xsimd::avx512f, Arch>;
            static constexpr bool ymm = std::is_base_of_v<xsimd::avx, Arch>;
            static constexpr bool xmm = std::is_base_of_v<xsimd::sse2, Arch>;

            // The scalar encoder's sum16 of 16 values, N vectors of them: a[i] = x[i] + x[i + 8], h[i] = a[i] + a[i + 4],
            // then (h0 + h2) + (h1 + h3).
            [[nodiscard]] static auto sum16(const F (&v)[N]) -> f32 {
#if XSIMD_WITH_SSE2
                if constexpr(xmm) {
                    __m128 h;
                    if constexpr(N == 1) {
#if XSIMD_WITH_AVX512F
                        const __m512 x = v[0];
                        const __m256 a = _mm256_add_ps(_mm512_castps512_ps256(x), _mm512_extractf32x8_ps(x, 1));
                        h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
#endif
                    } else if constexpr(N == 2) {
#if XSIMD_WITH_AVX
                        const __m256 a = v[0] + v[1];
                        h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
#endif
                    } else {
                        h = (v[0] + v[2]) + (v[1] + v[3]);
                    }
                    const __m128 pair = _mm_add_ps(h, _mm_movehl_ps(h, h));                // h0 + h2, h1 + h3
                    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));    // (h0 + h2) + (h1 + h3)
                }
#endif
                alignas(64) f32 t[16];
                for(u32 j = 0; j < N; ++j) { v[j].store_aligned(t + (j * W)); }
                f32 a[8];
                for(u32 i = 0; i < 8; ++i) { a[i] = t[i] + t[i + 8]; }
                const f32 h0 = a[0] + a[4];
                const f32 h1 = a[1] + a[5];
                const f32 h2 = a[2] + a[6];
                const f32 h3 = a[3] + a[7];
                return (h0 + h2) + (h1 + h3);
            }

            [[nodiscard]] static auto members_of(u32 bits, u32 j) -> MI { return (I(static_cast<i32>(bits)) & I::load_aligned(pixel_bit + (j * W))) != I(0); }

            [[nodiscard]] auto finish_of(const I& v) const -> I {
                if(p.is_signed) {
                    const I mag = (xsimd::abs(v) * I(31)) >> 5;
                    return xsimd::select(v < I(0), -mag, mag);
                }
                return (v * I(31)) >> 6;
            }

            // finish(interpolate(a, b, weights[k])) for the 16 entries k, into entry[]; with `upper`, a1 / b1 for k >= 8.
            void entries(const i32* weights, bool upper, i32 a0, i32 b0, i32 a1, i32 b1, f32* entry) const {
                for(u32 j = 0; j < N; ++j) {
                    const I w = I::load_aligned(weights + (j * W));
                    I a{a0};
                    I b{b0};
                    if(upper) {
                        const MI second = I::load_aligned(entry_upper + (j * W)) != I(0);
                        a = xsimd::select(second, I(a1), a);
                        b = xsimd::select(second, I(b1), b);
                    }
                    S::to_f(finish_of((a * (I(64) - w) + b * w + I(32)) >> 6)).store_unaligned(entry + (j * W));
                }
            }

            // The decoded palettes of a candidate per channel: one region's entry k at k; two regions, region r's at 8r + k.
            void palettes(const Cand1& c, f32 (&pal)[3][16]) const {
                const bool two = table.regions[c.mode] == 2;
                const i32 bits = table.bits[c.mode];
                for(u32 ch = 0; ch < 3; ++ch) {
                    const i32 a0 = unquantize(c.q[0][ch], bits, p.is_signed);
                    const i32 b0 = unquantize(c.q[1][ch], bits, p.is_signed);
                    const i32 a1 = two ? unquantize(c.q[2][ch], bits, p.is_signed) : a0;
                    const i32 b1 = two ? unquantize(c.q[3][ch], bits, p.is_signed) : b0;
                    entries(entry_weight[two ? 1 : 0], two, a0, b0, a1, b1, pal[ch]);
                }
            }

            [[nodiscard]] auto fits(const Cand1& c) const -> bool {
                if(table.transformed[c.mode] == 0) { return true; }
                const u32 ends = 2u * static_cast<u32>(table.regions[c.mode]);
                for(u32 e = 1; e < ends; ++e) {
                    for(u32 ch = 0; ch < 3; ++ch) {
                        const i32 limit = table.limit[ch][c.mode];
                        const i32 d = c.q[e][ch] - c.q[0][ch];
                        if(d < -limit || d >= limit) { return false; }
                    }
                }
                return true;
            }

            // fits(c) for a candidate one move (in channel ch) from a candidate that fits: only ch's deltas changed.
            [[nodiscard]] auto fits_channel(const Cand1& c, u32 ch) const -> bool {
                if(table.transformed[c.mode] == 0) { return true; }
                const u32 ends = 2u * static_cast<u32>(table.regions[c.mode]);
                const i32 limit = table.limit[ch][c.mode];
                for(u32 e = 1; e < ends; ++e) {
                    const i32 d = c.q[e][ch] - c.q[0][ch];
                    if(d < -limit || d >= limit) { return false; }
                }
                return true;
            }

            // The judge (bc6h.cpp's evaluate): each pixel's nearest entry, the error, the anchors fixed.
            template<bool two, bool weighted>
            [[nodiscard]] auto evaluate_as(const Cand1& c) const -> Scored1 {
                constexpr u32 count = two ? 8 : 16;
                alignas(64) f32 pal[3][16];
                palettes(c, pal);
                const u32 mask = two ? static_cast<u32>(shape_table.mask[c.shape]) : 0u;
                const F w0{p.w[0]};
                const F w1{p.w[1]};
                const F w2{p.w[2]};
                F best[N];
                alignas(64) i32 at[16];
                for(u32 j = 0; j < N; ++j) {
                    const M in1 = S::to_m(members_of(mask, j));
                    F lowest{no_error};
                    F index{0.0f};
                    for(u32 k = 0; k < count; ++k) {
                        F pr{pal[0][k]};
                        F pg{pal[1][k]};
                        F pb{pal[2][k]};
                        if constexpr(two) {
                            pr = xsimd::select(in1, F(pal[0][8 + k]), pr);
                            pg = xsimd::select(in1, F(pal[1][8 + k]), pg);
                            pb = xsimd::select(in1, F(pal[2][8 + k]), pb);
                        }
                        const F dr = pr - x[0].v[j];
                        const F dg = pg - x[1].v[j];
                        const F db = pb - x[2].v[j];
                        F e;
                        if constexpr(weighted) {
                            e = (w0 * (dr * dr)) + (w1 * (dg * dg)) + (w2 * (db * db));
                        } else {
                            e = (dr * dr) + (dg * dg) + (db * db);
                        }
                        const M less = e < lowest;
                        lowest = xsimd::select(less, e, lowest);
                        index = xsimd::select(less, F(static_cast<f32>(k)), index);
                    }
                    best[j] = lowest;
                    S::to_i(index).store_aligned(at + (j * W));
                }
                Scored1 s{.c = c};
                s.error = sum16(best);
                const i32 top = two ? 7 : 15;
                const bool swap0 = at[0] > top / 2;
                const bool swap1 = two && at[shape_table.anchor[c.shape]] > top / 2;
                for(u32 i = 0; i < 16; ++i) {
                    const bool flip = ((mask >> i) & 1u) != 0 ? swap1 : swap0;
                    s.index[i] = static_cast<u8>(flip ? top - at[i] : at[i]);
                }
                for(u32 ch = 0; ch < 3; ++ch) {
                    if(swap0) {
                        const i32 t = s.c.q[0][ch];
                        s.c.q[0][ch] = s.c.q[1][ch];
                        s.c.q[1][ch] = t;
                    }
                    if(swap1) {
                        const i32 t = s.c.q[2][ch];
                        s.c.q[2][ch] = s.c.q[3][ch];
                        s.c.q[3][ch] = t;
                    }
                }
                if(swap0 && table.transformed[c.mode] != 0 && !fits(s.c)) { s.error = no_error; }
                return s;
            }

            [[nodiscard]] auto evaluate(const Cand1& c) const -> Scored1 {
                const bool two = table.regions[c.mode] == 2;
                if(p.weighted) { return two ? evaluate_as<true, true>(c) : evaluate_as<false, true>(c); }
                return two ? evaluate_as<true, false>(c) : evaluate_as<false, false>(c);
            }

            // The quick test of moves of one region's two fields in one channel (bc6h.cpp's ChannelScreen).
            //
            // With uniform weights it is exact in integers while the region's entries are within 2047 of its pixels in
            // each channel: then a pixel's distance to an entry is an integer below 2^24, which bc6h.cpp's f32 sums
            // give exactly. other_i holds 256 times the distances in the other two channels (one madd16 of the 16-bit
            // halves (16 d1, 16 d2)) and a move adds 256 d^2 (one more); the sum is below 2^32, as unsigned. The
            // entries of the fields one move or none from the current ones are made once (aim): a move then starts
            // its screen at once.
            struct Screen {
                Px other[16];     // [entry]: each pixel's weighted squared distance to the entry in the other two channels
                PxI other_i[16];  // 256 times that (exact; `other` is then filled only when first needed)
                alignas(64) i32 e16[9][16];  // the entries (16 e, 0) of fields (qa + da, qb + db), at 3 (da + 1) + db + 1
                bool near[9] = {};           // whether those are within 2047 of the region's pixels in the channel
                M member[N];
                MI member_i[N];
                bool any[N] = {};  // whether some pixel of the vector is in the region
                u32 channel = 0;
                u32 region = 0;
                bool two = false;
                bool exact = false;
                bool floats = false;  // whether `other` is filled
            };

            void build(Screen& sc, const Cand1& c, u32 region, u32 ch) const {
                sc.two = table.regions[c.mode] == 2;
                sc.channel = ch;
                sc.region = region;
                const u32 mask = sc.two ? static_cast<u32>(shape_table.mask[c.shape]) : 0u;
                const u32 members = region == 0 ? (~mask & 0xFFFFu) : mask;
                for(u32 j = 0; j < N; ++j) {
                    sc.member_i[j] = members_of(members, j);
                    sc.member[j] = S::to_m(sc.member_i[j]);
                    sc.any[j] = ((members >> (j * W)) & ((1u << W) - 1u)) != 0;
                }
                const u32 c1 = (ch + 1) % 3;
                const u32 c2 = (ch + 2) % 3;
                const u32 count = sc.two ? 8u : 16u;
                // The region's entries in the other two channels.
                const i32 bits = table.bits[c.mode];
                alignas(64) i32 e1[16];
                alignas(64) i32 e2[16];
                const i32* weights = entry_weight[sc.two ? 1 : 0];
                entries_i(weights, unq(c.q[2 * region][c1], bits), unq(c.q[(2 * region) + 1][c1], bits), e1);
                entries_i(weights, unq(c.q[2 * region][c2], bits), unq(c.q[(2 * region) + 1][c2], bits), e2);
                sc.exact = exact && within_2047(e1[0], e1[count - 1], region, c1) && within_2047(e2[0], e2[count - 1], region, c2);
                if(sc.exact) {
                    alignas(64) i32 e12[16];
                    for(u32 j = 0; j < N; ++j) { S::pack16(I::load_aligned(e1 + (j * W)), I::load_aligned(e2 + (j * W))).store_aligned(e12 + (j * W)); }
                    for(u32 k = 0; k < count; ++k) {
                        const I e{e12[k]};
                        for(u32 j = 0; j < N; ++j) {
                            const I d = S::sub16(e, pair16[ch].v[j]);
                            sc.other_i[k].v[j] = S::madd16(d, d);
                        }
                    }
                    sc.floats = false;
                    aim(sc, c.q[2 * region][ch], c.q[(2 * region) + 1][ch], bits);
                    return;
                }
                alignas(64) f32 p1[16];
                alignas(64) f32 p2[16];
                for(u32 j = 0; j < N; ++j) {
                    S::to_f(I::load_aligned(e1 + (j * W))).store_aligned(p1 + (j * W));
                    S::to_f(I::load_aligned(e2 + (j * W))).store_aligned(p2 + (j * W));
                }
                if(p.weighted) {
                    build_as<true>(sc, p1, p2, c1, c2);
                } else {
                    build_as<false>(sc, p1, p2, c1, c2);
                }
                sc.floats = true;
            }

            // The entries of the fields qa + da, qb + db (da, db in -1 .. 1) of an exact screen, made ready: entry k is
            // finish((ua (64 - w) + 32 + ub w) >> 6), the two products made once per field.
            void aim(Screen& sc, i32 qa, i32 qb, i32 bits) const {
                const i32* weights = entry_weight[sc.two ? 1 : 0];
                i32 ua[3];
                i32 ub[3];
                i32 fa[3];
                i32 fb[3];
                for(u32 d = 0; d < 3; ++d) {
                    ua[d] = unq(qa + static_cast<i32>(d) - 1, bits);
                    ub[d] = unq(qb + static_cast<i32>(d) - 1, bits);
                    fa[d] = finish(ua[d], p.is_signed);
                    fb[d] = finish(ub[d], p.is_signed);
                }
                for(u32 j = 0; j < N; ++j) {
                    const I w = I::load_aligned(weights + (j * W));
                    I pa[3];
                    I pb[3];
                    for(u32 d = 0; d < 3; ++d) {
                        pa[d] = I(ua[d]) * (I(64) - w) + I(32);
                        pb[d] = I(ub[d]) * w;
                    }
                    for(u32 a = 0; a < 3; ++a) {
                        for(u32 b = 0; b < 3; ++b) { S::pack16(finish_of((pa[a] + pb[b]) >> 6), I(0)).store_aligned(sc.e16[(3 * a) + b] + (j * W)); }
                    }
                }
                // The entries lie between entry 0 and entry count - 1: finish(ua) and finish(ub).
                for(u32 a = 0; a < 3; ++a) {
                    for(u32 b = 0; b < 3; ++b) { sc.near[(3 * a) + b] = within_2047(fa[a], fb[b], sc.region, sc.channel); }
                }
            }

            template<bool weighted>
            void build_as(Screen& sc, const f32 (&p1)[16], const f32 (&p2)[16], u32 c1, u32 c2) const {
                const F w1{p.w[c1]};
                const F w2{p.w[c2]};
                for(u32 k = 0; k < (sc.two ? 8u : 16u); ++k) {
                    for(u32 j = 0; j < N; ++j) {
                        const F d1 = F(p1[k]) - x[c1].v[j];
                        const F d2 = F(p2[k]) - x[c2].v[j];
                        if constexpr(weighted) {
                            sc.other[k].v[j] = (w1 * (d1 * d1)) + (w2 * (d2 * d2));
                        } else {
                            sc.other[k].v[j] = (d1 * d1) + (d2 * d2);  // the weights are 1
                        }
                    }
                }
            }

            [[nodiscard]] auto unq(i32 q, i32 bits) const -> i32 { return unquantize(q, bits, p.is_signed); }

            // The 16 entries of one region's fields a, b (unquantized) as integers.
            void entries_i(const i32* weights, i32 a, i32 b, i32* entry) const {
                for(u32 j = 0; j < N; ++j) {
                    const I w = I::load_aligned(weights + (j * W));
                    finish_of((I(a) * (I(64) - w) + I(b) * w + I(32)) >> 6).store_aligned(entry + (j * W));
                }
            }

            // Whether entries between e0 and e1 are within 2047 of each of a region's pixels in channel c.
            [[nodiscard]] auto within_2047(i32 e0, i32 e1, u32 region, u32 c) const -> bool {
                const i32 lo = e0 < e1 ? e0 : e1;
                const i32 hi = e0 < e1 ? e1 : e0;
                return hi - region_lo[region][c] <= 2047 && region_hi[region][c] - lo <= 2047;
            }

            // The region's error with the screen channel's entries `entry`. Each pixel's lowest error is the minimum of
            // its entries' errors, taken here as a tree of minps: the errors are never NaN (finite weights, see
            // encode_blocks_with), so it is the scalar chain's minimum but perhaps for the sign of a zero, and only
            // comparisons see the result.
            template<u32 count, bool weighted>
            [[nodiscard]] auto screen_error(const Screen& sc, const f32 (&entry)[16]) const -> f32 {
                static_assert(count % 4 == 0);
                const F wc{p.w[sc.channel]};
                const Px& xc = x[sc.channel];
                F best[N];
                for(u32 j = 0; j < N; ++j) {
                    if(N > 1 && !sc.any[j]) {
                        best[j] = F(0.0f);
                        continue;
                    }
                    F lowest[4];
                    for(u32 k = 0; k < count; ++k) {
                        const F d = F(entry[k]) - xc.v[j];
                        F e;
                        if constexpr(weighted) {
                            e = sc.other[k].v[j] + (wc * (d * d));
                        } else {
                            e = sc.other[k].v[j] + (d * d);
                        }
                        lowest[k % 4] = k < 4 ? e : xsimd::min(lowest[k % 4], e);
                    }
                    const F m = xsimd::min(xsimd::min(lowest[0], lowest[1]), xsimd::min(lowest[2], lowest[3]));
                    best[j] = xsimd::select(sc.member[j], m, F(0.0f));
                }
                return sum16(best);
            }

            // Likewise in integers (exact screens): each pixel's least of 256 times its distances (unsigned), / 256. When
            // the region's total is at most 2^24, every partial sum of the f32 sum16 is exact: the total is the result.
            template<u32 count>
            [[nodiscard]] auto screen_error_exact(const Screen& sc, const i32 (&e16)[16]) const -> f32 {
                const PxI& xc = one16[sc.channel];
                I b[N];
                I total{0};
                for(u32 j = 0; j < N; ++j) {
                    if(N > 1 && !sc.any[j]) {
                        b[j] = I(0);
                        continue;
                    }
                    U lowest[4];
                    for(u32 k = 0; k < count; ++k) {
                        const I d = S::sub16(I(e16[k]), xc.v[j]);
                        const U e = xsimd::bitwise_cast<u32>(S::madd16_add(sc.other_i[k].v[j], d, d));
                        lowest[k % 4] = k < 4 ? e : xsimd::min(lowest[k % 4], e);
                    }
                    const U m = xsimd::min(xsimd::min(lowest[0], lowest[1]), xsimd::min(lowest[2], lowest[3]));
                    b[j] = xsimd::select(sc.member_i[j], xsimd::bitwise_cast<i32>(m >> 8), I(0));
                    total = total + b[j];
                }
                const i32 sum = xsimd::reduce_add(total);
                if(sum <= (1 << 24)) { return static_cast<f32>(sum); }
                F best[N];
                for(u32 j = 0; j < N; ++j) { best[j] = S::to_f(b[j]); }
                return sum16(best);
            }

            // The screen error of fields qa = qa0 + da, qb = qb0 + db (at = 3 (da + 1) + db + 1) of mode `mode`.
            [[nodiscard]] auto screen_error(Screen& sc, i32 qa, i32 qb, i32 mode, u32 at) const -> f32 {
                if(sc.exact) {
                    if(sc.near[at]) { return sc.two ? screen_error_exact<8>(sc, sc.e16[at]) : screen_error_exact<16>(sc, sc.e16[at]); }
                    if(!sc.floats) {
                        // Within 2047 in the other two channels: their f32 distances are these integers.
                        for(u32 k = 0; k < (sc.two ? 8u : 16u); ++k) {
                            for(u32 j = 0; j < N; ++j) { sc.other[k].v[j] = S::to_f(sc.other_i[k].v[j] >> 8); }
                        }
                        sc.floats = true;
                    }
                }
                const i32 bits = table.bits[mode];
                const i32 ua = unq(qa, bits);
                const i32 ub = unq(qb, bits);
                alignas(64) f32 entry[16];
                entries(entry_weight[sc.two ? 1 : 0], false, ua, ub, ua, ub, entry);
                if(p.weighted) { return sc.two ? screen_error<8, true>(sc, entry) : screen_error<16, true>(sc, entry); }
                return sc.two ? screen_error<8, false>(sc, entry) : screen_error<16, false>(sc, entry);
            }

            void record(const Scored1& t, Scored1* slot, i32 slot_index) {
                if(table.regions[t.c.mode] == 1) {
                    if(t.error < best1.error) { best1 = t; }
                    return;
                }
                if(t.error < slot->error) { *slot = t; }
                if(t.error < best2.error) {
                    best2 = t;
                    best2_slot = slot_index;
                }
            }

            // The climb from s (bc6h.cpp's climbed); whether it reached a local optimum, which goes to `summit`.
            [[nodiscard]] auto climbed(Scored1 s, bool pairs, Cand1& summit, Scored1* slot, i32 slot_index) -> bool {
                const i32 mode = s.c.mode;
                const u32 regions = static_cast<u32>(table.regions[mode]);
                if(exact) {
                    // The moves keep the shape: each region's range of values, for within_2047.
                    const u32 mask = regions == 2 ? static_cast<u32>(shape_table.mask[s.c.shape]) : 0u;
                    for(u32 r = 0; r < regions; ++r) {
                        for(u32 c = 0; c < 3; ++c) {
                            i32 lo = std::numeric_limits<i32>::max();
                            i32 hi = std::numeric_limits<i32>::min();
                            for(u32 i = 0; i < 16; ++i) {
                                if((((mask >> i) & 1u) != 0) != (r == 1)) { continue; }
                                lo = xv[c][i] < lo ? xv[c][i] : lo;
                                hi = xv[c][i] > hi ? xv[c][i] : hi;
                            }
                            region_lo[r][c] = lo;
                            region_hi[r][c] = hi;
                        }
                    }
                }
                const i32 top = table.top[mode];
                const i32 lo = p.is_signed ? -top : 0;
                const auto inside = [&](i32 q) { return q >= lo && q <= top; };
                constexpr i32 moves[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}};
                const u32 move_count = pairs ? 8u : 4u;
                bool changed[2] = {true, true};
                Screen screen;
                for(u32 sweep = 0; sweep < hill_climb_sweeps; ++sweep) {
                    bool changing[2] = {false, false};
                    for(u32 r = 0; r < regions; ++r) {
                        if(!changed[r]) { continue; }
                        const u32 ea = 2 * r;
                        const u32 eb = (2 * r) + 1;
                        for(u32 ch = 0; ch < 3; ++ch) {
                            build(screen, s.c, r, ch);
                            f32 current = screen_error(screen, s.c.q[ea][ch], s.c.q[eb][ch], mode, 4);
                            for(u32 mv = 0; mv < move_count; ++mv) {
                                Cand1 c = s.c;
                                c.q[ea][ch] += moves[mv][0];
                                c.q[eb][ch] += moves[mv][1];
                                // (s.c fits, so only channel ch's deltas need checking.)
                                if(!inside(c.q[ea][ch]) || !inside(c.q[eb][ch]) || !fits_channel(c, ch)) { continue; }
                                const u32 at = static_cast<u32>((3 * (moves[mv][0] + 1)) + moves[mv][1] + 1);
                                const f32 e = screen_error(screen, c.q[ea][ch], c.q[eb][ch], mode, at);
                                if(!(e < current)) { continue; }
                                const Scored1 t = evaluate(c);
                                record(t, slot, slot_index);
                                if(!(t.error < s.error)) { continue; }
                                s = t;
                                changing[r] = true;
                                if(!same_fields(t.c, c)) {
                                    // evaluate() swapped the region's endpoints: its entries are mirrored.
                                    build(screen, s.c, r, ch);
                                    current = screen_error(screen, s.c.q[ea][ch], s.c.q[eb][ch], mode, 4);
                                } else {
                                    // The move's own fields: its screen is the one just made.
                                    if(screen.exact) { aim(screen, s.c.q[ea][ch], s.c.q[eb][ch], table.bits[mode]); }
                                    current = e;
                                }
                            }
                        }
                    }
                    if(!(changing[0] || changing[1]) || s.error == 0.0f) {
                        summit = s.c;
                        return true;
                    }
                    changed[0] = changing[0];
                    changed[1] = changing[1];
                }
                return false;
            }

            // bc6h.cpp's hill_climb: slot is the rank slot of a two-region start (its shape's best), else null.
            void hill_climb(const Scored1& start, bool pairs, Scored1* slot, i32 slot_index) {
                if(start.error == no_error || start.error == 0.0f) { return; }
                for(u32 k = 0; k < summits.count; ++k) {
                    const Cand1& c = summits.c[k];
                    if(c.mode == start.c.mode && c.shape == start.c.shape && same_fields(c, start.c) && (summits.pairs[k] || !pairs)) { return; }
                }
                Cand1 summit;
                if(!climbed(start, pairs, summit, slot, slot_index)) { return; }  // stopped by the sweep limit
                const u32 k = summits.count < 4 ? summits.count++ : 3;
                summits.c[k] = summit;
                summits.pairs[k] = pairs;
            }
        };

        // ---- The chunk's blocks between passes ---------------------------------------------------------------------
        // After Realtime: the best (one-region) candidate, its principal line and the one-region modes tried on it.
        struct State {
            i32 mode[chunk];
            i32 q[2][3][chunk];
            f32 error[chunk];
            i32 index[2][chunk];  // 4 bits per pixel, pixels 0..7 and 8..15
            f32 line1[2][3][chunk];
            i32 tried1[chunk];
        };

        // ---- One block per lane ----------------------------------------------------------------------------------
        template<class Arch>
        struct Group : Simd<Arch> {
            using S = Simd<Arch>;
            using typename S::F;
            using typename S::I;
            using typename S::M;
            using typename S::MI;
            using typename S::U;
            using S::W;
            using S::to_mi;
            using S::to_m;
            using S::to_f;
            using S::to_i;
            using S::min_of;
            using S::max_of;
            using S::bit;
            using S::sum16;

            struct Cand {
                I mode;
                I shape;
                I q[4][3];  // one region: q[2], q[3] are 0
            };
            struct Scored {
                Cand c;
                F error;
                I index[2];  // 4 bits per pixel: pixels 0..7, 8..15
            };
            struct Line {
                F a[3];
                F b[3];
            };
            // A mode's field precision and deltas, per lane.
            struct ModeData {
                I P;
                I H;
                I top;
                I high;
                F scale;  // 31 / step
                MI transformed;
                I limit[3];
            };

            const KernelParams& p;
            const ModeTable& table;
            bool is_signed = false;
            u32 lanes = 0;     // live lanes; the others repeat the last block
            u32 id[W] = {};    // the block (in the chunk) of each lane
            F x[3][16];        // channel-major values
            F w[3];
            F lowest;          // the smallest value (clamp_value)
            // For the exact integer error (uniform weights): each pixel's (16 r, 16 g) and (16 b, 0) as 16-bit halves
            // (modulo 2^16), and each channel's least and greatest value.
            I pixel_rg[16];
            I pixel_b[16];
            I xlo[3];
            I xhi[3];

            Scored best1;
            Scored best2;
            I best2_slot;
            Scored slot_best[slots];  // the best candidate of the shape of each rank (from rank_shapes on)
            Line slot_lines[slots][2];
            I tried[slots];  // per rank: modes tried on its principal lines
            I order[slots];  // the shape of each rank (of the first ranks_found)
            I rank_key[shape_count];  // per shape: its score and number (rank_shapes), the ranks found taken out
            u32 ranks_found = 0;
            I tried1;        // one-region modes tried on the principal line
            Line line1;
            MI done;
            u32 have_lines = 0;
            u32 slots_used = 0;
            bool ranked = false;
            Summits summits[W];

            Group(const KernelParams& params, const u16* halves, const u32* ids, u32 live)
                : p(params), table(mode_tables[params.is_signed ? 1 : 0]), is_signed(params.is_signed), lanes(live) {
                SLOP_PROFILE(stage_load);
                for(u32 l = 0; l < W; ++l) { id[l] = ids[l < live ? l : live - 1]; }
                I values[48];
                S::load_blocks(halves, id, is_signed, values);
                for(u32 c = 0; c < 3; ++c) {
                    w[c] = F(p.w[c]);
                    for(u32 i = 0; i < 16; ++i) { x[c][i] = to_f(values[(i * 3) + c]); }
                }
                lowest = F(is_signed ? -max_half : 0.0f);
                if constexpr(S::has_madd) {
                    if(!p.weighted) {
                        for(u32 c = 0; c < 3; ++c) {
                            xlo[c] = values[c];
                            xhi[c] = xlo[c];
                        }
                        for(u32 i = 0; i < 16; ++i) {
                            const I v[3] = {values[i * 3], values[(i * 3) + 1], values[(i * 3) + 2]};
                            pixel_rg[i] = S::pack16(v[0], v[1]);
                            pixel_b[i] = S::pack16(v[2], I(0));
                            for(u32 c = 0; c < 3; ++c) {
                                xlo[c] = xsimd::min(xlo[c], v[c]);
                                xhi[c] = xsimd::max(xhi[c], v[c]);
                            }
                        }
                    }
                }
                best1 = none();
                best2 = none();
                best2_slot = I(0);
                tried1 = I(0);
                line1 = zero_line();
                done = MI(false);
            }

            [[nodiscard]] static auto none() -> Scored {
                Scored s;
                s.c.mode = I(0);
                s.c.shape = I(0);
                for(u32 e = 0; e < 4; ++e) {
                    for(u32 ch = 0; ch < 3; ++ch) { s.c.q[e][ch] = I(0); }
                }
                s.error = F(no_error);
                s.index[0] = I(0);
                s.index[1] = I(0);
                return s;
            }

            [[nodiscard]] static auto zero_line() -> Line {
                Line l;
                for(u32 c = 0; c < 3; ++c) {
                    l.a[c] = F(0.0f);
                    l.b[c] = F(0.0f);
                }
                return l;
            }

            static void take(const MI& m, const Cand& from, Cand& to) {
                to.mode = xsimd::select(m, from.mode, to.mode);
                to.shape = xsimd::select(m, from.shape, to.shape);
                for(u32 e = 0; e < 4; ++e) {
                    for(u32 ch = 0; ch < 3; ++ch) { to.q[e][ch] = xsimd::select(m, from.q[e][ch], to.q[e][ch]); }
                }
            }
            static void take(const MI& m, const Scored& from, Scored& to) {
                take(m, from.c, to.c);
                to.error = xsimd::select(to_m(m), from.error, to.error);
                to.index[0] = xsimd::select(m, from.index[0], to.index[0]);
                to.index[1] = xsimd::select(m, from.index[1], to.index[1]);
            }
            static void take(const MI& m, const Line& from, Line& to) {
                const M mf = to_m(m);
                for(u32 c = 0; c < 3; ++c) {
                    to.a[c] = xsimd::select(mf, from.a[c], to.a[c]);
                    to.b[c] = xsimd::select(mf, from.b[c], to.b[c]);
                }
            }

            [[nodiscard]] auto clamp_value(const F& v) const -> F { return S::clamp_of(v, lowest, F(max_half)); }

            // ---- Modes and the decoder model -------------------------------------------------------------------

            [[nodiscard]] auto mode_data(u32 m) const -> ModeData {
                ModeData d;
                d.P = I(table.P[m]);
                d.H = I(table.H[m]);
                d.top = I(table.top[m]);
                d.high = I(table.high[m]);
                d.scale = F(std::bit_cast<f32>(table.scale[m]));
                d.transformed = I(table.transformed[m]) != I(0);
                for(u32 c = 0; c < 3; ++c) { d.limit[c] = I(table.limit[c][m]); }
                return d;
            }
            [[nodiscard]] auto mode_data(const I& m) const -> ModeData {
                ModeData d;
                d.P = S::lookup16(table.P, m);
                d.H = S::lookup16(table.H, m);
                d.top = S::lookup16(table.top, m);
                d.high = S::lookup16(table.high, m);
                d.scale = xsimd::bitwise_cast<f32>(S::lookup16(table.scale, m));
                d.transformed = S::lookup16(table.transformed, m) != I(0);
                for(u32 c = 0; c < 3; ++c) { d.limit[c] = S::lookup16(table.limit[c], m); }
                return d;
            }

            // Endpoint field -> 16-bit intermediate (unquantize).
            [[nodiscard]] auto unq(const I& q, const ModeData& d) const -> I {
                if(is_signed) {
                    const I mag = xsimd::abs(q);
                    const I u = xsimd::select(mag == I(0), I(0), xsimd::select(mag >= d.top, d.high, mag * d.P + d.H));
                    return xsimd::select(q < I(0), -u, u);
                }
                return xsimd::select(q == I(0), I(0), xsimd::select(q >= d.top, d.high, q * d.P + d.H));
            }

            [[nodiscard]] auto finish_of(const I& v) const -> I {
                if(is_signed) {
                    const I mag = (xsimd::abs(v) * I(31)) >> 5;
                    return xsimd::select(v < I(0), -mag, mag);
                }
                return (v * I(31)) >> 6;
            }

            // A target of nearest_field: its magnitude m (clamped; 0 for a negative UF16 target), m / 31 and its sign.
            struct Target {
                F m;
                F m31;
                M negative;
            };
            [[nodiscard]] auto target_of(const F& target) const -> Target {
                Target t;
                t.negative = is_signed ? (target < F(0.0f)) : M(false);
                t.m = min_of(xsimd::select(t.negative, -target, max_of(target, F(0.0f))), F(max_half));
                t.m31 = t.m / F(31.0f);
                return t;
            }

            // The field whose decoded endpoint is nearest to the target (bc6h.cpp's nearest_fields, one lane each).
            [[nodiscard]] auto nearest_field(const F& target, const ModeData& d) const -> I { return nearest_field(target_of(target), d); }
            [[nodiscard]] auto nearest_field(const Target& t, const ModeData& d) const -> I {
                // The encoder's estimate m / step: step = 31 / scale with scale a power of two, and scaling by a power of
                // two commutes with rounding (below 2^-126 both truncate to 0), so fl(m / step) = fl(m / 31) * scale.
                const F& m = t.m;
                const M& negative = t.negative;
                const I estimate = to_i(t.m31 * d.scale);
                I best{0};
                F best_error{no_error};
                for(i32 delta = -1; delta <= 2; ++delta) {
                    const I q = xsimd::min(xsimd::max(estimate + I(delta), I(0)), d.top);
                    const I u = xsimd::select(q == I(0), I(0), xsimd::select(q == d.top, d.high, q * d.P + d.H));
                    const I decoded = is_signed ? (u * I(31)) >> 5 : (u * I(31)) >> 6;
                    const F error = xsimd::abs(to_f(decoded) - m);
                    const M better = error < best_error;
                    best_error = xsimd::select(better, error, best_error);
                    best = xsimd::select(to_mi(better), q, best);
                }
                return is_signed ? xsimd::select(to_mi(negative), -best, best) : best;
            }

            [[nodiscard]] auto decoded_line(const Cand& c, u32 region, const ModeData& d) const -> Line {
                Line l;
                for(u32 ch = 0; ch < 3; ++ch) {
                    l.a[ch] = to_f(finish_of(unq(c.q[2 * region][ch], d)));
                    l.b[ch] = to_f(finish_of(unq(c.q[(2 * region) + 1][ch], d)));
                }
                return l;
            }

            // Each lane's values of the pixel at region 1's anchor of `shape`.
            void anchor_values(const I& shape, F (&at)[3]) const {
                const I a = S::lookup32(shape_table.anchor, shape);
                const M two = to_m(a == I(2));
                const M eight = to_m(a == I(8));
                for(u32 c = 0; c < 3; ++c) { at[c] = xsimd::select(two, x[c][2], xsimd::select(eight, x[c][8], x[c][15])); }
            }

            // ---- The judge -------------------------------------------------------------------------------------

            // Each pixel's nearest palette entry (the first of the least error) and that error, in f32 as bc6h.cpp's
            // evaluate computes them.
            template<bool two, bool weighted>
            void nearest_entries(const I (&palette)[3][16], const I& mask, F (&best)[16], I (&at)[16]) const {
                constexpr u32 count = two ? 8 : 16;
                F pal[3][16];
                for(u32 ch = 0; ch < 3; ++ch) {
                    for(u32 k = 0; k < 16; ++k) { pal[ch][k] = to_f(palette[ch][k]); }
                }
                for(u32 i = 0; i < 16; ++i) {
                    const M in1 = to_m(bit(mask, i));
                    F low{no_error};
                    F index{0.0f};
                    for(u32 k = 0; k < count; ++k) {
                        F pr = pal[0][k];
                        F pg = pal[1][k];
                        F pb = pal[2][k];
                        if constexpr(two) {
                            pr = xsimd::select(in1, pal[0][8 + k], pr);
                            pg = xsimd::select(in1, pal[1][8 + k], pg);
                            pb = xsimd::select(in1, pal[2][8 + k], pb);
                        }
                        const F dr = pr - x[0][i];
                        const F dg = pg - x[1][i];
                        const F db = pb - x[2][i];
                        F e;
                        if constexpr(weighted) {
                            e = (w[0] * (dr * dr)) + (w[1] * (dg * dg)) + (w[2] * (db * db));
                        } else {
                            e = (dr * dr) + (dg * dg) + (db * db);
                        }
                        const M less = e < low;
                        low = xsimd::select(less, e, low);
                        index = xsimd::select(less, F(static_cast<f32>(k)), index);
                    }
                    best[i] = low;
                    at[i] = to_i(index);
                }
            }

            // Whether every lane's palette entries are within 2047 of each of its pixels in each channel (a bound over
            // both regions' entries, which lie between their region's end entries, and all 16 pixels).
            [[nodiscard]] auto within_2047(const I (&palette)[3][16], bool two) const -> bool {
                MI ok(true);
                for(u32 ch = 0; ch < 3; ++ch) {
                    I lo = xsimd::min(palette[ch][0], palette[ch][15]);
                    I hi = xsimd::max(palette[ch][0], palette[ch][15]);
                    if(two) {
                        lo = xsimd::min(lo, xsimd::min(palette[ch][7], palette[ch][8]));
                        hi = xsimd::max(hi, xsimd::max(palette[ch][7], palette[ch][8]));
                    }
                    ok = ok & (hi - xlo[ch] <= I(2047)) & (xhi[ch] - lo <= I(2047));
                }
                return xsimd::all(ok);
            }

            // nearest_entries with uniform weights, in integers: when every difference d is at most 2047 (within_2047),
            // an entry's error e = dr^2 + dg^2 + db^2 is an integer below 2^24, exactly the f32 that the float loop
            // computes, and 256 e + k^2 is one unsigned 32-bit key from two madd16 of the 16-bit halves (16 dr, 16 dg)
            // and (16 db, k); with VNNI, 256 e + k from two vpdpwssd onto k. The least key is the least error at its
            // first entry k: the strict-less loop's. Returns the total error, sum16 of the f32 errors: the integer
            // total when every lane's is at most 2^24 (then each of the float sums is exact).
            template<bool two>
            [[nodiscard]] auto nearest_entries_exact(const I (&palette)[3][16], const I& mask, I (&at)[16]) const -> F {
                constexpr u32 count = two ? 8 : 16;
                I prg[16];
                I pb[16];
                for(u32 k = 0; k < 16; ++k) {
                    prg[k] = S::pack16(palette[0][k], palette[1][k]);
                    pb[k] = S::vnni ? S::pack16(palette[2][k], I(0)) : S::pack16(palette[2][k], I(0)) | I(static_cast<i32>((k % count) << 16));
                }
                I error[16];
                for(u32 i = 0; i < 16; ++i) {
                    const MI in1 = bit(mask, i);
                    U low{0xFFFFFFFFu};
                    for(u32 k = 0; k < count; ++k) {
                        I rg = prg[k];
                        I b = pb[k];
                        if constexpr(two) {
                            rg = xsimd::select(in1, prg[8 + k], rg);
                            b = xsimd::select(in1, pb[8 + k], b);
                        }
                        const I drg = S::sub16(rg, pixel_rg[i]);
                        const I db = S::sub16(b, pixel_b[i]);
                        if constexpr(S::vnni) {
                            low = xsimd::min(low, xsimd::bitwise_cast<u32>(S::madd16_add(S::madd16_add(I(static_cast<i32>(k)), drg, drg), db, db)));
                        } else {
                            low = xsimd::min(low, xsimd::bitwise_cast<u32>(S::madd16_add(S::madd16(drg, drg), db, db)));
                        }
                    }
                    error[i] = xsimd::bitwise_cast<i32>(low >> 8);
                    if constexpr(S::vnni) {
                        at[i] = xsimd::bitwise_cast<i32>(low & U(255u));
                    } else {
                        at[i] = to_i(xsimd::sqrt(to_f(xsimd::bitwise_cast<i32>(low & U(255u)))));  // k from k^2, exactly
                    }
                }
                I total = error[0];
                for(u32 i = 1; i < 16; ++i) { total = total + error[i]; }
                if(xsimd::all(total <= I(1 << 24))) { return to_f(total); }
                F best[16];
                for(u32 i = 0; i < 16; ++i) { best[i] = to_f(error[i]); }
                return sum16(best);
            }

            template<bool two, bool weighted>
            [[nodiscard]] auto evaluate_as(const Cand& c, const ModeData& d) const -> Scored {
                // The palettes: one region's entry k in lane k; two regions, region r's entry k at 8r + k. The
                // decoder's (a (64 - w) + b w + 32) >> 6 is a + (((b - a) w + 32) >> 6), as 64 a is a multiple of 64.
                I palette[3][16];
                for(u32 ch = 0; ch < 3; ++ch) {
                    const I a0 = unq(c.q[0][ch], d);
                    const I a1 = two ? unq(c.q[2][ch], d) : a0;
                    const I span0 = unq(c.q[1][ch], d) - a0;
                    const I span1 = two ? unq(c.q[3][ch], d) - a1 : span0;
                    for(u32 k = 0; k < 16; ++k) {
                        const bool second = two && k >= 8;
                        const i32 weight = entry_weight[two ? 1 : 0][k];
                        palette[ch][k] = finish_of((second ? a1 : a0) + (((second ? span1 : span0) * I(weight) + I(32)) >> 6));
                    }
                }
                const I mask = two ? S::lookup32(shape_table.mask, c.shape) : I(0);
                I at[16];
                Scored s;
                s.c = c;
                const auto floats = [&] {
                    F best[16];
                    nearest_entries<two, weighted>(palette, mask, best, at);
                    return sum16(best);
                };
                if constexpr(!weighted && S::has_madd) {
                    s.error = within_2047(palette, two) ? nearest_entries_exact<two>(palette, mask, at) : floats();
                } else {
                    s.error = floats();
                }
                // The anchors: an anchor index with its top bit set swaps the region's endpoints and mirrors its indices.
                const i32 top = two ? 7 : 15;
                const MI swap0 = at[0] > I(top / 2);
                MI swap1(false);
                if constexpr(two) {
                    const I a = S::lookup32(shape_table.anchor, c.shape);
                    const I anchor_index = xsimd::select(a == I(2), at[2], xsimd::select(a == I(8), at[8], at[15]));
                    swap1 = anchor_index > I(top / 2);
                }
                // The indices, 4 bits each, then mirrored in the swapped regions: top - k = top ^ k (top is 7 or 15).
                for(u32 j = 0; j < 2; ++j) {
                    I word = at[8 * j];
                    for(u32 i = 1; i < 8; ++i) { word = word | (at[(8 * j) + i] << static_cast<i32>(4 * i)); }
                    I flip;
                    if constexpr(two) {
                        const I in1 = S::lookup32(shape_table.nibbles1[j], c.shape);
                        flip = (in1 & xsimd::select(swap1, I(-1), I(0))) | (xsimd::bitwise_andnot(I(0x77777777), in1) & xsimd::select(swap0, I(-1), I(0)));
                    } else {
                        flip = xsimd::select(swap0, I(-1), I(0));
                    }
                    s.index[j] = word ^ flip;
                }
                for(u32 ch = 0; ch < 3; ++ch) {
                    s.c.q[0][ch] = xsimd::select(swap0, c.q[1][ch], c.q[0][ch]);
                    s.c.q[1][ch] = xsimd::select(swap0, c.q[0][ch], c.q[1][ch]);
                    if constexpr(two) {
                        s.c.q[2][ch] = xsimd::select(swap1, c.q[3][ch], c.q[2][ch]);
                        s.c.q[3][ch] = xsimd::select(swap1, c.q[2][ch], c.q[3][ch]);
                    }
                }
                const MI check = swap0 & d.transformed;
                if(xsimd::any(check)) {
                    // A swapped base endpoint moves every delta: whether they still reach (fits()).
                    MI fit(true);
                    for(u32 e = 1; e < (two ? 4u : 2u); ++e) {
                        for(u32 ch = 0; ch < 3; ++ch) {
                            const I delta = s.c.q[e][ch] - s.c.q[0][ch];
                            fit = fit & (delta >= -d.limit[ch]) & (delta < d.limit[ch]);
                        }
                    }
                    s.error = xsimd::select(to_m(check & ~fit), F(no_error), s.error);
                }
                return s;
            }

            template<bool two>
            [[nodiscard]] auto evaluate(const Cand& c, const ModeData& d) const -> Scored {
                SLOP_PROFILE(stage_in_evaluate);
                return p.weighted ? evaluate_as<two, true>(c, d) : evaluate_as<two, false>(c, d);
            }

            void record1(const Scored& s, const MI& need) {
                take(need & to_mi(s.error < best1.error), s, best1);
            }
            // A two-region candidate of the shape of rank `slot` (the same in every lane).
            void record2(const Scored& s, const MI& need, u32 slot) {
                take(need & to_mi(s.error < slot_best[slot].error), s, slot_best[slot]);
                const MI better = need & to_mi(s.error < best2.error);
                take(better, s, best2);
                best2_slot = xsimd::select(better, I(static_cast<i32>(slot)), best2_slot);
            }
            // Likewise, the rank slot per lane.
            void record2(const Scored& s, const MI& need, const I& slot) {
                for(u32 r = 0; r < slots_used; ++r) { take(need & (slot == I(static_cast<i32>(r))) & to_mi(s.error < slot_best[r].error), s, slot_best[r]); }
                const MI better = need & to_mi(s.error < best2.error);
                take(better, s, best2);
                best2_slot = xsimd::select(better, slot, best2_slot);
            }

            [[nodiscard]] auto slot_scored(const I& slot) const -> Scored {
                Scored s = none();
                for(u32 r = 0; r < slots_used; ++r) { take(slot == I(static_cast<i32>(r)), slot_best[r], s); }
                return s;
            }

            // ---- Fitting ---------------------------------------------------------------------------------------

            // The principal axis of the pixels in `members` (per lane), from the smallest to the largest projection
            // (bc6h.cpp's principal_line).
            [[nodiscard]] auto principal_line(const I& members) const -> Line {
                SLOP_PROFILE(stage_in_lines);
                F in[16];
                M inside[16];
                I count{0};
                for(u32 i = 0; i < 16; ++i) {
                    const MI m = bit(members, i);
                    inside[i] = to_m(m);
                    in[i] = xsimd::select(inside[i], F(1.0f), F(0.0f));
                    count = count + xsimd::select(m, I(1), I(0));
                }
                const F n = to_f(count);
                F mean[3];
                for(u32 c = 0; c < 3; ++c) {
                    F t[16];
                    for(u32 i = 0; i < 16; ++i) { t[i] = in[i] * x[c][i]; }
                    mean[c] = sum16(t) / n;
                }
                F y[3][16];
                for(u32 c = 0; c < 3; ++c) {
                    const F rw{p.root_w[c]};
                    for(u32 i = 0; i < 16; ++i) { y[c][i] = in[i] * (rw * (x[c][i] - mean[c])); }
                }
                F s[6];
                {
                    constexpr u32 pairs[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
                    for(u32 j = 0; j < 6; ++j) {
                        F t[16];
                        for(u32 i = 0; i < 16; ++i) { t[i] = y[pairs[j][0]][i] * y[pairs[j][1]][i]; }
                        s[j] = sum16(t);
                    }
                }
                Line line;
                for(u32 c = 0; c < 3; ++c) {
                    line.a[c] = mean[c];
                    line.b[c] = mean[c];
                }
                const F trace = s[0] + s[3] + s[5];
                M good = trace > F(0.0f);
                if(!xsimd::any(good)) { return line; }
                const F inv_trace = F(1.0f) / trace;
                for(F& entry : s) { entry = entry * inv_trace; }
                const M c1 = (s[3] > s[0]) & (s[3] >= s[5]);
                const M c2 = ~c1 & (s[5] > s[0]) & (s[5] > s[3]);
                F v0 = xsimd::select(c1, s[1], xsimd::select(c2, s[2], s[0]));
                F v1 = xsimd::select(c1, s[3], xsimd::select(c2, s[4], s[1]));
                F v2 = xsimd::select(c1, s[4], xsimd::select(c2, s[5], s[2]));
                for(u32 iteration = 0; iteration < 4; ++iteration) {
                    const F n0 = (s[0] * v0) + (s[1] * v1) + (s[2] * v2);
                    const F n1 = (s[1] * v0) + (s[3] * v1) + (s[4] * v2);
                    const F n2 = (s[2] * v0) + (s[4] * v1) + (s[5] * v2);
                    v0 = n0;
                    v1 = n1;
                    v2 = n2;
                }
                const F length = xsimd::sqrt((v0 * v0) + (v1 * v1) + (v2 * v2));
                good = good & (length > F(0.0f));
                v0 = v0 / length;
                v1 = v1 / length;
                v2 = v2 / length;
                F tlo[16];
                F thi[16];
                for(u32 i = 0; i < 16; ++i) {
                    const F t = (y[0][i] * v0) + (y[1][i] * v1) + (y[2][i] * v2);
                    tlo[i] = xsimd::select(inside[i], t, F(no_error));
                    thi[i] = xsimd::select(inside[i], t, F(-no_error));
                }
                const F lo = S::min16(tlo);
                const F hi = S::max16(thi);
                const F v[3] = {v0, v1, v2};
                for(u32 c = 0; c < 3; ++c) {
                    const F u = p.root_w[c] > 0.0f ? v[c] / F(p.root_w[c]) : F(0.0f);
                    line.a[c] = xsimd::select(good, clamp_value(mean[c] + (u * lo)), mean[c]);
                    line.b[c] = xsimd::select(good, clamp_value(mean[c] + (u * hi)), mean[c]);
                }
                return line;
            }

            // The endpoints that minimise the squared error of the given indices over `members`, in the lanes where
            // the system is not singular (returned); the other lanes keep `line` (bc6h.cpp's least_squares).
            [[nodiscard]] auto least_squares(const I& members, const I (&index)[2], bool two, Line& line) const -> MI {
                SLOP_PROFILE(stage_in_lines);
                F in[16];
                F alpha[16];
                F beta[16];
                for(u32 i = 0; i < 16; ++i) {
                    in[i] = xsimd::select(to_m(bit(members, i)), F(1.0f), F(0.0f));
                    const I k = (index[i >> 3] >> static_cast<i32>(4 * (i & 7u))) & I(15);
                    const I weight = two ? ((((k & I(7)) * I(64)) + I(3)) * I(9363)) >> 16 : (((k * I(64)) + I(7)) * I(4370)) >> 16;
                    beta[i] = in[i] * (to_f(weight) / F(64.0f));
                }
                for(u32 i = 0; i < 16; ++i) { alpha[i] = in[i] - beta[i]; }
                const auto dot = [](const F (&a)[16], const F (&b)[16]) {
                    F t[16];
                    for(u32 i = 0; i < 16; ++i) { t[i] = a[i] * b[i]; }
                    return sum16(t);
                };
                const F aa = dot(alpha, alpha);
                const F ab = dot(alpha, beta);
                const F bb = dot(beta, beta);
                F xa[3];
                F xb[3];
                for(u32 c = 0; c < 3; ++c) {
                    xa[c] = dot(alpha, x[c]);
                    xb[c] = dot(beta, x[c]);
                }
                const F det = (aa * bb) - (ab * ab);
                const M ok = det > F(1e-4f) * aa * bb;
                for(u32 c = 0; c < 3; ++c) {
                    line.a[c] = xsimd::select(ok, clamp_value(((xa[c] * bb) - (xb[c] * ab)) / det), line.a[c]);
                    line.b[c] = xsimd::select(ok, clamp_value(((xb[c] * aa) - (xa[c] * ab)) / det), line.b[c]);
                }
                return to_mi(ok);
            }

            // Swaps a line's ends where the anchor pixel (its values `at`) is nearer the second end.
            void orient(Line& line, const F (&at)[3]) const {
                F da{0.0f};
                F db{0.0f};
                for(u32 c = 0; c < 3; ++c) {
                    da += w[c] * (at[c] - line.a[c]) * (at[c] - line.a[c]);
                    db += w[c] * (at[c] - line.b[c]) * (at[c] - line.b[c]);
                }
                const M swap = db < da;
                for(u32 c = 0; c < 3; ++c) {
                    const F a = line.a[c];
                    line.a[c] = xsimd::select(swap, line.b[c], a);
                    line.b[c] = xsimd::select(swap, a, line.b[c]);
                }
            }

            void orient0(Line& line) const {
                const F at[3] = {x[0][0], x[1][0], x[2][0]};
                orient(line, at);
            }

            // A line widened by index steps beyond either end (bc6h.cpp's widened).
            [[nodiscard]] auto widened(const Line& line, u32 tweak, u32 steps) const -> Line {
                const f32 units = tweak >= 4 ? 2.0f : 1.0f;
                const f32 lo_out = static_cast<f32>((tweak >> 1) & 1u) * units;
                const f32 hi_out = static_cast<f32>(tweak & 1u) * units;
                const f32 inside = static_cast<f32>(steps) - lo_out - hi_out;
                const F f0{-lo_out / inside};
                const F f1{1.0f + (hi_out / inside)};
                Line l;
                for(u32 ch = 0; ch < 3; ++ch) {
                    const F d = line.b[ch] - line.a[ch];
                    l.a[ch] = clamp_value(line.a[ch] + (d * f0));
                    l.b[ch] = clamp_value(line.a[ch] + (d * f1));
                }
                return l;
            }

            // ---- Quantization ----------------------------------------------------------------------------------

            // The lines of R regions quantized at one precision, cached per precision for the modes that share it
            // (bc6h.cpp's Quantizer; a precision is the same in every lane here).
            template<u32 R>
            struct Quantizer {
                const Group& g;
                Line lines[R];
                Target targets[2 * R][3];  // each endpoint's, shared by the precisions
                I fields_of[8][2 * R][3];  // per precision slot (precision_slot), filled on demand
                u32 known = 0;

                Quantizer(const Group& group, const Line& l0) requires(R == 1) : g(group) {
                    lines[0] = l0;
                    aim();
                }
                Quantizer(const Group& group, const Line& l0, const Line& l1) requires(R == 2) : g(group) {
                    lines[0] = l0;
                    lines[1] = l1;
                    aim();
                }

                void aim() {
                    for(u32 r = 0; r < R; ++r) {
                        for(u32 ch = 0; ch < 3; ++ch) {
                            targets[2 * r][ch] = g.target_of(lines[r].a[ch]);
                            targets[(2 * r) + 1][ch] = g.target_of(lines[r].b[ch]);
                        }
                    }
                }

                [[nodiscard]] static constexpr auto precision_slot(i32 bits) -> u32 { return bits == 16 ? 7u : static_cast<u32>(bits - 6); }

                // False in the lanes where some endpoint is surely beyond the reach of mode m's deltas.
                [[nodiscard]] auto may_fit(u32 m) const -> MI {
                    if(g.table.transformed[m] == 0) { return MI(true); }
                    M ok(true);
                    for(u32 ch = 0; ch < 3; ++ch) {
                        F far = xsimd::abs(lines[0].b[ch] - lines[0].a[ch]);
                        if constexpr(R == 2) {
                            const F f1 = xsimd::abs(lines[1].a[ch] - lines[0].a[ch]);
                            const F f2 = xsimd::abs(lines[1].b[ch] - lines[0].a[ch]);
                            far = S::max_of(S::max_of(far, f1), f2);
                        }
                        ok = ok & ~(far > F(g.table.reach[ch][m]));
                    }
                    return to_mi(ok);
                }

                [[nodiscard]] auto fields(i32 bits, u32 m) -> const I (&)[2 * R][3] {
                    const u32 slot = precision_slot(bits);
                    if(((known >> slot) & 1u) == 0) {
                        SLOP_PROFILE(stage_in_quantize);
                        const ModeData d = g.mode_data(m);
                        for(u32 e = 0; e < 2 * R; ++e) {
                            for(u32 ch = 0; ch < 3; ++ch) { fields_of[slot][e][ch] = g.nearest_field(targets[e][ch], d); }
                        }
                        known |= 1u << slot;
                    }
                    return fields_of[slot];
                }

                // Mode m's candidate: the fields, each other endpoint of a transformed mode moved into the reach of
                // the base endpoint; exact (if given): the lanes where nothing moved.
                [[nodiscard]] auto candidate(u32 m, const I& shape, MI* exact = nullptr) -> Cand {
                    Cand c;
                    c.mode = I(static_cast<i32>(m));
                    c.shape = shape;
                    const I (&f)[2 * R][3] = fields(g.table.bits[m], m);
                    for(u32 e = 0; e < 4; ++e) {
                        for(u32 ch = 0; ch < 3; ++ch) { c.q[e][ch] = e < 2 * R ? f[e][ch] : I(0); }
                    }
                    MI moved(false);
                    if(g.table.transformed[m] != 0) {
                        const I lo{g.is_signed ? -g.table.top[m] : 0};
                        const I hi{g.table.top[m]};
                        for(u32 e = 1; e < 2 * R; ++e) {
                            for(u32 ch = 0; ch < 3; ++ch) {
                                const I limit{g.table.limit[ch][m]};
                                const I v = xsimd::min(xsimd::max(c.q[e][ch], xsimd::max(lo, c.q[0][ch] - limit)), xsimd::min(hi, c.q[0][ch] + limit - I(1)));
                                moved = moved | (v != c.q[e][ch]);
                                c.q[e][ch] = v;
                            }
                        }
                    }
                    if(exact != nullptr) { *exact = ~moved; }
                    return c;
                }

                // The candidate of each lane's own mode (and shape), with that mode's data d.
                [[nodiscard]] auto candidate(const I& mode, const I& shape, const ModeData& d) const -> Cand {
                    SLOP_PROFILE(stage_in_quantize);
                    Cand c;
                    c.mode = mode;
                    c.shape = shape;
                    for(u32 e = 0; e < 4; ++e) {
                        for(u32 ch = 0; ch < 3; ++ch) { c.q[e][ch] = e < 2 * R ? g.nearest_field(targets[e < 2 * R ? e : 0][ch], d) : I(0); }
                    }
                    if(xsimd::any(d.transformed)) {
                        const I lo = g.is_signed ? -d.top : I(0);
                        for(u32 e = 1; e < 2 * R; ++e) {
                            for(u32 ch = 0; ch < 3; ++ch) {
                                const I v = xsimd::min(xsimd::max(c.q[e][ch], xsimd::max(lo, c.q[0][ch] - d.limit[ch])), xsimd::min(d.top, c.q[0][ch] + d.limit[ch] - I(1)));
                                c.q[e][ch] = xsimd::select(d.transformed, v, c.q[e][ch]);
                            }
                        }
                    }
                    return c;
                }
            };

            struct Pick {
                I mode;
                Cand c;
            };

            // One region: the most precise mode whose deltas reach the line's ends (mode 11 reaches every line), and its
            // candidate, for the lanes of `active` (bc6h.cpp's ranked1).
            [[nodiscard]] auto ranked1(Quantizer<1>& qz, const MI& active) const -> Pick {
                Pick pick;
                pick.mode = I(static_cast<i32>(ladder1[3]));
                MI open = active;
                bool any_taken = false;
                for(u32 i = 0; i < 3; ++i) {
                    const MI try_it = open & qz.may_fit(ladder1[i]);
                    if(!xsimd::any(try_it)) { continue; }
                    MI exact;
                    const Cand c = qz.candidate(ladder1[i], I(0), &exact);
                    const MI taken = try_it & exact;
                    if(!any_taken) {
                        pick.c = c;
                        any_taken = true;
                    } else {
                        take(taken, c, pick.c);
                    }
                    pick.mode = xsimd::select(taken, I(static_cast<i32>(ladder1[i])), pick.mode);
                    open = open & ~taken;
                }
                if(!any_taken) {
                    pick.c = qz.candidate(ladder1[3], I(0));
                } else if(xsimd::any(open)) {
                    take(open, qz.candidate(ladder1[3], I(0)), pick.c);
                }
                return pick;
            }

            // Two regions: up to three modes per lane, in order (bc6h.cpp's ranked2).
            struct ModeList {
                MI has[3];
                I mode[3];
                Cand c[3];
            };

            [[nodiscard]] auto ranked2(Quantizer<2>& qz, const I& shape, u32 groups, bool mode10, const MI& active) const -> ModeList {
                ModeList list;
                I found{0};
                I first_group{99};
                MI open = active;
                list.mode[0] = I(9);
                list.mode[1] = I(9);
                bool have[2] = {false, false};
                for(u32 i = 0; i < 10 && groups > 0; ++i) {
                    const i32 g = group2[i];
                    const u32 m = ladder2[i];
                    const MI try_it = open & (first_group != I(g)) & qz.may_fit(m);
                    if(!xsimd::any(try_it)) { continue; }
                    MI exact;
                    const Cand c = qz.candidate(m, shape, &exact);
                    const MI taken = try_it & exact;
                    const MI first = taken & (found == I(0));
                    const MI second = taken & (found == I(1));
                    for(u32 j = 0; j < 2; ++j) {
                        const MI at = j == 0 ? first : second;
                        if(!xsimd::any(at)) { continue; }
                        if(!have[j]) {
                            list.c[j] = c;
                            have[j] = true;
                        } else {
                            take(at, c, list.c[j]);
                        }
                        list.mode[j] = xsimd::select(at, I(static_cast<i32>(m)), list.mode[j]);
                    }
                    open = open & ~(groups == 1 ? taken : second);
                    first_group = xsimd::select(first, I(g), first_group);
                    found = found + xsimd::select(taken, I(1), I(0));
                    if(!xsimd::any(open)) { break; }
                }
                // Mode 10 (four absolute 6-bit endpoints): always fits, so it reaches every line.
                const Cand c10 = qz.candidate(9, shape);
                const MI none_found = found == I(0);
                const MI one = found == I(1);
                const MI two = found == I(2);
                const MI m0_is10 = list.mode[0] == I(9);
                const MI m1_is10 = list.mode[1] == I(9);
                // Entry 0: the first mode found, else mode 10.
                if(!have[0]) { list.c[0] = c10; }
                take(none_found, c10, list.c[0]);
                list.mode[0] = xsimd::select(none_found, I(9), list.mode[0]);
                list.has[0] = active;
                // Entry 1: the second mode found, else mode 10 when asked for and not there yet.
                const MI add1 = mode10 ? one & ~m0_is10 : MI(false);
                if(!have[1]) { list.c[1] = c10; }
                take(add1, c10, list.c[1]);
                list.mode[1] = xsimd::select(add1, I(9), list.mode[1]);
                list.has[1] = active & (two | add1);
                // Entry 2: mode 10 after two others.
                list.c[2] = c10;
                list.mode[2] = I(9);
                list.has[2] = mode10 ? active & two & ~m0_is10 & ~m1_is10 : MI(false);
                return list;
            }

            // ---- Shape ranking ---------------------------------------------------------------------------------

            // The shapes ordered by how well one line per region fits their pixels (bc6h.cpp's rank_shapes): the
            // shapes of the first `slots` ranks, per lane.
            void rank_shapes() {
                SLOP_PROFILE(stage_in_rank);
                // The rank slots open here: every use of them follows the ranking (Realtime never ranks).
                for(u32 r = 0; r < slots; ++r) {
                    slot_best[r] = none();
                    tried[r] = I(0);
                }
                F mean[3];
                for(u32 c = 0; c < 3; ++c) { mean[c] = sum16(x[c]) / F(16.0f); }
                F v[9][16];
                const F rw0{p.root_w[0]};
                const F rw1{p.root_w[1]};
                const F rw2{p.root_w[2]};
                for(u32 i = 0; i < 16; ++i) {
                    const F y0 = rw0 * (x[0][i] - mean[0]);
                    const F y1 = rw1 * (x[1][i] - mean[1]);
                    const F y2 = rw2 * (x[2][i] - mean[2]);
                    v[0][i] = y0;
                    v[1][i] = y1;
                    v[2][i] = y2;
                    v[3][i] = y0 * y0;
                    v[4][i] = y0 * y1;
                    v[5][i] = y0 * y2;
                    v[6][i] = y1 * y1;
                    v[7][i] = y1 * y2;
                    v[8][i] = y2 * y2;
                }
                F total[9];
                for(u32 k = 0; k < 9; ++k) { total[k] = sum16(v[k]); }
                // The sums over region 1, from 0 in pixel order (the scalar encoder adds 0 * v for the other pixels: a sum
                // from +0 is never -0, so those terms change nothing). prefix[d][k]: the sum of the first d pixels of the
                // current shape's list, the prefix it shares with the shape before kept.
                F prefix[shape_walk.longest + 1][9];
                for(u32 k = 0; k < 9; ++k) { prefix[0][k] = F(0.0f); }
                for(u32 t = 0; t < shape_count; ++t) {
                    const u32 s = shape_walk.shape[t];
                    const u32 n = shape_table.count[s];
                    for(u32 d = shape_walk.shared[t]; d < n; ++d) {
                        const u32 i = shape_table.pixel[s][d];
                        for(u32 k = 0; k < 9; ++k) { prefix[d + 1][k] = prefix[d][k] + v[k][i]; }
                    }
                    const F (&one)[9] = prefix[n];
                    F score{0.0f};
                    for(u32 region = 0; region < 2; ++region) {
                        F sum[9];
                        for(u32 k = 0; k < 9; ++k) { sum[k] = region == 1 ? one[k] : total[k] - one[k]; }
                        const F inv_n{shape_table.inv_n[region][s]};
                        const F m0 = sum[0] * inv_n;
                        const F m1 = sum[1] * inv_n;
                        const F m2 = sum[2] * inv_n;
                        F s0 = sum[3] - (sum[0] * m0);
                        F s1 = sum[4] - (sum[0] * m1);
                        F s2 = sum[5] - (sum[0] * m2);
                        F s3 = sum[6] - (sum[1] * m1);
                        F s4 = sum[7] - (sum[1] * m2);
                        F s5 = sum[8] - (sum[2] * m2);
                        const F trace = s0 + s3 + s5;
                        const F inv_t = xsimd::select(trace > F(0.0f), F(1.0f) / trace, F(0.0f));
                        s0 *= inv_t;
                        s1 *= inv_t;
                        s2 *= inv_t;
                        s3 *= inv_t;
                        s4 *= inv_t;
                        s5 *= inv_t;
                        const M c1 = (s3 > s0) & (s3 >= s5);
                        const M c2 = ~c1 & (s5 > s0) & (s5 > s3);
                        F e0 = xsimd::select(c1, s1, xsimd::select(c2, s2, s0));
                        F e1 = xsimd::select(c1, s3, xsimd::select(c2, s4, s1));
                        F e2 = xsimd::select(c1, s4, xsimd::select(c2, s5, s2));
                        for(u32 iteration = 0; iteration < 3; ++iteration) {
                            const F f0 = (s0 * e0) + (s1 * e1) + (s2 * e2);
                            const F f1 = (s1 * e0) + (s3 * e1) + (s4 * e2);
                            const F f2 = (s2 * e0) + (s4 * e1) + (s5 * e2);
                            e0 = f0;
                            e1 = f1;
                            e2 = f2;
                        }
                        const F norm = (e0 * e0) + (e1 * e1) + (e2 * e2);
                        const F g0 = (s0 * e0) + (s1 * e1) + (s2 * e2);
                        const F g1 = (s1 * e0) + (s3 * e1) + (s4 * e2);
                        const F g2 = (s2 * e0) + (s4 * e1) + (s5 * e2);
                        const F lambda = xsimd::select(norm > F(0.0f), ((e0 * g0) + (e1 * g1) + (e2 * g2)) / norm, F(0.0f));
                        score += trace * max_of(F(1.0f) - lambda, F(0.0f));
                    }
                    // The scores' bits order like them (they are not negative); the lowest five bits give way to the shape.
                    rank_key[s] = (xsimd::bitwise_cast<i32>(score) & I(~31)) | I(static_cast<i32>(s));
                }
                ranks_found = 0;
                ranked = true;
            }

            // The shapes of the ranks below n (rank r: the r-th smallest key; the keys differ), found when first tried.
            void find_ranks(u32 n) {
                for(; ranks_found < n; ++ranks_found) {
                    I lowest_key = rank_key[0];
                    for(u32 s = 1; s < shape_count; ++s) { lowest_key = xsimd::min(lowest_key, rank_key[s]); }
                    order[ranks_found] = lowest_key & I(31);
                    for(u32 s = 0; s < shape_count; ++s) { rank_key[s] = xsimd::select(rank_key[s] == lowest_key, I(0x7FFFFFFF), rank_key[s]); }
                }
            }

            void rank() {
                if(!ranked) { rank_shapes(); }
            }

            // The rank slots by the error of their best candidate, best first, ties in rank order (bc6h.cpp's by_error,
            // whose stable sort puts the untried shapes, all no_error, after the tried ones): the first `count`.
            void by_error(u32 count, I* list) const {
                I position[slots];
                for(u32 r = 0; r < slots; ++r) { position[r] = I(0); }
                for(u32 a = 0; a < slots; ++a) {
                    for(u32 b = a + 1; b < slots; ++b) {
                        const MI before = to_mi(slot_best[a].error <= slot_best[b].error);
                        position[b] = position[b] + xsimd::select(before, I(1), I(0));
                        position[a] = position[a] + xsimd::select(before, I(0), I(1));
                    }
                }
                for(u32 k = 0; k < count; ++k) {
                    I at{0};
                    for(u32 r = 1; r < slots; ++r) { at = xsimd::select(position[r] == I(static_cast<i32>(k)), I(static_cast<i32>(r)), at); }
                    list[k] = at;
                }
            }

            // The principal lines of the shape of rank r, oriented (bc6h.cpp's lines_of).
            void lines_of(u32 r) {
                if(((have_lines >> r) & 1u) != 0) { return; }
                const I mask = S::lookup32(shape_table.mask, order[r]);
                Line l0 = principal_line(~mask & I(0xFFFF));
                Line l1 = principal_line(mask);
                orient0(l0);
                F at[3];
                anchor_values(order[r], at);
                orient(l1, at);
                slot_lines[r][0] = l0;
                slot_lines[r][1] = l1;
                have_lines |= 1u << r;
            }

            // ---- The encoder's steps (bc6h.cpp's Encoder), each for the lanes of `active` -----------------------

            // Modes of the shape of rank r on its principal lines: the ranked few, or all ten; each (shape, mode) once.
            void try_shape(u32 r, bool all_modes, u32 groups, bool mode10, const MI& active) {
                rank();
                if(r + 1 > slots_used) { slots_used = r + 1; }
                find_ranks(r + 1);
                lines_of(r);
                Quantizer<2> qz{*this, slot_lines[r][0], slot_lines[r][1]};
                if(all_modes) {
                    for(const u32 m : ladder2) {
                        const I bit_m{static_cast<i32>(1u << m)};
                        const MI need = active & ((tried[r] & bit_m) == I(0));
                        tried[r] = tried[r] | xsimd::select(active, bit_m, I(0));
                        if(!xsimd::any(need)) { continue; }
                        record2(evaluate<true>(qz.candidate(m, order[r]), mode_data(m)), need, r);
                    }
                    return;
                }
                const ModeList list = ranked2(qz, order[r], groups, mode10, active);
                for(u32 j = 0; j < 3; ++j) {
                    const I bit_m = S::pow2(list.mode[j]);
                    const MI need = list.has[j] & ((tried[r] & bit_m) == I(0));
                    tried[r] = tried[r] | xsimd::select(list.has[j], bit_m, I(0));
                    if(!xsimd::any(need)) { continue; }
                    record2(evaluate<true>(list.c[j], mode_data(list.mode[j])), need, r);
                }
            }

            // Least squares from the indices of the two-region s (rank slot per lane), in its mode, while that
            // improves it (bc6h.cpp's refine_from).
            void refine_from(Scored s, u32 passes, MI active, const I& slot) {
                for(u32 pass = 0; pass < passes; ++pass) {
                    active = active & to_mi((s.error != F(no_error)) & (s.error != F(0.0f)));
                    if(!xsimd::any(active)) { return; }
                    const ModeData d = mode_data(s.c.mode);
                    const I mask = S::lookup32(shape_table.mask, s.c.shape);
                    Line l0 = decoded_line(s.c, 0, d);
                    Line l1 = decoded_line(s.c, 1, d);
                    const MI any0 = least_squares(~mask & I(0xFFFF), s.index, true, l0);
                    const MI any1 = least_squares(mask, s.index, true, l1);
                    active = active & (any0 | any1);
                    if(!xsimd::any(active)) { return; }
                    orient0(l0);
                    F at[3];
                    anchor_values(s.c.shape, at);
                    orient(l1, at);
                    const Quantizer<2> qz{*this, l0, l1};
                    const Scored t = evaluate<true>(qz.candidate(s.c.mode, s.c.shape, d), d);
                    record2(t, active, slot);
                    active = active & to_mi(t.error < s.error);
                    take(active, t, s);
                }
            }

            // Least squares from the indices of the best one-region candidate, in the ranked mode of the new line (or
            // all four), while that improves it (bc6h.cpp's refine1).
            void refine1(u32 passes, bool all_modes, MI active) {
                for(u32 pass = 0; pass < passes; ++pass) {
                    const Scored start = best1;
                    active = active & to_mi((start.error != F(no_error)) & (start.error != F(0.0f)));
                    if(!xsimd::any(active)) { return; }
                    Line l = decoded_line(start.c, 0, mode_data(start.c.mode));
                    active = active & least_squares(I(0xFFFF), start.index, false, l);
                    if(!xsimd::any(active)) { return; }
                    orient0(l);
                    Quantizer<1> qz{*this, l};
                    if(all_modes) {
                        for(const u32 m : ladder1) { record1(evaluate<false>(qz.candidate(m, I(0)), mode_data(m)), active); }
                    } else {
                        const Pick pick = ranked1(qz, active);
                        record1(evaluate<false>(pick.c, mode_data(pick.mode)), active);
                    }
                    active = active & to_mi(best1.error < start.error);
                }
            }

            // One region on its principal line widened by each tweak of the mask, in every one-region mode.
            void try_tweaks1(u32 tweak_mask, const MI& active) {
                for(u32 t = 1; t < 8; ++t) {
                    if(((tweak_mask >> t) & 1u) == 0 || t == 4) { continue; }
                    Quantizer<1> qz{*this, widened(line1, t, 15)};
                    for(const u32 m : ladder1) { record1(evaluate<false>(qz.candidate(m, I(0)), mode_data(m)), active); }
                }
            }

            // The shape of each lane's rank slot on its principal lines widened by each tweak of the mask, in the modes
            // their ends allow (and mode 10); the best candidate of each tweak then gets least squares.
            void try_tweaks(const I& slot, u32 tweak_mask, const MI& active) {
                Line base[2] = {zero_line(), zero_line()};
                I shape{0};
                for(u32 r = 0; r < slots_used; ++r) {
                    const MI at = slot == I(static_cast<i32>(r));
                    take(at, slot_lines[r][0], base[0]);
                    take(at, slot_lines[r][1], base[1]);
                    shape = xsimd::select(at, order[r], shape);
                }
                for(u32 t = 1; t < 8; ++t) {
                    if(((tweak_mask >> t) & 1u) == 0 || t == 4) { continue; }
                    Quantizer<2> qz{*this, widened(base[0], t, 7), widened(base[1], t, 7)};
                    Scored local = none();
                    const ModeList list = ranked2(qz, shape, 2, true, active);
                    for(u32 j = 0; j < 3; ++j) {
                        if(!xsimd::any(list.has[j])) { continue; }
                        const Scored s = evaluate<true>(list.c[j], mode_data(list.mode[j]));
                        record2(s, list.has[j], slot);
                        take(list.has[j] & to_mi(s.error < local.error), s, local);
                    }
                    refine_from(local, tweak_refine, active, slot);
                }
            }

            // Least squares on the `count` best shapes.
            void refine_best(u32 count, u32 passes, MI active) {
                active = active & to_mi(best2.error != F(no_error));
                if(count == 0 || !xsimd::any(active)) { return; }
                if(count == 1) {
                    // The best shape's best candidate is best2.
                    const I slot = best2_slot;
                    refine_from(best2, passes, active, slot);
                    return;
                }
                I list[slots];
                by_error(count < slots ? count : slots, list);
                for(u32 r = 0; r < count && r < slots; ++r) {
                    const Scored s = slot_scored(list[r]);
                    active = active & to_mi(s.error != F(no_error));
                    if(!xsimd::any(active)) { break; }
                    refine_from(s, passes, active, list[r]);
                }
            }

            // The hill climb on the best one-region candidate and the `count` best shapes, a block at a time.
            void climb_best(u32 count, bool pairs, const MI& active) {
                SLOP_PROFILE(stage_climb);
                if(!xsimd::any(active)) { return; }
                count = count < slots ? count : slots;
                I list[slots];
                by_error(count, list);
                Scored1 b1[W];
                Scored1 b2[W];
                Scored1 shape_best[slots][W];
                i32 b2_slot[W];
                i32 list_of[slots][W];
                extract(best1, b1);
                extract(best2, b2);
                best2_slot.store_unaligned(b2_slot);
                for(u32 r = 0; r < count; ++r) {
                    extract(slot_scored(list[r]), shape_best[r]);
                    list[r].store_unaligned(list_of[r]);
                }
                alignas(64) i32 on[W];
                xsimd::select(active, I(1), I(0)).store_aligned(on);
                alignas(64) f32 values[W][3][16];
                for(u32 c = 0; c < 3; ++c) {
                    alignas(64) f32 t[W];
                    for(u32 i = 0; i < 16; ++i) {
                        x[c][i].store_aligned(t);
                        for(u32 l = 0; l < W; ++l) { values[l][c][i] = t[l]; }
                    }
                }
                for(u32 l = 0; l < lanes; ++l) {
                    if(on[l] == 0) { continue; }
                    Climber<Arch> climber{p, values[l], b1[l], b2[l], b2_slot[l], summits[l]};
                    const Scored1 start1 = b1[l];
                    climber.hill_climb(start1, pairs, nullptr, 0);
                    if(count == 0 || b2[l].error == no_error) { continue; }
                    for(u32 r = 0; r < count; ++r) {
                        if(shape_best[r][l].error == no_error) { break; }
                        const Scored1 start = shape_best[r][l];
                        climber.hill_climb(start, pairs, &shape_best[r][l], list_of[r][l]);
                    }
                }
                insert(b1, best1);
                insert(b2, best2);
                best2_slot = I::load_unaligned(b2_slot);
                for(u32 r = 0; r < count; ++r) {
                    Scored s = none();
                    insert(shape_best[r], s);
                    for(u32 k = 0; k < slots_used; ++k) { take(active & (list[r] == I(static_cast<i32>(k))), s, slot_best[k]); }
                }
            }

            // ---- Lanes <-> blocks ------------------------------------------------------------------------------

            void extract(const Scored& s, Scored1 (&out)[W]) const {
                alignas(64) i32 t[W];
                alignas(64) f32 e[W];
                s.c.mode.store_aligned(t);
                for(u32 l = 0; l < W; ++l) { out[l].c.mode = t[l]; }
                s.c.shape.store_aligned(t);
                for(u32 l = 0; l < W; ++l) { out[l].c.shape = t[l]; }
                for(u32 q = 0; q < 4; ++q) {
                    for(u32 ch = 0; ch < 3; ++ch) {
                        s.c.q[q][ch].store_aligned(t);
                        for(u32 l = 0; l < W; ++l) { out[l].c.q[q][ch] = t[l]; }
                    }
                }
                s.error.store_aligned(e);
                for(u32 l = 0; l < W; ++l) { out[l].error = e[l]; }
                for(u32 h = 0; h < 2; ++h) {
                    s.index[h].store_aligned(t);
                    for(u32 l = 0; l < W; ++l) {
                        for(u32 i = 0; i < 8; ++i) { out[l].index[(8 * h) + i] = static_cast<u8>((static_cast<u32>(t[l]) >> (4 * i)) & 15u); }
                    }
                }
            }

            void insert(const Scored1 (&in)[W], Scored& s) const {
                alignas(64) i32 t[W];
                alignas(64) f32 e[W];
                for(u32 l = 0; l < W; ++l) { t[l] = in[l].c.mode; }
                s.c.mode = I::load_aligned(t);
                for(u32 l = 0; l < W; ++l) { t[l] = in[l].c.shape; }
                s.c.shape = I::load_aligned(t);
                for(u32 q = 0; q < 4; ++q) {
                    for(u32 ch = 0; ch < 3; ++ch) {
                        for(u32 l = 0; l < W; ++l) { t[l] = in[l].c.q[q][ch]; }
                        s.c.q[q][ch] = I::load_aligned(t);
                    }
                }
                for(u32 l = 0; l < W; ++l) { e[l] = in[l].error; }
                s.error = F::load_aligned(e);
                for(u32 h = 0; h < 2; ++h) {
                    for(u32 l = 0; l < W; ++l) {
                        u32 packed = 0;
                        for(u32 i = 0; i < 8; ++i) { packed |= static_cast<u32>(in[l].index[(8 * h) + i]) << (4 * i); }
                        t[l] = static_cast<i32>(packed);
                    }
                    s.index[h] = I::load_aligned(t);
                }
            }

            // ---- Stages (bc6h.cpp's Encoder::stage_*): each marks the lanes whose block is finished (error 0) -------

            void realtime() {
                SLOP_PROFILE(stage_realtime);
                MI flat(true);
                for(u32 c = 0; c < 3; ++c) {
                    for(u32 i = 1; i < 16; ++i) { flat = flat & to_mi(x[c][i] == x[c][0]); }
                }
                const MI moving = ~flat;
                // A flat block: mode 14 reaches every value, both endpoints on it, every index 0.
                Cand c;
                const ModeData d14 = mode_data(13u);
                c.mode = I(13);
                c.shape = I(0);
                for(u32 ch = 0; ch < 3; ++ch) {
                    c.q[0][ch] = nearest_field(x[ch][0], d14);
                    c.q[1][ch] = c.q[0][ch];
                    c.q[2][ch] = I(0);
                    c.q[3][ch] = I(0);
                }
                I mode{13};
                Line l = zero_line();
                if(xsimd::any(moving)) {
                    l = principal_line(I(0xFFFF));
                    orient0(l);
                }
                Quantizer<1> qz{*this, l};
                if(xsimd::any(moving)) {
                    const Pick pick = ranked1(qz, moving);
                    tried1 = xsimd::select(moving, S::pow2(pick.mode), I(0));
                    take(moving, pick.c, c);
                    mode = xsimd::select(moving, pick.mode, mode);
                    take(moving, l, line1);  // flat blocks keep the zero line
                }
                record1(evaluate<false>(c, mode_data(mode)), MI(true));
                if(xsimd::any(moving)) {
                    refine1(1, false, moving);
                    const MI lost = moving & to_mi(best1.error == F(no_error));
                    if(xsimd::any(lost)) {
                        // Every candidate's anchor swap moved a delta out of reach: mode 11 has no deltas.
                        tried1 = tried1 | xsimd::select(lost, I(1 << 10), I(0));
                        record1(evaluate<false>(qz.candidate(10, I(0)), mode_data(10u)), lost);
                    }
                }
                done = to_mi(best1.error == F(0.0f));
            }

            [[nodiscard]] auto best_error() const -> F { return xsimd::select(best2.error < best1.error, best2.error, best1.error); }

            void fast(MI active) {
                SLOP_PROFILE(stage_fast);
                active = active & to_mi(best1.error > F(fast_gate * 48.0f));
                if(!xsimd::any(active)) { return; }
                rank();
                for(u32 r = 0; r < fast_shapes; ++r) { try_shape(r, false, 1, false, active); }
                const I slot = best2_slot;
                refine_from(best2, fast_passes, active & to_mi(best2.error < F(no_error)), slot);
                done = done | (active & to_mi(best_error() == F(0.0f)));
            }

            void balanced(const MI& active) {
                SLOP_PROFILE(stage_balanced);
                {
                    // One region: every mode on the principal line, then least squares into every mode.
                    Quantizer<1> qz{*this, line1};
                    for(const u32 m : ladder1) {
                        const I bit_m{static_cast<i32>(1u << m)};
                        const MI need = active & ((tried1 & bit_m) == I(0));
                        tried1 = tried1 | xsimd::select(active, bit_m, I(0));
                        if(!xsimd::any(need)) { continue; }
                        record1(evaluate<false>(qz.candidate(m, I(0)), mode_data(m)), need);
                    }
                    if(balanced_tweaks1 != 0) { try_tweaks1(balanced_tweaks1, active); }
                    refine1(balanced_passes, true, active);
                }
                const MI two = active & to_mi(best1.error > F(balanced_gate * 48.0f));
                if(xsimd::any(two)) {
                    rank();
                    for(u32 r = 0; r < balanced_shapes; ++r) { try_shape(r, false, 1, false, two); }
                    if(balanced_tweaks != 0) {
                        I list[slots];
                        by_error(balanced_tweak_shapes, list);
                        for(u32 r = 0; r < balanced_tweak_shapes; ++r) { try_tweaks(list[r], balanced_tweaks, two); }
                    }
                    refine_best(balanced_refine, balanced_passes, two);
                }
                done = done | (active & to_mi(best_error() == F(0.0f)));
            }

            void high(const MI& active) {
                {
                    SLOP_PROFILE(stage_high);
                    rank();
                    refine_best(high_refine, high_passes, active);
                }
                climb_best(high_climbs, high_pairs != 0, active);
                done = done | (active & to_mi(best_error() == F(0.0f)));
            }

            void production(const MI& active) {
                {
                    SLOP_PROFILE(stage_production);
                    for(u32 r = 0; r < production_shapes; ++r) { try_shape(r, r < production_full_shapes, 2, true, active); }
                    if(production_tweaks != 0) {
                        try_tweaks1(production_tweaks, active);
                        refine1(balanced_passes, true, active);
                        I list[slots];
                        by_error(production_tweak_shapes, list);
                        for(u32 r = 0; r < production_tweak_shapes; ++r) { try_tweaks(list[r], production_tweaks, active); }
                    }
                    refine_best(production_refine, production_passes, active);
                }
                climb_best(production_climbs, true, active);
            }

            // Every stage after Realtime up to the tier's, for the lanes not finished yet.
            void run_after_realtime(Tier tier) {
                fast(~done);
                if(tier < Tier::Balanced || xsimd::all(done)) { return; }
                balanced(~done);
                if(tier < Tier::High || xsimd::all(done)) { return; }
                high(~done);
                if(tier < Tier::Production || xsimd::all(done)) { return; }
                production(~done);
            }

            // ---- State and store -------------------------------------------------------------------------------

            void save(State& s) const {
                alignas(64) i32 t[W];
                alignas(64) f32 e[W];
                const auto put = [&](i32* field, const I& v) {
                    v.store_aligned(t);
                    for(u32 l = 0; l < lanes; ++l) { field[id[l]] = t[l]; }
                };
                const auto put_f = [&](f32* field, const F& v) {
                    v.store_aligned(e);
                    for(u32 l = 0; l < lanes; ++l) { field[id[l]] = e[l]; }
                };
                put(s.mode, best1.c.mode);
                for(u32 q = 0; q < 2; ++q) {
                    for(u32 ch = 0; ch < 3; ++ch) { put(s.q[q][ch], best1.c.q[q][ch]); }
                }
                put_f(s.error, best1.error);
                put(s.index[0], best1.index[0]);
                put(s.index[1], best1.index[1]);
                for(u32 ch = 0; ch < 3; ++ch) {
                    put_f(s.line1[0][ch], line1.a[ch]);
                    put_f(s.line1[1][ch], line1.b[ch]);
                }
                put(s.tried1, tried1);
            }

            void restore(const State& s) {
                alignas(64) i32 t[W];
                alignas(64) f32 e[W];
                const auto get = [&](const i32* field) {
                    for(u32 l = 0; l < W; ++l) { t[l] = field[id[l]]; }
                    return I::load_aligned(t);
                };
                const auto get_f = [&](const f32* field) {
                    for(u32 l = 0; l < W; ++l) { e[l] = field[id[l]]; }
                    return F::load_aligned(e);
                };
                best1.c.mode = get(s.mode);
                best1.c.shape = I(0);
                for(u32 q = 0; q < 2; ++q) {
                    for(u32 ch = 0; ch < 3; ++ch) {
                        best1.c.q[q][ch] = get(s.q[q][ch]);
                        best1.c.q[q + 2][ch] = I(0);
                    }
                }
                best1.error = get_f(s.error);
                best1.index[0] = get(s.index[0]);
                best1.index[1] = get(s.index[1]);
                for(u32 ch = 0; ch < 3; ++ch) {
                    line1.a[ch] = get_f(s.line1[0][ch]);
                    line1.b[ch] = get_f(s.line1[1][ch]);
                }
                tried1 = get(s.tried1);
                done = to_mi(best1.error == F(0.0f));
            }

            // Writes each live lane's best candidate to out + 16 * block.
            void store(u8* out) const {
                SLOP_PROFILE(stage_store);
                Scored best = best1;
                take(to_mi(best2.error < best1.error), best2, best);
                Scored1 b[W];
                extract(best, b);
                for(u32 l = 0; l < lanes; ++l) { write_raw(static_cast<u32>(b[l].c.mode), static_cast<u32>(b[l].c.shape), b[l].c.q, b[l].index, out + (static_cast<std::size_t>(id[l]) * 16)); }
            }
        };

        // A block that left after Realtime, from the chunk's State.
        inline void store_one(const State& s, u32 b, u8* out) {
            i32 q[4][3] = {};
            u8 index[16] = {};
            for(u32 e = 0; e < 2; ++e) {
                for(u32 ch = 0; ch < 3; ++ch) { q[e][ch] = s.q[e][ch][b]; }
            }
            for(u32 i = 0; i < 16; ++i) { index[i] = static_cast<u8>((static_cast<u32>(s.index[i >> 3][b]) >> (4 * (i & 7u))) & 15u); }
            write_raw(static_cast<u32>(s.mode[b]), 0, q, index, out + (static_cast<std::size_t>(b) * 16));
        }

        // The n blocks in the order the passes pack them into lanes: by the widest span of a channel's values, in three
        // classes (at most 1023, 2047, more), so that the lanes of a vector tend to qualify together for the exact
        // integer error (within_2047). The bytes do not depend on the order.
        template<class Arch>
        void order_by_span(const u16* halves, u32 n, bool is_signed, u32 (&ids)[chunk]) {
            using S = Simd<Arch>;
            using I = typename S::I;
            constexpr u32 W = S::W;
            u8 cls[chunk];
            for(u32 g = 0; g < n; g += W) {
                u32 at[W];
                for(u32 l = 0; l < W; ++l) { at[l] = g + l < n ? g + l : n - 1; }
                I v[48];
                S::load_blocks(halves, at, is_signed, v);
                I span(0);
                for(u32 c = 0; c < 3; ++c) {
                    I lo = v[c];
                    I hi = lo;
                    for(u32 i = 1; i < 16; ++i) {
                        lo = xsimd::min(lo, v[(i * 3) + c]);
                        hi = xsimd::max(hi, v[(i * 3) + c]);
                    }
                    span = xsimd::max(span, hi - lo);
                }
                const I k = xsimd::select(span <= I(1023), I(0), xsimd::select(span <= I(2047), I(1), I(2)));
                alignas(64) i32 t[W];
                k.store_aligned(t);
                for(u32 l = 0; l < W && g + l < n; ++l) { cls[g + l] = static_cast<u8>(t[l]); }
            }
            u32 count = 0;
            for(u32 k = 0; k < 3; ++k) {
                for(u32 b = 0; b < n; ++b) {
                    if(cls[b] == k) { ids[count++] = b; }
                }
            }
        }

        // One chunk of n <= chunk blocks: block b is halves[48 b ..] and goes to out + 16 b.
        template<class Arch>
        void encode_chunk(const u16* halves, u32 n, const KernelParams& params, u8* out, State& state) {
            using Lanes = Group<Arch>;
            constexpr u32 W = Lanes::W;
            u32 ids[chunk];
            if(Lanes::has_madd && !params.weighted) {
                order_by_span<Arch>(halves, n, params.is_signed, ids);
            } else {
                for(u32 b = 0; b < n; ++b) { ids[b] = b; }
            }
            const auto lanes_at = [](u32 count, u32 g) { return count - g < W ? count - g : W; };
            // Realtime, every block.
            for(u32 g = 0; g < n; g += W) {
                Lanes lanes{params, halves, ids + g, lanes_at(n, g)};
                lanes.realtime();
                if(params.tier == Tier::Realtime) {
                    lanes.store(out);
                } else {
                    lanes.save(state);
                }
            }
            if(params.tier == Tier::Realtime) { return; }
            // The blocks that go on, packed into the lanes: at Fast, those above Fast's gate; from Balanced on, those not
            // finished. The others store what Realtime found.
            u32 count = 0;
            for(u32 g = 0; g < n; ++g) {
                const u32 b = ids[g];  // in the order of Realtime's pass (count <= g)
                const bool more = params.tier == Tier::Fast ? state.error[b] > fast_gate * 48.0f : state.error[b] != 0.0f;
                if(more) {
                    ids[count++] = b;
                } else {
                    store_one(state, b, out);
                }
            }
            for(u32 g = 0; g < count; g += W) {
                Lanes lanes{params, halves, ids + g, lanes_at(count, g)};
                lanes.restore(state);
                lanes.run_after_realtime(params.tier);
                lanes.store(out);
            }
        }

        template<class Arch>
        void encode_blocks_on(const u16* halves, u32 count, const KernelParams& params, u8* out) {
            State state;
            for(u32 base = 0; base < count; base += chunk) {
                const u32 n = count - base < chunk ? count - base : chunk;
                encode_chunk<Arch>(halves + (static_cast<std::size_t>(base) * 48), n, params, out + (static_cast<std::size_t>(base) * 16), state);
            }
        }
    }
}

#undef SLOP_PROFILE
