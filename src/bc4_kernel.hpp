#pragma once

// The single-channel encoder of BC4, both halves of BC5 and BC3's alpha on SIMD vectors (the tiers are in bc4.hpp).
//
// This header is compiled once per instruction set (src/bc4_kernel_<isa>.cpp, each with its own compiler flags), and
// src/bc4.cpp runs the widest kernel the CPU supports; src/kernel_prelude.hpp has the rules that make that safe (the
// same bytes everywhere, no shared code compiled for the wrong CPU).
//
// Every candidate endpoint pair is judged by its exact decoded error: the decoder's palette (the D3D weights, integers
// only), then each pixel's squared distance to its nearest entry. The stages only propose pairs. A pair replaces the
// best one only when its error is strictly lower (ties keep the earlier pair), and a tier runs the stages of every tier
// below it and then its own, so a block's error never rises from one tier to the next. Everything is integer arithmetic
// except one f32 division per least-squares endpoint, which is exact (IEEE) in every instruction set.
//
// The work comes in passes over chunks of up to 256 blocks (encode_chunk; BC5's two channels in the same pass):
//   - The front: Realtime and Fast, one block per lane of i32 vectors (ChannelKernel). pshufb takes a block's channel
//     bytes straight to SWAR pairs, pixel i in the low and pixel i + 8 in the high half of a lane: a palette entry is
//     one 16-bit multiply-add (madd16). The errors run on bytes, four pixels per lane: |x - p| by two saturating
//     subtracts, the squares by pmaddubsw and pmaddwd (vpdpbusd with VNNI), exact while every distance is below 128,
//     as nearly always; otherwise the 16-bit judge (error16) runs.
//   - The search: Balanced, High and Production, for the blocks whose error is not 0 yet. Its regions run one block at
//     a time (Search): rows of pairs with the same span d, the base endpoints in vector lanes, and each pixel's error
//     along a row is one row of the span tables (bc4.hpp) read at an offset. While a mode's best error is above 255 a
//     row runs on the 16-bit table, then on the 8-bit one (entries capped at 255), 16 lanes to a 128-bit vector,
//     where saturating byte sums are exact below the best. A region queues its rows' chunks, sums them four at a
//     time in one pass over the pixels and judges them in order; rows that miss the pixels at the range's ends by
//     too much are skipped (misses). Balanced's least squares then run on those blocks packed into the lanes, as
//     Fast's do (one block's least squares are a chain of dependent steps). From High on, a block runs every stage in
//     one go instead, its least squares too (the indices with the 16 pixels in vector lanes), as its stages read
//     nearby rows of the span tables, which then stay in the cache. The least-squares and hill climb candidates of
//     one block are evaluated together, one per lane, then judged in order. The AVX-512 kernels run the AVX2 kernel's
//     per-block search: its rows and candidate sets are short, and a 512-bit vector only half used costs as much as
//     a full one.
//   - The store: the winner's indices, one block per lane again (BC5: both channels' blocks together).
// BC2's explicit alpha has a kernel here too (encode_bc2_alpha_blocks_on), one block at a time on 128-bit vectors.
// A block's state between passes is its State entry. A lane does exactly what a block-at-a-time encoder does for its
// block, in the same order, and nothing crosses lanes except loop bounds and early exits, so a block's bytes depend on
// neither the vector width nor the other blocks.

#include "kernel_prelude.hpp"

#include "bc4.hpp"

namespace slop::detail::bc4 {
    namespace {
        // SLOP_PROFILE(stage): adds the cycles to the end of the enclosing scope to profile_cycles[stage] (bc4.hpp).
#define SLOP_PROFILE(stage) SLOP_KERNEL_PROFILE_SCOPE(profile_cycles[stage])

        // ---- Tuning ------------------------------------------------------------------------------------------------

        // A search region around a range [l, h] of the block's values, as rows of spans d and base endpoints. In
        // quarters of the palette step (the span / 7 in the 8-value mode, / 5 in the 6-value mode), each plus `margin`
        // values: either endpoint may move inside the range by up to `inset` (leaving the outermost values to the
        // nearest entry) and outside it by up to `outset`, and both together outside by up to `extend` (the span grows
        // by at most that). In the 6-value mode, up to `trim` of the smallest or largest inner values may also go to the
        // fixed 0 / max entries.
        struct Region {
            i32 inset = 0;
            i32 outset = 0;
            i32 extend = 0;
            i32 margin = 0;
            u32 trim = 0;
        };

        // An outset that never binds (more quarter steps than any span has).
        constexpr i32 any = 1000;

        // The regions of Balanced, High and Production (stages 0, 1, 2), each per mode: the 8-value mode, then the
        // 6-value mode for blocks with a 0 or max value, then for the other blocks (where it seldom wins, so Balanced
        // tries only their range). Tuned on the real masks and normal maps against the exhaustive optimum: the
        // image-mean PSNR gaps are about 0.026 / 0.017 dB (masks / normals) at Balanced, 0.009 / 0.007 at High and
        // 0.0017 / 0.0011 at Production.
        constexpr Region regions[3][3] = {
            {{.inset = 4, .outset = any, .extend = 5, .margin = 1}, {.inset = 6, .outset = any, .extend = 8, .margin = 1, .trim = 1}, {}},
            {{.inset = 4, .outset = any, .extend = 12, .margin = 2}, {.inset = 6, .outset = any, .extend = 12, .margin = 2, .trim = 2},
                {.inset = 2, .outset = 2, .extend = 4, .margin = 1, .trim = 1}},
            {{.inset = 6, .outset = 6, .extend = 24, .margin = 3}, {.inset = 6, .outset = 6, .extend = 24, .margin = 3, .trim = 2},
                {.inset = 6, .outset = any, .extend = 12, .margin = 3, .trim = 2}},
        };
        [[nodiscard]] constexpr auto region_of(u32 stage, bool eight, bool extreme) -> const Region& { return regions[stage][eight ? 0 : (extreme ? 1 : 2)]; }

        constexpr u32 refine_passes = 2;
        constexpr u32 hill_climb_steps = 64;

        // D3D interpolation weights (out of 65536) of the 8-value and 6-value modes, as bcdec's precise path uses.
        constexpr u32 w6[6] = {9363, 18724, 28086, 37450, 46812, 56173};
        constexpr u32 w4[4] = {13107, 26215, 39321, 52429};

        // The error of no pair yet (above every real error, below 2^31: compares the same as i32 and u32).
        constexpr u32 none = 0x7FFFFFFFu;

        constexpr i32 lane_index[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

        // Realtime's inset, (s + 12) / 24 for a span s in 0..255, as a multiply and a shift.
        constexpr i32 inset_multiplier = 2731;
        static_assert([] {
            for(i32 n = 0; n <= 267; ++n) {
                if(((n * inset_multiplier) >> 16) != n / 24) { return false; }
            }
            return true;
        }());

        // The index of the lowest set bit of x != 0.
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto lowest_bit(u64 x) -> u32 {
#if defined(__GNUC__) || defined(__clang__)
            return static_cast<u32>(__builtin_ctzll(x));
#else
            unsigned long index = 0;
            _BitScanForward64(&index, x);
            return static_cast<u32>(index);
#endif
        }

        [[nodiscard]] constexpr auto min_of(u32 a, u32 b) -> u32 { return b < a ? b : a; }
        [[nodiscard]] constexpr auto max_of(u32 a, u32 b) -> u32 { return a < b ? b : a; }
        [[nodiscard]] constexpr auto min_i(i32 a, i32 b) -> i32 { return b < a ? b : a; }
        [[nodiscard]] constexpr auto max_i(i32 a, i32 b) -> i32 { return a < b ? b : a; }

        // The first entry of a span table row (bc4.hpp: span_row_of, which kernel code does not call).
        [[nodiscard]] constexpr auto row_of(bool eight, u32 d) -> u32 { return ((eight ? 256u : 0u) + d) * span_row; }
        static_assert(row_of(true, 7) == span_row_of(true, 7) && row_of(false, 200) == span_row_of(false, 200));

        using State = ChunkState;

        // The encoder's value of channel `shift / 8` of an RGBA8 word: the byte (UNORM), or v + 127 with -128 read as
        // -127 (SNORM: v + 128 is the byte with its top bit flipped).
        [[nodiscard]] constexpr auto value_of(u32 word, u32 shift, bool snorm) -> u8 {
            const u32 b = (word >> shift) & 0xFFu;
            return static_cast<u8>(snorm ? max_of(b ^ 0x80u, 1) - 1 : b);
        }

        // ---- 16-bit multiply-add (xsimd does not wrap it) ----------------------------------------------------------
        template<class Arch>
        struct Madd {
            using I = xsimd::batch<i32, Arch>;
            static constexpr bool zmm = std::is_base_of_v<xsimd::avx512bw, Arch>;
            static constexpr bool ymm = std::is_base_of_v<xsimd::avx2, Arch>;
            static constexpr bool xmm = std::is_base_of_v<xsimd::sse2, Arch>;
            static constexpr bool vnni = std::is_base_of_v<xsimd::avx512vnni<xsimd::avx512bw>, Arch>;
            static constexpr bool vnni256 = std::is_base_of_v<xsimd::avxvnni, Arch>;  // AVX-VNNI (VEX), on AVX2
#if defined(__aarch64__) || defined(_M_ARM64)
            static constexpr bool neon64 = std::is_base_of_v<xsimd::neon64, Arch>;
#else
            static constexpr bool neon64 = false;
#endif

            // a.lo * b.lo + a.hi * b.hi in every lane, the halves as signed 16-bit integers (pmaddwd). The x86
            // intrinsics are compiled only where xsimd has the instruction set (so not off x86-64).
            [[nodiscard]] static auto madd16(const I& a, const I& b) -> I {
                if constexpr(zmm) {
#if XSIMD_WITH_AVX512BW
                    return I(_mm512_madd_epi16(a, b));
#endif
                } else if constexpr(ymm) {
#if XSIMD_WITH_AVX2
                    return I(_mm256_madd_epi16(a, b));
#endif
                } else if constexpr(xmm) {
#if XSIMD_WITH_SSE2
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
            // acc + madd16(a, b): one vpdpwssd with AVX-512 VNNI or AVX-VNNI.
            [[nodiscard]] static auto madd16_add(const I& acc, const I& a, const I& b) -> I {
                if constexpr(vnni) {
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

            // ---- Bytes, 4 per i32 lane ----
            // The byte judge runs where it takes fewer instructions than the 16-bit one: x86 (|x - p| in 3 byte
            // operations, the squares by pmaddubsw or vpdpbusd) and NEON (vabd).
            static constexpr bool bytes = zmm || ymm || xmm || neon64;
            using B8 = xsimd::batch<u8, Arch>;
            [[nodiscard]] static auto u8s(const I& v) -> B8 { return xsimd::bitwise_cast<u8>(v); }
            [[nodiscard]] static auto i32s(const B8& v) -> I { return xsimd::bitwise_cast<i32>(v); }
            // |a - b| per byte.
            [[nodiscard]] static auto absdiff8(const B8& a, const B8& b) -> B8 {
#if defined(__aarch64__) || defined(_M_ARM64)
                if constexpr(neon64) { return B8(vabdq_u8(a, b)); }
#endif
                return xsimd::ssub(a, b) | xsimd::ssub(b, a);
            }
            // The low byte of each lane (a value of at most 255) in all 4 bytes: pshufb on x86.
            [[nodiscard]] static auto spread8(const I& v) -> B8 {
                if constexpr(zmm) {
#if XSIMD_WITH_AVX512BW
                    return B8(_mm512_shuffle_epi8(v, _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0x04040404, 0x08080808, 0x0C0C0C0C))));
#endif
                } else if constexpr(ymm) {
#if XSIMD_WITH_AVX2
                    return B8(_mm256_shuffle_epi8(v, _mm256_setr_epi32(0, 0x04040404, 0x08080808, 0x0C0C0C0C, 0, 0x04040404, 0x08080808, 0x0C0C0C0C)));
#endif
                } else if constexpr(xmm) {
#if XSIMD_WITH_SSSE3
                    return B8(_mm_shuffle_epi8(v, _mm_setr_epi32(0, 0x04040404, 0x08080808, 0x0C0C0C0C)));
#endif
                } else {
                    return u8s(v * I(0x01010101));
                }
            }
            // Whether every byte is below 128 (the squares by pmaddubsw / vpdpbusd need it; NEON's and the plain
            // squares are exact for every byte).
            [[nodiscard]] static auto all_below_128([[maybe_unused]] const B8& v) -> bool {
                if constexpr(zmm) {
#if XSIMD_WITH_AVX512BW
                    return _mm512_movepi8_mask(v) == 0;
#endif
                } else if constexpr(ymm) {
#if XSIMD_WITH_AVX2
                    return _mm256_movemask_epi8(v) == 0;
#endif
                } else if constexpr(xmm) {
#if XSIMD_WITH_SSE2
                    return _mm_movemask_epi8(v) == 0;
#endif
                } else {
                    return true;
                }
            }
            // acc + the sum of the squares of each lane's 4 bytes (x86: every byte below 128).
            [[nodiscard]] static auto square8_add(const I& acc, const B8& m) -> I {
                if constexpr(vnni) {
#if XSIMD_WITH_AVX512VNNI_AVX512BW
                    return I(_mm512_dpbusd_epi32(acc, m, m));
#endif
                } else if constexpr(vnni256) {
#if XSIMD_WITH_AVXVNNI
                    return I(_mm256_dpbusd_avx_epi32(acc, m, m));
#endif
                } else if constexpr(zmm) {
#if XSIMD_WITH_AVX512BW
                    return acc + I(_mm512_madd_epi16(_mm512_maddubs_epi16(m, m), _mm512_set1_epi16(1)));
#endif
                } else if constexpr(ymm) {
#if XSIMD_WITH_AVX2
                    return acc + I(_mm256_madd_epi16(_mm256_maddubs_epi16(m, m), _mm256_set1_epi16(1)));
#endif
                } else if constexpr(xmm) {
#if XSIMD_WITH_SSSE3
                    return acc + I(_mm_madd_epi16(_mm_maddubs_epi16(m, m), _mm_set1_epi16(1)));
#endif
                } else {
#if defined(__aarch64__) || defined(_M_ARM64)
                    if constexpr(neon64) {
                        const uint8x16_t b = m;
                        const uint32x4_t lo = vpaddlq_u16(vmull_u8(vget_low_u8(b), vget_low_u8(b)));
                        const uint32x4_t hi = vpaddlq_u16(vmull_high_u8(b, b));
                        return acc + I(vreinterpretq_s32_u32(vpaddq_u32(lo, hi)));
                    }
#endif
                    const I v = i32s(m);
                    I sum = acc;
                    for(i32 k = 0; k < 4; ++k) {
                        const I b = (v >> (8 * k)) & I(0xFF);
                        sum = sum + b * b;
                    }
                    return sum;
                }
            }
        };

        // ---- BC2's alpha ------------------------------------------------------------------------------------------
        // A pixel's 4-bit alpha: the nearest multiple of 17 to its alpha a, (a + 8) / 17 (ties cannot occur, 17 is
        // odd), as in encode_bc2_alpha. The kernels divide by a multiply and a shift, (a + 8) 241 >> 12, the same for
        // every alpha byte.
        [[nodiscard]] constexpr auto bc2_alpha_of(u32 a) -> u32 { return (a + 8) / 17; }
        constexpr u16 bc2_scale = 241;
        static_assert([] {
            for(u32 a = 0; a < 256; ++a) {
                if((((a + 8) * bc2_scale) >> 12) != bc2_alpha_of(a) || (a + 8) * bc2_scale > 0xFFFF) { return false; }
            }
            return true;
        }());

        // ---- 16 bytes (xsimd's u8 batches are wider than that on AVX2 and AVX-512) --------------------------------
        // A 128-bit register of 16 u8 lanes on x86-64 (SSE4.1 and up, any kernel there) and NEON, plain bytes
        // otherwise. The intrinsics are compiled with the file's own instruction set (VEX or EVEX encoded from AVX2
        // on), and they are no functions of a shared type.
        template<class Arch>
        struct Bytes {
#if XSIMD_WITH_SSE4_1
            using V = __m128i;
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto load(const u8* p) -> V { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto splat(u32 x) -> V { return _mm_set1_epi8(static_cast<char>(x)); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto adds(V a, V b) -> V { return _mm_adds_epu8(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto subs(V a, V b) -> V { return _mm_subs_epu8(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto min(V a, V b) -> V { return _mm_min_epu8(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto either(V a, V b) -> V { return _mm_or_si128(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto any(V a) -> bool { return _mm_testz_si128(a, a) == 0; }
            // The least lane and the first lane holding it (phminposuw on the lanes' pairwise minima for the value).
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto first_least(V a, u32& least) -> u32 {
                least = least_of(a);
                return lowest_bit(static_cast<u64>(static_cast<u32>(_mm_movemask_epi8(_mm_cmpeq_epi8(a, splat(least))))));
            }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto least_of(V a) -> u32 {
                const __m128i pairs = _mm_min_epu16(_mm_cvtepu8_epi16(a), _mm_unpackhi_epi8(a, _mm_setzero_si128()));
                return static_cast<u32>(_mm_cvtsi128_si32(_mm_minpos_epu16(pairs))) & 0xFFu;
            }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto most_of(V a) -> u32 { return 255 - least_of(_mm_xor_si128(a, _mm_set1_epi8(-1))); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto equal(V a, V b) -> V { return _mm_cmpeq_epi8(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto but(V a, V m) -> V { return _mm_andnot_si128(m, a); }  // a & ~m
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto all(V m) -> bool { return _mm_movemask_epi8(m) == 0xFFFF; }
            // The lanes set in a mask (0 or 0xFF per lane).
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto count(V m) -> u32 {
                const __m128i sums = _mm_sad_epu8(_mm_and_si128(m, _mm_set1_epi8(1)), _mm_setzero_si128());
                return static_cast<u32>(_mm_cvtsi128_si32(sums) + _mm_extract_epi16(sums, 4));
            }
            SLOP_KERNEL_FORCE_INLINE static void store(V a, u8* p) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a); }
            // BC2's alpha block of 16 alpha bytes (bc2_alpha_of): (a + 8) 241 >> 12 as (a + 8) (241 << 4) >> 16
            // (pmulhuw), the nibble pairs by pmaddubsw with (1, 16), packed to bytes.
            SLOP_KERNEL_FORCE_INLINE static void bc2_alpha(V a, u8* out8) {
                const __m128i eight = _mm_set1_epi16(8);
                const __m128i scale = _mm_set1_epi16(static_cast<short>(bc2_scale << 4));
                const __m128i q0 = _mm_mulhi_epu16(_mm_add_epi16(_mm_cvtepu8_epi16(a), eight), scale);
                const __m128i q1 = _mm_mulhi_epu16(_mm_add_epi16(_mm_unpackhi_epi8(a, _mm_setzero_si128()), eight), scale);
                const __m128i pairs = _mm_maddubs_epi16(_mm_packus_epi16(q0, q1), _mm_set1_epi16(0x1001));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(out8), _mm_packus_epi16(pairs, pairs));
            }
            // The values of channel `channel` of a block's 16 RGBA8 words (value_of): the byte of each word, by pshufb.
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto channel_of(const u32* pixel16, u32 channel, bool snorm) -> V {
                // Bytes channel, channel + 4, ... of 4 words to the lowest 4 bytes (the other indices have the top bit).
                const __m128i pick = _mm_add_epi8(_mm_setr_epi8(0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128), splat(channel));
                const auto* p = reinterpret_cast<const __m128i*>(pixel16);
                const __m128i a = _mm_shuffle_epi8(_mm_loadu_si128(p), pick);
                const __m128i b = _mm_shuffle_epi8(_mm_loadu_si128(p + 1), pick);
                const __m128i c = _mm_shuffle_epi8(_mm_loadu_si128(p + 2), pick);
                const __m128i d = _mm_shuffle_epi8(_mm_loadu_si128(p + 3), pick);
                V v = _mm_unpacklo_epi64(_mm_unpacklo_epi32(a, b), _mm_unpacklo_epi32(c, d));
                if(snorm) { v = _mm_sub_epi8(_mm_max_epu8(_mm_xor_si128(v, splat(0x80)), splat(1)), splat(1)); }
                return v;
            }
            // a_i^2 as 16 u16, and the 8 SWAR pairs a_n | a_{n + 8} << 16.
            SLOP_KERNEL_FORCE_INLINE static void squares(V a, u16* out) {
                const __m128i lo = _mm_cvtepu8_epi16(a);
                const __m128i hi = _mm_unpackhi_epi8(a, _mm_setzero_si128());
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_mullo_epi16(lo, lo));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 8), _mm_mullo_epi16(hi, hi));
            }
            SLOP_KERNEL_FORCE_INLINE static void pairs(V a, u32* out) {
                const __m128i lo = _mm_cvtepu8_epi16(a);
                const __m128i hi = _mm_unpackhi_epi8(a, _mm_setzero_si128());
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_unpacklo_epi16(lo, hi));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 4), _mm_unpackhi_epi16(lo, hi));
            }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto sum_squares(V a) -> u32 {
                const __m128i lo = _mm_cvtepu8_epi16(a);
                const __m128i hi = _mm_unpackhi_epi8(a, _mm_setzero_si128());
                __m128i s = _mm_add_epi32(_mm_madd_epi16(lo, lo), _mm_madd_epi16(hi, hi));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
                return static_cast<u32>(_mm_cvtsi128_si32(s));
            }
            // 255 - a_i, widened.
            SLOP_KERNEL_FORCE_INLINE static void offsets(V a, std::ptrdiff_t* out) {
                static_assert(sizeof(std::ptrdiff_t) == 8);
                const __m128i n = _mm_xor_si128(a, _mm_set1_epi8(-1));
    #if XSIMD_WITH_AVX2
                auto* o = reinterpret_cast<__m256i*>(out);
                _mm256_storeu_si256(o, _mm256_cvtepu8_epi64(n));
                _mm256_storeu_si256(o + 1, _mm256_cvtepu8_epi64(_mm_srli_si128(n, 4)));
                _mm256_storeu_si256(o + 2, _mm256_cvtepu8_epi64(_mm_srli_si128(n, 8)));
                _mm256_storeu_si256(o + 3, _mm256_cvtepu8_epi64(_mm_srli_si128(n, 12)));
    #else
                auto* o = reinterpret_cast<__m128i*>(out);
                _mm_storeu_si128(o, _mm_cvtepu8_epi64(n));
                _mm_storeu_si128(o + 1, _mm_cvtepu8_epi64(_mm_srli_si128(n, 2)));
                _mm_storeu_si128(o + 2, _mm_cvtepu8_epi64(_mm_srli_si128(n, 4)));
                _mm_storeu_si128(o + 3, _mm_cvtepu8_epi64(_mm_srli_si128(n, 6)));
                _mm_storeu_si128(o + 4, _mm_cvtepu8_epi64(_mm_srli_si128(n, 8)));
                _mm_storeu_si128(o + 5, _mm_cvtepu8_epi64(_mm_srli_si128(n, 10)));
                _mm_storeu_si128(o + 6, _mm_cvtepu8_epi64(_mm_srli_si128(n, 12)));
                _mm_storeu_si128(o + 7, _mm_cvtepu8_epi64(_mm_srli_si128(n, 14)));
    #endif
            }
#elif defined(__aarch64__) || defined(_M_ARM64)
            using V = uint8x16_t;
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto load(const u8* p) -> V { return vld1q_u8(p); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto splat(u32 x) -> V { return vdupq_n_u8(static_cast<u8>(x)); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto adds(V a, V b) -> V { return vqaddq_u8(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto subs(V a, V b) -> V { return vqsubq_u8(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto min(V a, V b) -> V { return vminq_u8(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto either(V a, V b) -> V { return vorrq_u8(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto any(V a) -> bool { return vmaxvq_u8(a) != 0; }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto first_least(V a, u32& least) -> u32 {
                least = vminvq_u8(a);
                // 4 bits per lane (the usual narrowing shift), so the first lane is the lowest set bit / 4.
                const uint8x8_t bits = vshrn_n_u16(vreinterpretq_u16_u8(vceqq_u8(a, splat(least))), 4);
                return lowest_bit(vget_lane_u64(vreinterpret_u64_u8(bits), 0)) / 4;
            }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto least_of(V a) -> u32 { return vminvq_u8(a); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto most_of(V a) -> u32 { return vmaxvq_u8(a); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto equal(V a, V b) -> V { return vceqq_u8(a, b); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto but(V a, V m) -> V { return vbicq_u8(a, m); }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto all(V m) -> bool { return vminvq_u8(m) == 0xFF; }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto count(V m) -> u32 { return vaddvq_u8(vandq_u8(m, vdupq_n_u8(1))); }
            SLOP_KERNEL_FORCE_INLINE static void store(V a, u8* p) { vst1q_u8(p, a); }
            // BC2's alpha block of 16 alpha bytes (bc2_alpha_of): (a + 8) 241 >> 12, then each odd pixel's nibble
            // shifted in above the even one's.
            SLOP_KERNEL_FORCE_INLINE static void bc2_alpha(V a, u8* out8) {
                const uint16x8_t lo = vshrq_n_u16(vmulq_n_u16(vaddl_u8(vget_low_u8(a), vdup_n_u8(8)), bc2_scale), 12);
                const uint16x8_t hi = vshrq_n_u16(vmulq_n_u16(vaddl_high_u8(a, vdupq_n_u8(8)), bc2_scale), 12);
                vst1_u8(out8, vmovn_u16(vsliq_n_u16(vuzp1q_u16(lo, hi), vuzp2q_u16(lo, hi), 4)));
            }
            // vld4q_u8 splits the 16 words into their 4 bytes.
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto channel_of(const u32* pixel16, u32 channel, bool snorm) -> V {
                const uint8x16x4_t q = vld4q_u8(reinterpret_cast<const u8*>(pixel16));
                V v = channel == 0 ? q.val[0] : (channel == 1 ? q.val[1] : (channel == 2 ? q.val[2] : q.val[3]));
                if(snorm) { v = vsubq_u8(vmaxq_u8(veorq_u8(v, splat(0x80)), splat(1)), splat(1)); }
                return v;
            }
            SLOP_KERNEL_FORCE_INLINE static void squares(V a, u16* out) {
                vst1q_u16(out, vmull_u8(vget_low_u8(a), vget_low_u8(a)));
                vst1q_u16(out + 8, vmull_high_u8(a, a));
            }
            SLOP_KERNEL_FORCE_INLINE static void pairs(V a, u32* out) {
                const uint16x8_t lo = vmovl_u8(vget_low_u8(a));
                const uint16x8_t hi = vmovl_high_u8(a);
                vst1q_u32(out, vreinterpretq_u32_u16(vzip1q_u16(lo, hi)));
                vst1q_u32(out + 4, vreinterpretq_u32_u16(vzip2q_u16(lo, hi)));
            }
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto sum_squares(V a) -> u32 {
                return vaddvq_u32(vaddq_u32(vpaddlq_u16(vmull_u8(vget_low_u8(a), vget_low_u8(a))), vpaddlq_u16(vmull_high_u8(a, a))));
            }
            SLOP_KERNEL_FORCE_INLINE static void offsets(V a, std::ptrdiff_t* out) {
                alignas(16) u8 b[16];
                vst1q_u8(b, a);
                for(u32 i = 0; i < 16; ++i) { out[i] = 255 - static_cast<std::ptrdiff_t>(b[i]); }
            }
#else
            struct V {
                u8 b[16];
            };
            [[nodiscard]] static auto load(const u8* p) -> V {
                V v;
                std::memcpy(v.b, p, 16);
                return v;
            }
            [[nodiscard]] static auto splat(u32 x) -> V {
                V v;
                std::memset(v.b, static_cast<int>(x), 16);
                return v;
            }
            template<class Op>
            [[nodiscard]] static auto each(const V& a, const V& b, Op op) -> V {
                V v;
                for(u32 l = 0; l < 16; ++l) { v.b[l] = static_cast<u8>(op(u32{a.b[l]}, u32{b.b[l]})); }
                return v;
            }
            [[nodiscard]] static auto adds(const V& a, const V& b) -> V { return each(a, b, [](u32 x, u32 y) { return min_of(x + y, 255); }); }
            [[nodiscard]] static auto subs(const V& a, const V& b) -> V { return each(a, b, [](u32 x, u32 y) { return x > y ? x - y : 0; }); }
            [[nodiscard]] static auto min(const V& a, const V& b) -> V { return each(a, b, [](u32 x, u32 y) { return min_of(x, y); }); }
            [[nodiscard]] static auto either(const V& a, const V& b) -> V { return each(a, b, [](u32 x, u32 y) { return x | y; }); }
            [[nodiscard]] static auto any(const V& a) -> bool {
                u32 m = 0;
                for(u32 l = 0; l < 16; ++l) { m |= a.b[l]; }
                return m != 0;
            }
            [[nodiscard]] static auto first_least(const V& a, u32& least) -> u32 {
                u32 at = 0;
                for(u32 l = 1; l < 16; ++l) { at = a.b[l] < a.b[at] ? l : at; }
                least = a.b[at];
                return at;
            }
            [[nodiscard]] static auto least_of(const V& a) -> u32 {
                u32 m = 255;
                for(u32 l = 0; l < 16; ++l) { m = min_of(m, a.b[l]); }
                return m;
            }
            [[nodiscard]] static auto most_of(const V& a) -> u32 {
                u32 m = 0;
                for(u32 l = 0; l < 16; ++l) { m = max_of(m, a.b[l]); }
                return m;
            }
            [[nodiscard]] static auto equal(const V& a, const V& b) -> V { return each(a, b, [](u32 x, u32 y) { return x == y ? 255u : 0u; }); }
            [[nodiscard]] static auto but(const V& a, const V& m) -> V { return each(a, m, [](u32 x, u32 y) { return x & ~y; }); }
            [[nodiscard]] static auto all(const V& m) -> bool { return least_of(m) == 255; }
            [[nodiscard]] static auto count(const V& m) -> u32 {
                u32 n = 0;
                for(u32 l = 0; l < 16; ++l) { n += m.b[l] != 0 ? 1u : 0u; }
                return n;
            }
            static void store(const V& a, u8* p) { std::memcpy(p, a.b, 16); }
            static void bc2_alpha(const V& a, u8* out8) {
                for(u32 k = 0; k < 8; ++k) { out8[k] = static_cast<u8>(bc2_alpha_of(a.b[2 * k]) | (bc2_alpha_of(a.b[2 * k + 1]) << 4)); }
            }
            [[nodiscard]] static auto channel_of(const u32* pixel16, u32 channel, bool snorm) -> V {
                V v;
                for(u32 i = 0; i < 16; ++i) { v.b[i] = value_of(pixel16[i], 8 * channel, snorm); }
                return v;
            }
            static void squares(const V& a, u16* out) {
                for(u32 i = 0; i < 16; ++i) { out[i] = static_cast<u16>(u32{a.b[i]} * a.b[i]); }
            }
            static void pairs(const V& a, u32* out) {
                for(u32 n = 0; n < 8; ++n) { out[n] = u32{a.b[n]} | (u32{a.b[n + 8]} << 16); }
            }
            [[nodiscard]] static auto sum_squares(const V& a) -> u32 {
                u32 s = 0;
                for(u32 i = 0; i < 16; ++i) { s += u32{a.b[i]} * a.b[i]; }
                return s;
            }
            static void offsets(const V& a, std::ptrdiff_t* out) {
                for(u32 i = 0; i < 16; ++i) { out[i] = 255 - static_cast<std::ptrdiff_t>(a.b[i]); }
            }
#endif
        };

        // ---- One endpoint pair per i32 lane -----------------------------------------------------------------------
        template<class Arch>
        struct PairLanes {
            using I = xsimd::batch<i32, Arch>;
            using H = xsimd::batch<i16, Arch>;
            using MI = xsimd::batch_bool<i32, Arch>;
            using Simd = Madd<Arch>;
            [[nodiscard]] static auto h(const I& v) -> H { return xsimd::bitwise_cast<i16>(v); }
            [[nodiscard]] static auto i(const H& v) -> I { return xsimd::bitwise_cast<i32>(v); }

            // The decoder's palette per lane, exactly: e0 > e1 is the 8-value mode, otherwise the 6-value mode with 0 and
            // max_value last. Each interpolant's weights sum to 65536, so (wa e0 + wb e1 + 32768) >> 16 is
            // e0 + ((wb (e1 - e0) + 32768) >> 16), or e1 + ((wa (e0 - e1) + 32768) >> 16): one madd16 of (difference, 2)
            // and (weight, 16384), with the smaller weight (below 2^15).
            static void palette(const I& e0, const I& e1, i32 max_value, I (&p)[8]) {
                p[0] = e0;
                p[1] = e1;
                const MI eight = e0 > e1;
                const I down = ((e1 - e0) & I(0xFFFF)) | I(2 << 16);
                const I up = ((e0 - e1) & I(0xFFFF)) | I(2 << 16);
                const auto from0 = [&](u32 w) { return e0 + (Simd::madd16(down, I(static_cast<i32>(w | (16384u << 16)))) >> 16); };
                const auto from1 = [&](u32 w) { return e1 + (Simd::madd16(up, I(static_cast<i32>(w | (16384u << 16)))) >> 16); };
                const bool all8 = xsimd::all(eight);
                const bool any8 = all8 || xsimd::any(eight);
                if(all8) {
                    p[2] = from0(w6[0]);
                    p[3] = from0(w6[1]);
                    p[4] = from0(w6[2]);
                    p[5] = from1(w6[2]);
                    p[6] = from1(w6[1]);
                    p[7] = from1(w6[0]);
                    return;
                }
                p[2] = from0(w4[0]);
                p[3] = from0(w4[1]);
                p[4] = from1(w4[1]);
                p[5] = from1(w4[0]);
                p[6] = I(0);
                p[7] = I(max_value);
                if(any8) {
                    p[2] = xsimd::select(eight, from0(w6[0]), p[2]);
                    p[3] = xsimd::select(eight, from0(w6[1]), p[3]);
                    p[4] = xsimd::select(eight, from0(w6[2]), p[4]);
                    p[5] = xsimd::select(eight, from1(w6[2]), p[5]);
                    p[6] = xsimd::select(eight, from1(w6[1]), p[6]);
                    p[7] = xsimd::select(eight, from1(w6[0]), p[7]);
                }
            }

            // The pixels as bytes, 4 per lane: pixel j | j + 4 << 8 | j + 8 << 16 | j + 12 << 24, from the SWAR pairs.
            static void quads(const I (&xp)[8], I (&xq)[4]) {
                for(u32 j = 0; j < 4; ++j) { xq[j] = xp[j] | (xp[j + 4] << 8); }
            }

            // Each pixel's squared distance to its nearest palette entry, summed (the same sum as error16): on bytes,
            // 4 pixels per lane, where every distance is below 128 (as nearly always); otherwise error16.
            [[nodiscard]] static auto error(const I (&xp)[8], const I (&xq)[4], const I (&p)[8]) -> I {
                if constexpr(Simd::bytes) {
                    using B8 = typename Simd::B8;
                    B8 pk[8];
                    for(u32 k = 0; k < 8; ++k) { pk[k] = Simd::spread8(p[k]); }
                    B8 m[4];
                    for(u32 j = 0; j < 4; ++j) {
                        const B8 x = Simd::u8s(xq[j]);
                        m[j] = Simd::absdiff8(x, pk[0]);
                        for(u32 k = 1; k < 8; ++k) { m[j] = xsimd::min(m[j], Simd::absdiff8(x, pk[k])); }
                    }
                    if(Simd::all_below_128((m[0] | m[1]) | (m[2] | m[3]))) {
                        // Two sums, for a shorter chain of dependent multiply-adds.
                        const I a = Simd::square8_add(Simd::square8_add(I(0), m[0]), m[2]);
                        const I b = Simd::square8_add(Simd::square8_add(I(0), m[1]), m[3]);
                        return a + b;
                    }
                }
                return error16(xp, p);
            }

            // The same on SWAR pairs (xp: pixel n | pixel n + 8 << 16), 16-bit distances.
            [[nodiscard]] static auto error16(const I (&xp)[8], const I (&p)[8]) -> I {
                H pk[8];
                for(u32 k = 0; k < 8; ++k) { pk[k] = h(p[k] | (p[k] << 16)); }
                I sum{0};
                for(u32 n = 0; n < 8; ++n) {
                    const H x = h(xp[n]);
                    H m = xsimd::abs(x - pk[0]);
                    for(u32 k = 1; k < 8; ++k) { m = xsimd::min(m, xsimd::abs(x - pk[k])); }
                    sum = Simd::madd16_add(sum, i(m), i(m));
                }
                return sum;
            }
        };

        // ---- The front and the store: one block per lane --------------------------------------------------------
        template<class Arch>
        class ChannelKernel {
        public:
            using I = xsimd::batch<i32, Arch>;
            using F = xsimd::batch<f32, Arch>;
            using H = xsimd::batch<i16, Arch>;
            using MI = xsimd::batch_bool<i32, Arch>;
            using MH = xsimd::batch_bool<i16, Arch>;
            static constexpr u32 W = static_cast<u32>(I::size);
            static_assert(W <= 16 && F::size == I::size && H::size == 2 * I::size);

            // Lane b holds block first + b of pixels (pixels[16 (first + b) ..]), for b < lanes. The other lanes repeat
            // the last block and are dead.
            ChannelKernel(const u32* pixels, u32 first, u32 lanes, u32 channel, const ChannelParams& params, bool full = true)
                : first_{first}, lanes_{lanes}, max_value_{static_cast<i32>(params.max_value)}, offset_{params.snorm ? 127 : 0} {
                load(pixels, channel, params, full);
            }

            // Lane b holds block ids[b] of pixels, for b < lanes (ids must outlive the kernel).
            ChannelKernel(const u32* pixels, const u32* ids, u32 lanes, u32 channel, const ChannelParams& params, bool full = true)
                : ids_{ids}, lanes_{lanes}, max_value_{static_cast<i32>(params.max_value)}, offset_{params.snorm ? 127 : 0} {
                load(pixels, channel, params, full);
            }

            // Realtime and Fast.
            void front(Tier tier) {
                {
                    SLOP_PROFILE(stage_realtime);
                    realtime();
                }
                if(tier < Tier::Fast) { return; }
                const MI alive = alive_now();
                if(!xsimd::any(alive)) { return; }
                SLOP_PROFILE(stage_fast);
                // One least-squares pass from each mode's best pair. Realtime tried the 6-value mode only on blocks with
                // a 0 or max value; the others reach it from Balanced on (it seldom wins without them).
                static_cast<void>(refine(true, alive));
                static_cast<void>(refine(false, alive));
            }

            // The least-squares passes of Balanced's search (after the regions of every block, bc4.hpp), on the live
            // lanes whose error is not 0 yet: up to refine_passes from each mode's best pair, the 8-value mode first,
            // each pass while the previous one lowered that mode's best error.
            void search_refine() {
                SLOP_PROFILE(stage_refine);
                for(u32 mode = 0; mode < 2; ++mode) {
                    MI active = live() & (best_.error != I(0));
                    for(u32 pass = 0; pass < refine_passes && xsimd::any(active); ++pass) { active = refine(mode == 0, active); }
                }
            }

            // The pairs of the live lanes to and from the chunk's State. With consecutive blocks, the dead lanes write
            // past the chunk's blocks (State has room for whole vectors) and read what they wrote there.
            void save(State& s) const {
                const Pairs* p[3] = {&best_, &best8_, &best6_};
                if(ids_ == nullptr) {
                    for(u32 m = 0; m < 3; ++m) {
                        p[m]->e0.store_unaligned(s.e0[m] + first_);
                        p[m]->e1.store_unaligned(s.e1[m] + first_);
                        p[m]->error.store_unaligned(s.error[m] + first_);
                    }
                    return;
                }
                alignas(64) i32 t[3][W];
                for(u32 m = 0; m < 3; ++m) {
                    p[m]->e0.store_aligned(t[0]);
                    p[m]->e1.store_aligned(t[1]);
                    p[m]->error.store_aligned(t[2]);
                    for(u32 b = 0; b < lanes_; ++b) {
                        s.e0[m][ids_[b]] = t[0][b];
                        s.e1[m][ids_[b]] = t[1][b];
                        s.error[m][ids_[b]] = t[2][b];
                    }
                }
            }

            void restore(const State& s) {
                Pairs* p[3] = {&best_, &best8_, &best6_};
                if(ids_ == nullptr) {
                    for(u32 m = 0; m < 3; ++m) {
                        p[m]->e0 = I::load_unaligned(s.e0[m] + first_);
                        p[m]->e1 = I::load_unaligned(s.e1[m] + first_);
                        p[m]->error = I::load_unaligned(s.error[m] + first_);
                    }
                    return;
                }
                alignas(64) i32 t[3][W];
                for(u32 m = 0; m < 3; ++m) {
                    for(u32 b = 0; b < W; ++b) {
                        const u32 id = ids_[b < lanes_ ? b : lanes_ - 1];
                        t[0][b] = s.e0[m][id];
                        t[1][b] = s.e1[m][id];
                        t[2][b] = s.error[m][id];
                    }
                    p[m]->e0 = I::load_aligned(t[0]);
                    p[m]->e1 = I::load_aligned(t[1]);
                    p[m]->error = I::load_aligned(t[2]);
                }
            }

            // Writes the block of each live lane to out + block * stride: the endpoints (SNORM: e - 127, two's
            // complement), then the 16 indices of 3 bits, least significant first.
            void store(u8* out, std::size_t stride) const {
                SLOP_PROFILE(stage_store);
                I w0;
                I w1;
                words(w0, w1);
                const auto at = [&](u32 b) { return out + static_cast<std::size_t>(ids_ == nullptr ? first_ + b : ids_[b]) * stride; };
                if constexpr(std::endian::native == std::endian::little) {
                    // Block b's 8 bytes are words 2 b and 2 b + 1: whole vectors when the blocks are consecutive.
                    alignas(64) i32 words[2 * W];
                    xsimd::zip_lo(w0, w1).store_aligned(words);
                    xsimd::zip_hi(w0, w1).store_aligned(words + W);
                    if(ids_ == nullptr && stride == 8 && lanes_ == W) {
                        std::memcpy(at(0), words, 8 * W);
                        return;
                    }
                    for(u32 b = 0; b < lanes_; ++b) { std::memcpy(at(b), words + 2 * b, 8); }
                } else {
                    alignas(64) u32 words[2][W];
                    xsimd::bitwise_cast<u32>(w0).store_aligned(words[0]);
                    xsimd::bitwise_cast<u32>(w1).store_aligned(words[1]);
                    for(u32 b = 0; b < lanes_; ++b) {
                        u8* o = at(b);
                        for(u32 w = 0; w < 2; ++w) {
                            for(u32 k = 0; k < 4; ++k) { o[4 * w + k] = static_cast<u8>(words[w][b] >> (8 * k)); }
                        }
                    }
                }
            }

            // BC5: the blocks of a (channel R) and b (channel G, the same lanes' blocks of the same pixels) together,
            // a's 8 bytes then b's at out + block * stride: whole vectors when the blocks are consecutive.
            static void store_pair(const ChannelKernel& a, const ChannelKernel& b, u8* out, std::size_t stride) {
                if constexpr(std::endian::native == std::endian::little) {
                    SLOP_PROFILE(stage_store);
                    using Q = xsimd::batch<u64, Arch>;
                    I w[2][2];
                    a.words(w[0][0], w[0][1]);
                    b.words(w[1][0], w[1][1]);
                    // Each kernel's block k as u64 k of lo (k < W / 2) or hi, then a's and b's of each block side by side.
                    Q lo[2];
                    Q hi[2];
                    for(u32 c = 0; c < 2; ++c) {
                        lo[c] = xsimd::bitwise_cast<u64>(xsimd::zip_lo(w[c][0], w[c][1]));
                        hi[c] = xsimd::bitwise_cast<u64>(xsimd::zip_hi(w[c][0], w[c][1]));
                    }
                    alignas(64) u64 blocks[2 * W];
                    xsimd::zip_lo(lo[0], lo[1]).store_aligned(blocks);
                    xsimd::zip_hi(lo[0], lo[1]).store_aligned(blocks + W / 2);
                    xsimd::zip_lo(hi[0], hi[1]).store_aligned(blocks + W);
                    xsimd::zip_hi(hi[0], hi[1]).store_aligned(blocks + 3 * W / 2);
                    if(a.ids_ == nullptr && stride == 16 && a.lanes_ == W) {
                        std::memcpy(out + static_cast<std::size_t>(a.first_) * 16, blocks, 16 * W);
                        return;
                    }
                    for(u32 k = 0; k < a.lanes_; ++k) { std::memcpy(out + static_cast<std::size_t>(a.ids_ == nullptr ? a.first_ + k : a.ids_[k]) * stride, blocks + 2 * k, 16); }
                } else {
                    a.store(out, stride);
                    b.store(out + 8, stride);
                }
            }

        private:
            // The live lanes' blocks: bytes 0..3 in w0, 4..7 in w1 (little-endian).
            SLOP_KERNEL_FORCE_INLINE void words(I& w0, I& w1) const {
                I p[8];
                palette(best_.e0, best_.e1, p);
                I low{0};
                I high{0};
                fit(p, nullptr, &low, &high);
                const I e0 = (best_.e0 - I(offset_)) & I(0xFF);
                const I e1 = (best_.e1 - I(offset_)) & I(0xFF);
                w0 = e0 | (e1 << 8) | ((low & I(0xFFFF)) << 16);
                w1 = ((low >> 16) & I(0xFF)) | (high << 8);
            }

            // Loads the lanes' blocks. full: also their ranges (Realtime and Fast need them, the later passes only the
            // pixels).
            SLOP_KERNEL_FORCE_INLINE void load(const u32* pixels, u32 channel, const ChannelParams& params, bool full) {
                SLOP_PROFILE(stage_load);
                const u32* block[W];
                if(ids_ == nullptr) {
                    for(u32 b = 0; b < W; ++b) { block[b] = pixels + static_cast<std::size_t>(first_ + (b < lanes_ ? b : lanes_ - 1)) * 16; }
                } else {
                    for(u32 b = 0; b < W; ++b) { block[b] = pixels + static_cast<std::size_t>(ids_[b < lanes_ ? b : lanes_ - 1]) * 16; }
                }
                pairs_of(block, channel);
                using U16 = xsimd::batch<u16, Arch>;
                const auto u16s = [](const I& v) { return xsimd::bitwise_cast<u16>(v); };
                const auto i32s = [](const U16& v) { return xsimd::bitwise_cast<i32>(v); };
                if(params.snorm) {
                    for(u32 n = 0; n < 8; ++n) { xp_[n] = i32s(xsimd::max(u16s(xp_[n]) ^ U16(0x80), U16(1)) - U16(1)); }
                }
                Lanes::quads(xp_, xq_);
                if(!full) { return; }
                // The range on the 16-bit halves (8 pixels each), then of the two halves.
                U16 l = u16s(xp_[0]);
                U16 h = l;
                for(u32 n = 1; n < 8; ++n) {
                    l = xsimd::min(l, u16s(xp_[n]));
                    h = xsimd::max(h, u16s(xp_[n]));
                }
                const auto fold_min = [&](const U16& v) { return xsimd::min(i32s(v) & I(0xFFFF), (i32s(v) >> 16) & I(0xFFFF)); };
                const auto fold_max = [&](const U16& v) { return xsimd::max(i32s(v) & I(0xFFFF), (i32s(v) >> 16) & I(0xFFFF)); };
                lo_ = fold_min(l);
                hi_ = fold_max(h);
                // The inner range leaves out 0 (from the minimum) and max_value (from the maximum) only: with any other
                // value present they cannot change the other end, and without one the range comes out empty
                // (inner_lo > inner_hi) all the same.
                const MI extreme = (lo_ == I(0)) | (hi_ == I(max_value_));
                inner_lo_ = lo_;
                inner_hi_ = hi_;
                if(xsimd::any(extreme)) {
                    U16 il(0xFFFF);
                    U16 ih(0);
                    const U16 top(static_cast<u16>(max_value_));
                    for(u32 n = 0; n < 8; ++n) {
                        const U16 x = u16s(xp_[n]);
                        il = xsimd::min(il, xsimd::select(x == U16(0), U16(0xFFFF), x));
                        ih = xsimd::max(ih, xsimd::select(x == top, U16(0), x));
                    }
                    inner_lo_ = xsimd::select(extreme, xsimd::min(fold_min(il), I(255)), lo_);
                    inner_hi_ = xsimd::select(extreme, fold_max(ih), hi_);
                }
                extreme_ = extreme;
            }

            // xp_ from the lanes' blocks (channel `channel`, the bytes). On x86, pshufb takes a block's channel bytes
            // straight to its 8 SWAR words (pixel n's byte to byte 0, pixel n + 8's to byte 2 of word n), and one
            // transpose of the blocks' words gives one word of every lane per vector.
            SLOP_KERNEL_FORCE_INLINE void pairs_of(const u32* const (&block)[W], u32 channel) {
#if XSIMD_WITH_SSSE3
                if constexpr(Madd<Arch>::xmm) {
                    const __m128i c = _mm_set1_epi8(static_cast<char>(channel));
                    // Within each 128-bit lane: byte 4 i + channel to byte 0 (low) or 2 (high) of word i.
                    const __m128i low = _mm_add_epi8(_mm_setr_epi8(0, -128, -128, -128, 4, -128, -128, -128, 8, -128, -128, -128, 12, -128, -128, -128), c);
                    const __m128i high = _mm_add_epi8(_mm_setr_epi8(-128, -128, 0, -128, -128, -128, 4, -128, -128, -128, 8, -128, -128, -128, 12, -128), c);
                    if constexpr(Madd<Arch>::zmm) {
    #if XSIMD_WITH_AVX512BW
                        // A block's 4 lanes are pixels 0..3, 4..7, 8..11, 12..15: the first two give the low bytes, the
                        // last two the high ones, folded together into its 8 words. Two blocks per vector (b and b + 8),
                        // transposed within each 256-bit half.
                        const __m512i pick = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(low, low)), _mm256_set_m128i(high, high), 1);
                        const auto words = [&](u32 b) {
                            const __m512i s = _mm512_shuffle_epi8(_mm512_loadu_si512(block[b]), pick);
                            return _mm256_or_si256(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
                        };
                        __m512i r[8];
                        for(u32 b = 0; b < 8; ++b) { r[b] = _mm512_inserti64x4(_mm512_castsi256_si512(words(b)), words(b + 8), 1); }
                        __m512i t[8];
                        for(u32 k = 0; k < 4; ++k) {
                            t[2 * k] = _mm512_unpacklo_epi32(r[2 * k], r[2 * k + 1]);
                            t[2 * k + 1] = _mm512_unpackhi_epi32(r[2 * k], r[2 * k + 1]);
                        }
                        __m512i u[8];
                        for(u32 k = 0; k < 2; ++k) {
                            u[4 * k] = _mm512_unpacklo_epi64(t[4 * k], t[4 * k + 2]);
                            u[4 * k + 1] = _mm512_unpackhi_epi64(t[4 * k], t[4 * k + 2]);
                            u[4 * k + 2] = _mm512_unpacklo_epi64(t[4 * k + 1], t[4 * k + 3]);
                            u[4 * k + 3] = _mm512_unpackhi_epi64(t[4 * k + 1], t[4 * k + 3]);
                        }
                        // u[j] (rows 0..3) and u[4 + j] (rows 4..7) hold word j (lane 0 of each 256-bit half) and word
                        // j + 4 (lane 1): pick those lanes of both.
                        const __m512i first = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
                        const __m512i second = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
                        for(u32 j = 0; j < 4; ++j) {
                            xp_[j] = I(_mm512_permutex2var_epi64(u[j], first, u[4 + j]));
                            xp_[j + 4] = I(_mm512_permutex2var_epi64(u[j], second, u[4 + j]));
                        }
    #endif
                    } else if constexpr(Madd<Arch>::ymm) {
    #if XSIMD_WITH_AVX2
                        const __m256i lo = _mm256_set_m128i(low, low);
                        const __m256i hi = _mm256_set_m128i(high, high);
                        I rows[W];
                        for(u32 b = 0; b < W; ++b) {
                            const auto* p = reinterpret_cast<const __m256i*>(block[b]);
                            rows[b] = I(_mm256_or_si256(_mm256_shuffle_epi8(_mm256_loadu_si256(p), lo), _mm256_shuffle_epi8(_mm256_loadu_si256(p + 1), hi)));
                        }
                        xsimd::transpose(rows, rows + W);
                        for(u32 n = 0; n < 8; ++n) { xp_[n] = rows[n]; }
    #endif
                    } else {
                        I rows[2][W];
                        for(u32 b = 0; b < W; ++b) {
                            const auto* p = reinterpret_cast<const __m128i*>(block[b]);
                            for(u32 half = 0; half < 2; ++half) {
                                rows[half][b] = I(_mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128(p + half), low), _mm_shuffle_epi8(_mm_loadu_si128(p + 2 + half), high)));
                            }
                        }
                        for(u32 half = 0; half < 2; ++half) {
                            xsimd::transpose(rows[half], rows[half] + W);
                            for(u32 k = 0; k < W; ++k) { xp_[half * W + k] = rows[half][k]; }
                        }
                    }
                } else
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
                    if constexpr(Madd<Arch>::neon64 && W == 4) {
                    // vld4q_u8 splits a block into its channels; the channel's 16 bytes widened and zipped into words.
                    I rows[2][W];
                    for(u32 b = 0; b < W; ++b) {
                        const uint8x16_t v = Bytes<Arch>::channel_of(block[b], channel, false);
                        const uint16x8_t lo = vmovl_u8(vget_low_u8(v));
                        const uint16x8_t hi = vmovl_high_u8(v);
                        rows[0][b] = I(vreinterpretq_s32_u16(vzip1q_u16(lo, hi)));
                        rows[1][b] = I(vreinterpretq_s32_u16(vzip2q_u16(lo, hi)));
                    }
                    for(u32 half = 0; half < 2; ++half) {
                        xsimd::transpose(rows[half], rows[half] + W);
                        for(u32 k = 0; k < W; ++k) { xp_[half * W + k] = rows[half][k]; }
                    }
                } else
#endif
                {
                    // Otherwise W rows of W pixels, transposed to one pixel of every lane per vector, for each W pixels.
                    I x[16];
                    for(u32 t = 0; t < 16 / W; ++t) {
                        I rows[W];
                        for(u32 b = 0; b < W; ++b) { rows[b] = xsimd::bitwise_cast<i32>(xsimd::batch<u32, Arch>::load_unaligned(block[b] + t * W)); }
                        xsimd::transpose(rows, rows + W);
                        for(u32 k = 0; k < W; ++k) { x[t * W + k] = rows[k]; }
                    }
                    const auto shift = static_cast<i32>(8 * channel);
                    for(u32 i = 0; i < 8; ++i) { xp_[i] = ((x[i] >> shift) & I(0xFF)) | (((x[i + 8] >> shift) & I(0xFF)) << 16); }
                }
            }

            struct Pairs {
                I e0{0};
                I e1{0};
                I error{static_cast<i32>(none)};
            };

            using Lanes = PairLanes<Arch>;
            [[nodiscard]] static auto madd16_add(const I& acc, const I& a, const I& b) -> I { return Madd<Arch>::madd16_add(acc, a, b); }
            [[nodiscard]] static auto h(const I& v) -> H { return Lanes::h(v); }
            [[nodiscard]] static auto i(const H& v) -> I { return Lanes::i(v); }
            [[nodiscard]] static auto to_f(const I& v) -> F { return xsimd::batch_cast<f32>(v); }
            [[nodiscard]] static auto to_i(const F& v) -> I { return xsimd::batch_cast<i32>(v); }  // truncates

            void palette(const I& e0, const I& e1, I (&p)[8]) const { Lanes::palette(e0, e1, max_value_, p); }
            [[nodiscard]] auto error(const I (&p)[8]) const -> I { return Lanes::error(xp_, xq_, p); }

            // The nearest entry of every pixel (ties go to the lowest index) and the error: per entry
            // 8 |x - p| + k = |8 x - 8 p| + k, whose least value over k is the least distance and, among equal ones, the
            // lowest k. keys: those per pixel pair; low, high: the indices of pixels 0..7 and 8..15, 3 bits each.
            auto fit(const I (&p)[8], H* keys, I* low, I* high) const -> I {
                H pk[8];
                for(u32 k = 0; k < 8; ++k) { pk[k] = h(((p[k] << 3) | (p[k] << 19))); }
                I sum{0};
                I lo{0};
                I hi{0};
                for(u32 n = 0; n < 8; ++n) {
                    const H x = h(xp_[n] << 3);
                    H key = xsimd::abs(x - pk[0]);
                    for(u32 k = 1; k < 8; ++k) { key = xsimd::min(key, xsimd::abs(x - pk[k]) + H(static_cast<i16>(k))); }
                    if(keys != nullptr) { keys[n] = key; }
                    const H d = key >> 3;
                    sum = madd16_add(sum, i(d), i(d));
                    if(low != nullptr) {
                        const I k32 = i(key);
                        lo = lo | ((k32 & I(7)) << static_cast<i32>(3 * n));
                        hi = hi | (((k32 >> 16) & I(7)) << static_cast<i32>(3 * n));
                    }
                }
                if(low != nullptr) {
                    *low = lo;
                    *high = hi;
                }
                return sum;
            }

            void judge(const I& e0, const I& e1, const I& error, const MI& active) {
                const MI better = active & (error < best_.error);
                const MI eight = e0 > e1;
                const MI better8 = active & eight & (error < best8_.error);
                const MI better6 = active & !eight & (error < best6_.error);
                const auto take = [&](Pairs& to, const MI& m) {
                    to.e0 = xsimd::select(m, e0, to.e0);
                    to.e1 = xsimd::select(m, e1, to.e1);
                    to.error = xsimd::select(m, error, to.error);
                };
                take(best_, better);
                take(best8_, better8);
                take(best6_, better6);
            }

            // One candidate per lane. Endpoints outside [0, max_value] are clamped.
            void consider(const I& e0, const I& e1, const MI& active) {
                const I a = xsimd::min(xsimd::max(e0, I(0)), I(max_value_));
                const I b = xsimd::min(xsimd::max(e1, I(0)), I(max_value_));
                I p[8];
                palette(a, b, p);
                judge(a, b, error(p), active);
            }

            // The lanes a later stage could still improve.
            [[nodiscard]] auto alive_now() const -> MI { return live() & !solid_ & (best_.error != I(0)); }
            [[nodiscard]] auto live() const -> MI { return I::load_unaligned(lane_index) < I(static_cast<i32>(lanes_)); }

            void realtime() {
                // e0 == e1: the 6-value mode, every pixel on index 0.
                solid_ = lo_ == hi_;
                // The 8-value box, and the box pulled in by a 24th of the range at both ends (the outermost values are
                // usually few, and the rest gain from the finer palette; below a span of 12 it is the box again). Both
                // are evaluated and the better one selected, as either wins about as often.
                const I inset = ((hi_ - lo_ + I(12)) * I(inset_multiplier)) >> 16;
                I p[8];
                palette(hi_, lo_, p);
                const I box = error(p);
                best_.e0 = xsimd::select(solid_, lo_, hi_);
                best_.e1 = lo_;
                best_.error = xsimd::select(solid_, I(0), box);
                best8_.e0 = xsimd::select(solid_, I(0), hi_);
                best8_.e1 = xsimd::select(solid_, I(0), lo_);
                best8_.error = xsimd::select(solid_, I(static_cast<i32>(none)), box);
                best6_.e0 = xsimd::select(solid_, lo_, I(0));
                best6_.e1 = xsimd::select(solid_, lo_, I(0));
                best6_.error = xsimd::select(solid_, I(0), I(static_cast<i32>(none)));
                const MI pull = !solid_ & (inset != I(0));
                if(xsimd::any(pull)) {
                    const I a = hi_ - inset;
                    const I b = lo_ + inset;
                    palette(a, b, p);
                    const I pulled = error(p);
                    const MI in = pull & (pulled < box);
                    best_.e0 = xsimd::select(in, a, best_.e0);
                    best_.e1 = xsimd::select(in, b, best_.e1);
                    best_.error = xsimd::select(in, pulled, best_.error);
                    best8_.e0 = xsimd::select(in, a, best8_.e0);
                    best8_.e1 = xsimd::select(in, b, best8_.e1);
                    best8_.error = xsimd::select(in, pulled, best8_.error);
                }
                // For blocks with a 0 or max value, the 6-value mode on the range of the other values (its palette holds
                // 0 and max exactly).
                const MI inner = alive_now() & extreme_ & (inner_lo_ <= inner_hi_);
                if(xsimd::any(inner)) { consider(inner_lo_, inner_hi_, inner); }
            }

            // Least squares for the indices of a mode's best pair: the endpoints that minimise the squared error of
            // those indices, rounded down and up. Pixels on the 6-value mode's fixed 0 / max entries are left out.
            // Returns the lanes where it lowered the mode's best error.
            auto refine(bool eight, const MI& active) -> MI {
                const Pairs& start = eight ? best8_ : best6_;
                const I before = start.error;
                const MI on = active & (start.error != I(static_cast<i32>(none)));
                if(!xsimd::any(on)) { return MI(false); }
                I p[8];
                palette(start.e0, start.e1, p);
                H keys[8];
                fit(p, keys, nullptr, nullptr);
                const i16 steps = eight ? 7 : 5;  // t = weight of e1, out of steps
                I a{0};                           // sum (steps - t)^2
                I b{0};                           // sum (steps - t) t
                I c{0};                           // sum t^2
                I x{0};                           // sum (steps - t) v
                I y{0};                           // sum t v
                for(u32 n = 0; n < 8; ++n) {
                    const H k = keys[n] & H(7);
                    H t = xsimd::select(k == H(1), H(steps), xsimd::max(k - H(1), H(0)));
                    H s = H(steps) - t;
                    if(!eight) {
                        const MH fixed = k >= H(6);
                        t = xsimd::select(fixed, H(0), t);
                        s = xsimd::select(fixed, H(0), s);
                    }
                    a = madd16_add(a, i(s), i(s));
                    b = madd16_add(b, i(s), i(t));
                    c = madd16_add(c, i(t), i(t));
                    x = madd16_add(x, i(s), xp_[n]);
                    y = madd16_add(y, i(t), xp_[n]);
                }
                const I det = a * c - b * b;
                const MI solve = on & (det != I(0));
                if(!xsimd::any(solve)) { return MI(false); }
                // e0 = steps (x c - y b) / det, e1 = steps (a y - b x) / det: integers up to about 1.6e8, divided in f32.
                const F divisor = to_f(xsimd::select(solve, det, I(1)));
                const F q0 = to_f(I(steps) * (x * c - y * b)) / divisor;
                const F q1 = to_f(I(steps) * (a * y - b * x)) / divisor;
                const F limit{static_cast<f32>(max_value_) + 1.0f};
                const auto clamp = [&](const F& q) { return xsimd::select(q < F(-1.0f), F(-1.0f), xsimd::select(q > limit, limit, q)); };
                const I f0 = to_i(xsimd::floor(clamp(q0)));
                const I f1 = to_i(xsimd::floor(clamp(q1)));
                consider(f0, f1, solve);
                consider(f0 + I(1), f1, solve);
                consider(f0, f1 + I(1), solve);
                consider(f0 + I(1), f1 + I(1), solve);
                return solve & (start.error < before);
            }

            u32 first_ = 0;               // the block of lane 0, when ids_ is null
            const u32* ids_ = nullptr;    // the block of each lane
            u32 lanes_;
            i32 max_value_;
            i32 offset_;  // SNORM stores e - 127
            I xp_[8];     // pixel n | pixel n + 8 << 16
            I xq_[4];     // pixel j | j + 4 << 8 | j + 8 << 16 | j + 12 << 24
            I lo_;
            I hi_;
            I inner_lo_;  // range of the values other than 0 and max_value
            I inner_hi_;
            MI extreme_{false};  // a 0 or max_value value
            MI solid_{false};
            Pairs best_;
            Pairs best8_;
            Pairs best6_;
        };

        // ---- The search: one block at a time ----------------------------------------------------------------------
        template<class Arch>
        struct Search {
            using U = xsimd::batch<u16, Arch>;
            using B = xsimd::batch<u8, Arch>;
            using I = xsimd::batch<i32, Arch>;
            using H = xsimd::batch<i16, Arch>;
            using MH = xsimd::batch_bool<i16, Arch>;
            using Lanes = PairLanes<Arch>;
            static constexpr u32 W = static_cast<u32>(I::size);
            // Candidates per evaluation: up to 8 (a hill climb step), one per i32 lane, in whole vectors.
            static constexpr u32 slots = W >= 8 ? W : 8;
            // The 16 pixels in i16 lanes: whole vectors, the lanes past 15 (AVX-512) zero and left out.
            static constexpr u32 HS = static_cast<u32>(H::size);
            static constexpr u32 HV = HS >= 16 ? 1 : 16 / HS;
            // Bases per chunk of a row: at least 16, as a whole number of vectors.
            static constexpr u32 lanes = U::size >= 16 ? static_cast<u32>(U::size) : 16;
            static constexpr u32 vectors = lanes / static_cast<u32>(U::size);
            static_assert(lanes <= span_padding, "a chunk's lanes past the row end must stay inside the span table");
            // A row's chunks (of up to 16 bases), how many wait for a pass (flush), and how many a narrow pass sums
            // together.
            static constexpr u32 chunk_lanes = 16;
            static constexpr u32 capacity = 64;
            static constexpr u32 group = 4;
            // A chunk, packed: the span table entry of lane 0 and pixel value 255 (the row's first entry plus the
            // base) in the low 32 bits, then the base endpoint of lane 0, the span and the lanes inside the row.
            using Job = u64;
            [[nodiscard]] static auto job_of(u32 row, i32 base, i32 d, i32 count) -> Job {
                return u64{row + static_cast<u32>(base)} | (u64{static_cast<u32>(base)} << 32) | (u64{static_cast<u32>(d)} << 40) | (u64{static_cast<u32>(count)} << 48);
            }
            [[nodiscard]] static auto job_at(Job j) -> u32 { return static_cast<u32>(j); }
            [[nodiscard]] static auto job_base(Job j) -> u32 { return static_cast<u32>(j >> 32) & 0xFFu; }
            [[nodiscard]] static auto job_d(Job j) -> u32 { return static_cast<u32>(j >> 40) & 0xFFu; }
            [[nodiscard]] static auto job_count(Job j) -> u32 { return static_cast<u32>(j >> 48); }

            // Read from lanes - count on: 0 for the count lanes of a chunk inside the row, all ones for the rest.
            struct PastEnd {
                alignas(64) u16 v[2 * lanes];
            };
            static constexpr PastEnd past_end = [] {
                PastEnd p{};
                for(u32 l = lanes; l < 2 * lanes; ++l) { p.v[l] = 0xFFFF; }
                return p;
            }();
            // The same for the byte sums, read from 16 - count on.
            struct PastEnd8 {
                alignas(16) u8 v[32];
            };
            static constexpr PastEnd8 past_end8 = [] {
                PastEnd8 p{};
                for(u32 l = 16; l < 32; ++l) { p.v[l] = 0xFF; }
                return p;
            }();

            struct Pair {
                u32 e0 = 0;
                u32 e1 = 0;
                u32 error = none;
            };

            using X = Bytes<Arch>;
            using V8 = typename X::V;

            // All ones on the i16 lanes of the 16 pixels (in16).
            struct PixelLanes {
                alignas(64) i16 v[HV * HS];
            };
            static constexpr PixelLanes pixel_lanes = [] {
                PixelLanes p{};
                for(u32 n = 0; n < 16; ++n) { p.v[n] = -1; }
                return p;
            }();

            u32 max_value = 255;
            SpanTablePointers spans;
            u8 values[16];  // the 16 values (bytes() as a vector)
            [[nodiscard]] auto bytes() const -> V8 { return X::load(values); }
            Pair best;   // over both modes
            Pair best8;  // e0 > e1
            Pair best6;  // e0 <= e1
            u32 lo = 255;
            u32 hi = 0;
            u32 inner_lo = 255;  // range of the values other than 0 and max_value
            u32 inner_hi = 0;
            u16 fixed6[16];        // squared distance of each pixel to the 6-value mode's fixed 0 / max entries
            u16 fixed6_least = 0;  // the least of them
            std::ptrdiff_t offset[16];    // pixel i of a row chunk at base c reads table + c + offset[i]
            I xp[8];                      // every lane: pixel n | pixel n + 8 << 16
            I xq[4];                      // every lane: pixel j | j + 4 << 8 | j + 8 << 16 | j + 12 << 24
            H x8[HV];                     // 8 x per pixel lane
            H x1[HV];                     // x per pixel lane
            H in16[HV];                   // all ones on the lanes of the 16 pixels
            Job jobs[capacity];           // the chunks queued for the next passes (flush)
            u32 queued = 0;

            Search(const u32* pixel16, u32 channel, const ChannelParams& params, const SpanTablePointers& span_rows, const State& s, u32 b)
                : max_value{params.max_value}, spans{span_rows} {
                const V8 bytes = X::channel_of(pixel16, channel, params.snorm);
                X::store(bytes, values);
                Pair* p[3] = {&best, &best8, &best6};
                for(u32 m = 0; m < 3; ++m) {
                    p[m]->e0 = static_cast<u32>(s.e0[m][b]);
                    p[m]->e1 = static_cast<u32>(s.e1[m][b]);
                    p[m]->error = static_cast<u32>(s.error[m][b]);
                }
                lo = inner_lo = X::least_of(bytes);  // without a 0 or max_value, the inner range is the whole range
                hi = inner_hi = X::most_of(bytes);
                alignas(16) u32 words[8];
                X::pairs(bytes, words);
                for(u32 n = 0; n < 8; ++n) { xp[n] = I(static_cast<i32>(words[n])); }
                Lanes::quads(xp, xq);
                widen(bytes, x1);
                for(u32 j = 0; j < HV; ++j) {
                    x8[j] = x1[j] << 3;
                    in16[j] = H::load_aligned(pixel_lanes.v + j * HS);
                }
                if(touches_extreme()) {
                    inner_lo = X::least_of(X::either(bytes, X::equal(bytes, X::splat(0))));
                    inner_hi = X::most_of(X::but(bytes, X::equal(bytes, X::splat(max_value))));
                }
            }

            // The 16 values in i16 lanes (the lanes past 15 zero).
            static void widen(const V8& a, H (&x)[HV]) {
                if constexpr(std::is_base_of_v<xsimd::avx512bw, Arch>) {
#if XSIMD_WITH_AVX512BW
                    x[0] = H(_mm512_cvtepu8_epi16(_mm256_set_m128i(_mm_setzero_si128(), a)));
#endif
                } else if constexpr(std::is_base_of_v<xsimd::avx2, Arch>) {
#if XSIMD_WITH_AVX2
                    x[0] = H(_mm256_cvtepu8_epi16(a));
#endif
                } else if constexpr(std::is_base_of_v<xsimd::sse4_1, Arch>) {
#if XSIMD_WITH_SSE4_1
                    x[0] = H(_mm_cvtepu8_epi16(a));
                    x[1] = H(_mm_unpackhi_epi8(a, _mm_setzero_si128()));
#endif
                } else {
#if defined(__aarch64__) || defined(_M_ARM64)
                    if constexpr(Madd<Arch>::neon64 && HS == 8) {
                        x[0] = H(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(a))));
                        x[1] = H(vreinterpretq_s16_u16(vmovl_high_u8(a)));
                        return;
                    }
#endif
                    alignas(64) u8 b[16];
                    X::store(a, b);
                    alignas(64) i16 t[HV * HS] = {};
                    for(u32 n = 0; n < 16; ++n) { t[n] = static_cast<i16>(b[n]); }
                    for(u32 j = 0; j < HV; ++j) { x[j] = H::load_aligned(t + j * HS); }
                }
            }

            void save(State& s, u32 b) const {
                const Pair* p[3] = {&best, &best8, &best6};
                for(u32 m = 0; m < 3; ++m) {
                    s.e0[m][b] = static_cast<i32>(p[m]->e0);
                    s.e1[m][b] = static_cast<i32>(p[m]->e1);
                    s.error[m][b] = static_cast<i32>(p[m]->error);
                }
            }

            [[nodiscard]] auto has_inner() const -> bool { return inner_lo <= inner_hi; }
            [[nodiscard]] auto touches_extreme() const -> bool { return lo == 0 || hi == max_value; }

            // ---- Single pairs ------------------------------------------------------------------------------------

            [[nodiscard]] static auto interpolate8(u32 e0, u32 e1, u32 k) -> u32 { return (w6[5 - k] * e0 + w6[k] * e1 + 32768) >> 16; }
            [[nodiscard]] static auto interpolate6(u32 e0, u32 e1, u32 k) -> u32 { return (w4[3 - k] * e0 + w4[k] * e1 + 32768) >> 16; }

            // The 8 values a decoder derives from two endpoints. e0 > e1 is the 8-value mode; otherwise the 6-value
            // mode, whose last two entries are 0 and max_value.
            void palette(u32 e0, u32 e1, u8 (&p)[8]) const {
                p[0] = static_cast<u8>(e0);
                p[1] = static_cast<u8>(e1);
                if(e0 > e1) {
                    for(u32 k = 0; k < 6; ++k) { p[k + 2] = static_cast<u8>(interpolate8(e0, e1, k)); }
                } else {
                    for(u32 k = 0; k < 4; ++k) { p[k + 2] = static_cast<u8>(interpolate6(e0, e1, k)); }
                    p[6] = 0;
                    p[7] = static_cast<u8>(max_value);
                }
            }

            // The errors of the candidates (e0[c], e1[c]), each endpoint in [0, max_value], one per i32 lane: the first
            // n, in whole vectors (the slots past n must hold valid pairs too).
            void errors_of(const i32 (&e0)[slots], const i32 (&e1)[slots], u32 n, i32 (&error)[slots]) const {
                for(u32 c = 0; c < n; c += W) {
                    I p[8];
                    Lanes::palette(I::load_unaligned(e0 + c), I::load_unaligned(e1 + c), static_cast<i32>(max_value), p);
                    Lanes::error(xp, xq, p).store_unaligned(error + c);
                }
            }

            void judge(u32 a, u32 b, u32 error) {
                const Pair pair{.e0 = a, .e1 = b, .error = error};
                if(error < best.error) { best = pair; }
                Pair& mode = a > b ? best8 : best6;
                if(error < mode.error) { mode = pair; }
            }

            // ---- Rows ------------------------------------------------------------------------------------------

            // The rows add up the pixels' entries in any order: the sums saturate and the entries are not negative.
            void prepare_rows() {
                const V8 bytes = this->bytes();
                const V8 f = X::min(bytes, X::subs(X::splat(max_value), bytes));  // the distances to the fixed entries
                X::squares(f, fixed6);
                const u32 least = X::least_of(f);
                fixed6_least = static_cast<u16>(least * least);
                X::offsets(bytes, offset);
            }

            // Adds 8 pixels' table entries into sum, in two sums of 4 to shorten the chain of dependent adds; sums
            // saturate at 65535. bounded: each entry is at most the pixel's bound (the 6-value mode's fixed entries).
            template<bool bounded>
            static void add_pixels(const u16* at, const std::ptrdiff_t* offset, const u16* bound, U (&sum)[vectors]) {
                U other[vectors];
                for(u32 n = 0; n < vectors; ++n) { other[n] = U(0); }
                for(u32 i = 0; i < 4; ++i) {
                    const u16* g = at + offset[i];
                    const u16* h = at + offset[i + 4];
                    for(u32 n = 0; n < vectors; ++n) {
                        U a = U::load_unaligned(g + n * U::size);
                        U b = U::load_unaligned(h + n * U::size);
                        if constexpr(bounded) {
                            a = xsimd::min(a, U(bound[i]));
                            b = xsimd::min(b, U(bound[i + 4]));
                        }
                        sum[n] = xsimd::sadd(sum[n], a);
                        other[n] = xsimd::sadd(other[n], b);
                    }
                }
                for(u32 n = 0; n < vectors; ++n) { sum[n] = xsimd::sadd(sum[n], other[n]); }
            }

            // Whether a lane of sum is below `best` (a mode's best error): only such a sum can change anything. A
            // saturating subtract, as x86 has no unsigned 16-bit compare.
            [[nodiscard]] static auto any_below(const U (&sum)[vectors], u32 best_error) -> bool {
                if(best_error > 0xFFFF) { return true; }
                U least = sum[0];
                for(u32 n = 1; n < vectors; ++n) { least = xsimd::min(least, sum[n]); }
                return !xsimd::all(xsimd::ssub(U(static_cast<u16>(best_error)), least) == U(0));
            }

            // The queued chunks (of one mode), in order, `group` at a time summed in one pass over the pixels and then
            // judged in order. A chunk changes anything only through a sum below the mode's best when it is judged,
            // and that best only falls, so the sums need to be exact only below the best at the start of their pass,
            // and judging after the pass picks what judging each chunk right after its sums would.
            void flush(bool eight) {
                SLOP_PROFILE(stage_in_scan);
                const u32 n = queued;
                if(n == 0) { return; }
                queued = 0;
                // In the 6-value mode a pixel costs at most its distance to the fixed 0 / max entries. When every such
                // distance is at least the mode's best error, leaving that bound out changes no sum that can win: a
                // sum it would lower is at least that error either way (the best only falls).
                const bool plain = eight || fixed6_least >= best6.error;
                // The wide table while the mode's best is above 255, then the narrow one.
                u32 k = 0;
                for(; k < n && (eight ? best8.error : best6.error) > 255; ++k) { wide(eight, plain, jobs[k]); }
                static_assert(group == 4);
                for(; k + group <= n; k += group) { narrow<group>(eight, plain, jobs + k); }
                switch(n - k) {
                case 1: narrow<1>(eight, plain, jobs + k); break;
                case 2: narrow<2>(eight, plain, jobs + k); break;
                case 3: narrow<3>(eight, plain, jobs + k); break;
                default: break;
                }
            }

            // K queued chunks on the narrow span table, for a mode's best of at most 255: saturating byte sums are
            // then exact below it and at least it otherwise (min(sum, 255), each entry min(entry, 255)).
            template<u32 K>
            void narrow(bool eight, bool plain, const Job* job) {
                using V = V8;
                // With one or two chunks, each gets two sums (the adds saturate and add up non-negative entries, so
                // their order does not matter), to shorten the chains of dependent adds.
                constexpr bool split = K < 3;
                const u8* at[K];
                V sum[K];
                V more[K];
                for(u32 k = 0; k < K; ++k) {
                    at[k] = spans.narrow + job_at(job[k]);
                    sum[k] = X::load(past_end8.v + chunk_lanes - job_count(job[k]));
                    more[k] = X::splat(0);
                }
                if(plain) {
                    for(u32 i = 0; i < 16; ++i) {
                        const std::ptrdiff_t o = offset[i];
                        for(u32 k = 0; k < K; ++k) {
                            V& to = split && (i & 1) != 0 ? more[k] : sum[k];
                            to = X::adds(to, X::load(at[k] + o));
                        }
                    }
                } else {
                    const Caps& c = caps();
                    for(u32 i = 0; i < 16; ++i) {
                        const std::ptrdiff_t o = offset[i];
                        const V cap = X::load(c.v[i]);
                        for(u32 k = 0; k < K; ++k) {
                            V& to = split && (i & 1) != 0 ? more[k] : sum[k];
                            to = X::adds(to, X::min(X::load(at[k] + o), cap));
                        }
                    }
                }
                if constexpr(split) {
                    for(u32 k = 0; k < K; ++k) { sum[k] = X::adds(sum[k], more[k]); }
                }
                // Only a sum below the mode's best can change anything.
                const V target = X::splat(eight ? best8.error : best6.error);
                V below = X::subs(target, sum[0]);
                for(u32 k = 1; k < K; ++k) { below = X::either(below, X::subs(target, sum[k])); }
                if(!X::any(below)) { return; }
                for(u32 k = 0; k < K; ++k) {
                    if(K > 1 && !X::any(X::subs(X::splat(eight ? best8.error : best6.error), sum[k]))) { continue; }
                    u32 low = 0;
                    const u32 base = job_base(job[k]) + X::first_least(sum[k], low);
                    if(eight) {
                        judge(base + job_d(job[k]), base, low);
                    } else {
                        judge(base, base + job_d(job[k]), low);
                    }
                }
            }

            // The 6-value mode's bound of each pixel in every byte, made when a narrow pass first needs it.
            struct Caps {
                u8 v[16][16];
            };
            Caps caps_;
            bool caps_ready = false;
            [[nodiscard]] auto caps() -> const Caps& {
                if(!caps_ready) {
                    for(u32 i = 0; i < 16; ++i) { std::memset(caps_.v[i], static_cast<int>(min_of(fixed6[i], 255)), 16); }
                    caps_ready = true;
                }
                return caps_;
            }

            // One queued chunk on the wide span table.
            void wide(bool eight, bool plain, Job job) {
                const u16* at = spans.wide + job_at(job);
                const u16* pad = past_end.v + lanes - job_count(job);
                U sum[vectors];
                for(u32 n = 0; n < vectors; ++n) { sum[n] = U::load_unaligned(pad + n * U::size); }
                if(plain) {
                    add_pixels<false>(at, offset, fixed6, sum);
                    add_pixels<false>(at, offset + 8, fixed6 + 8, sum);
                } else {
                    add_pixels<true>(at, offset, fixed6, sum);
                    add_pixels<true>(at, offset + 8, fixed6 + 8, sum);
                }
                // Only a sum below the mode's best can change anything (the best over both modes is no higher).
                if(!any_below(sum, eight ? best8.error : best6.error)) { return; }
                U least = sum[0];
                for(u32 n = 1; n < vectors; ++n) { least = xsimd::min(least, sum[n]); }
                const u16 low = xsimd::reduce_min(least);
                // The first lane at the minimum, from the byte mask of the lanes equal to it (two bits per lane).
                u64 hits = 0;
                for(u32 n = 0; n < vectors; ++n) {
                    const B equal = xsimd::bitwise_cast<u8>(xsimd::select(sum[n] == U(low), U(0xFFFF), U(0)));
                    hits |= static_cast<u64>((equal != B(0)).mask()) << (n * 2 * U::size);
                }
                const u32 base = job_base(job) + lowest_bit(hits) / 2;
                if(eight) {
                    judge(base + job_d(job), base, low);
                } else {
                    judge(base, base + job_d(job), low);
                }
            }

            // The pixels at the two ends of a region's range [l, h]: how many, and (6-value mode) what one costs at most
            // on the fixed 0 / max entries.
            struct Ends {
                u32 n_low = 0;
                u32 n_high = 0;
                u32 fixed_low = 0;
                u32 fixed_high = 0;
            };
            [[nodiscard]] auto count_of(u32 value) const -> u32 { return X::count(X::equal(bytes(), X::splat(value))); }
            [[nodiscard]] auto ends_of(u32 l, u32 h) const -> Ends {
                const auto fixed = [&](u32 x) { return min_of(x, max_value - x) * min_of(x, max_value - x); };
                return {.n_low = count_of(l), .n_high = count_of(h), .fixed_low = fixed(l), .fixed_high = fixed(h)};
            }

            // Whether every pair of span d = h - l - gap (gap > 0) costs at least the mode's best: then the pairs miss
            // the pixels at l or at h, or both, by gap together. A pixel at l below the base costs at least its
            // squared distance to it (every entry but the 6-value mode's fixed ones lies in [base, base + d]), and at
            // most its distance to the fixed entries in the 6-value mode. With a + c = gap the misses, n_low a^2 +
            // n_high c^2 is least at gap^2 n_low n_high / (n_low + n_high); in the 6-value mode a pair may also put
            // the pixels of one end on the fixed entries. Sums saturate at 65535, so only for a best up to that.
            [[nodiscard]] auto misses(bool eight, u32 gap, const Ends& e) const -> bool {
                const u32 target = eight ? best8.error : best6.error;
                if(target > 0xFFFF) { return false; }
                if(gap * gap * e.n_low * e.n_high < target * (e.n_low + e.n_high)) { return false; }
                return eight || (e.n_low * e.fixed_low >= target && e.n_high * e.fixed_high >= target);
            }

            // A Region around [l, h] in one mode (steps: 7 in the 8-value mode, 5 in the 6-value mode), as rows of
            // spans d ascending, each with the bases in ascending order. Pairs inside `inside` (a smaller region
            // around the same range that already ran) are skipped, and so are the rows that miss the pixels at the
            // range's ends by too much (misses; the first rows of the region, while they miss with the mode's best at
            // their turn).
            void region(bool eight, u32 l, u32 h, const Region& g, const Region* inside) {
                const i32 steps = eight ? 7 : 5;
                const auto span = static_cast<i32>(h - l);
                const auto low = static_cast<i32>(l);
                const auto high = static_cast<i32>(h);
                const Ends ends = ends_of(l, h);
                struct Bounds {
                    i32 in = 0;   // how far an endpoint may move inside
                    i32 out = 0;  // and outside
                    i32 d_lo = 1;
                    i32 d_hi = 0;
                    // The bases of span d: the low endpoint within [low - out, low + in], the high one (base + d)
                    // within [high - in, high + out].
                    [[nodiscard]] auto first(i32 lo_value, i32 hi_value, i32 d) const -> i32 { return max_i(lo_value - out, hi_value - in - d); }
                    [[nodiscard]] auto last(i32 lo_value, i32 hi_value, i32 d) const -> i32 { return min_i(lo_value + in, hi_value + out - d); }
                };
                const auto bounds = [&](const Region& r) {
                    // (q span + 4 steps - 1) / (4 steps), by constant divisors.
                    const auto quarters = [&](i32 q) {
                        const auto n = static_cast<u32>(q * span + 4 * steps - 1);
                        return static_cast<i32>(eight ? n / 28u : n / 20u) + r.margin;
                    };
                    Bounds b;
                    b.in = quarters(r.inset);
                    b.out = quarters(r.outset);
                    b.d_lo = max_i(eight ? 1 : 0, span - 2 * b.in);
                    b.d_hi = min_i(min_i(static_cast<i32>(max_value), span + quarters(r.extend)), span + 2 * b.out);
                    return b;
                };
                const Bounds outer = bounds(g);
                const Bounds inner = inside != nullptr ? bounds(*inside) : Bounds{};
                i32 d = outer.d_lo;
                while(d < span && misses(eight, static_cast<u32>(span - d), ends)) { ++d; }
                // Row d: every pair of span d whose base endpoint (e1 in the 8-value mode, e0 in the 6-value mode) lies
                // in [max(first_lo, first_hi - d), min(last_lo, last_hi - d)] (so both endpoints in [0, max_value]),
                // in ascending order of the base, in chunks of up to 16 bases, queued for flush. Lane l of a chunk
                // holds base c + l; pixel value x reads the span table's entry for x - (c + l), its squared distance
                // to the nearest entry of the palette at that base (sums saturate at 65535, above any error that can
                // win: the bounding box alone keeps every pixel within 19 of an entry).
                const i32 first_lo = max_i(low - outer.out, 0);
                const i32 first_hi = high - outer.in;
                const i32 last_lo = low + outer.in;
                const i32 last_hi = min_i(high + outer.out, static_cast<i32>(max_value));
                u32 n = 0;  // the chunks queued
                const auto push = [&](u32 row, i32 first, i32 last, i32 span_d) {
                    for(i32 c = first; c <= last; c += static_cast<i32>(chunk_lanes)) {
                        jobs[n] = job_of(row, c, span_d, min_i(static_cast<i32>(chunk_lanes), last - c + 1));
                        if(++n == capacity) {
                            queued = n;
                            flush(eight);
                            n = 0;
                        }
                    }
                };
                for(; d <= outer.d_hi; ++d) {
                    i32 first = max_i(first_lo, first_hi - d);
                    i32 last = min_i(last_lo, last_hi - d);
                    if(first > last) { continue; }
                    const u32 row = row_of(eight, static_cast<u32>(d));
                    if(d < inner.d_lo || d > inner.d_hi) {
                        push(row, first, last, d);
                        continue;
                    }
                    // The pairs of `inside` were judged before, so judging them again cannot change anything (only a
                    // strictly lower error replaces a pair). Trim them off either end; what is left in the middle is
                    // the gap, skipped only when that takes fewer chunks.
                    const i32 skip_first = inner.first(low, high, d);
                    const i32 skip_last = inner.last(low, high, d);
                    if(skip_first <= skip_last) {
                        if(skip_first <= first) { first = max_i(first, skip_last + 1); }
                        if(skip_last >= last) { last = min_i(last, skip_first - 1); }
                    }
                    if(first > last) { continue; }
                    const auto chunks = [](i32 count) { return (count + static_cast<i32>(chunk_lanes) - 1) / static_cast<i32>(chunk_lanes); };
                    const bool gap = skip_first <= skip_last && skip_first > first && skip_last < last &&
                                     chunks(skip_first - first) + chunks(last - skip_last) < chunks(last - first + 1);
                    push(row, first, gap ? skip_first - 1 : last, d);
                    if(gap) { push(row, skip_last + 1, last, d); }
                }
                queued = n;
                flush(eight);
            }

            // The 6-value regions: around the inner range, and around ranges that leave up to g.trim of the smallest
            // or largest distinct inner values to the fixed 0 / max entries (when that alone costs less than the best
            // error so far).
            void regions6(const Region& g, const Region* inside) {
                if(!has_inner()) { return; }
                // The g.trim + 1 smallest and largest distinct inner values, ascending / descending.
                constexpr u32 most = 3;
                u32 low[most] = {inner_lo, 256, 256};
                u32 top[most] = {inner_hi, 0, 0};
                const V8 bytes = this->bytes();
                const V8 zero = X::splat(0);
                const V8 top_value = X::splat(max_value);
                const V8 is_zero = X::equal(bytes, zero);
                const V8 is_top = X::equal(bytes, top_value);
                u32 n_low = 1;
                for(; n_low <= g.trim && n_low < most; ++n_low) {
                    // The least value above the last one, other than max_value.
                    const V8 out = X::either(X::equal(X::subs(bytes, X::splat(low[n_low - 1])), zero), is_top);
                    if(X::all(out)) { break; }
                    low[n_low] = X::least_of(X::either(bytes, out));
                }
                u32 n_high = 1;
                for(; n_high <= g.trim && n_high < most; ++n_high) {
                    // The largest value below the last one, other than 0.
                    const V8 out = X::either(X::equal(X::subs(X::splat(top[n_high - 1]), bytes), zero), is_zero);
                    if(X::all(out)) { break; }
                    top[n_high] = X::most_of(X::but(bytes, out));
                }
                const u32 inside_trim = inside != nullptr ? inside->trim : 0;
                for(u32 tl = 0; tl <= g.trim && tl < n_low; ++tl) {
                    for(u32 th = 0; tl + th <= g.trim && th < n_high; ++th) {
                        if(low[tl] > top[th]) { continue; }
                        u32 cost = 0;  // what the dropped values cost on the fixed 0 / max entries alone
                        if(tl + th != 0) {
                            // x for the values in (0, low), max_value - x for those in (top, max_value).
                            const V8 below = X::but(bytes, X::either(X::equal(X::subs(X::splat(low[tl]), bytes), zero), is_zero));
                            const V8 above = X::but(X::subs(top_value, bytes), X::either(X::equal(X::subs(bytes, X::splat(top[th])), zero), is_top));
                            cost = X::sum_squares(X::either(below, above));
                        }
                        if(cost >= best.error) { continue; }
                        region(false, low[tl], top[th], g, tl + th <= inside_trim ? inside : nullptr);
                    }
                }
            }

            // ---- Least squares and the hill climb ---------------------------------------------------------------

            // Least squares for the indices of a mode's best pair: the endpoints that minimise the squared error of
            // those indices, rounded down and up. Pixels on the 6-value mode's fixed 0 / max entries are left out.
            // Returns whether the mode's best pair improved.
            auto refine(bool eight) -> bool {
                SLOP_PROFILE(stage_refine);
                const Pair start = eight ? best8 : best6;
                if(start.error == none) { return false; }
                u8 p[8];
                palette(start.e0, start.e1, p);
                // Each pixel's nearest entry (ties to the lowest index): per entry 8 |x - p| + k = |8 x - 8 p| + k, whose
                // least value over k is the least distance and, among equal ones, the lowest k.
                H pk[8];
                for(u32 k = 0; k < 8; ++k) { pk[k] = H(static_cast<i16>(8 * p[k])); }
                const i16 steps = eight ? 7 : 5;  // t = weight of e1, out of steps
                I sa{0};                          // sum (steps - t)^2
                I sb{0};                          // sum (steps - t) t
                I sc{0};                          // sum t^2
                I sx{0};                          // sum (steps - t) v
                I sy{0};                          // sum t v
                for(u32 j = 0; j < HV; ++j) {
                    H key = xsimd::abs(x8[j] - pk[0]);
                    for(u32 k = 1; k < 8; ++k) { key = xsimd::min(key, xsimd::abs(x8[j] - pk[k]) + H(static_cast<i16>(k))); }
                    const H k = key & H(7);
                    H t = xsimd::select(k == H(1), H(steps), xsimd::max(k - H(1), H(0)));
                    H s = H(steps) - t;
                    if(!eight) {
                        // Pixels on the fixed 0 / max entries are left out.
                        const MH fixed = k >= H(6);
                        t = xsimd::select(fixed, H(0), t);
                        s = xsimd::select(fixed, H(0), s);
                    }
                    t = t & in16[j];
                    s = s & in16[j];
                    sa = Madd<Arch>::madd16_add(sa, Lanes::i(s), Lanes::i(s));
                    sb = Madd<Arch>::madd16_add(sb, Lanes::i(s), Lanes::i(t));
                    sc = Madd<Arch>::madd16_add(sc, Lanes::i(t), Lanes::i(t));
                    sx = Madd<Arch>::madd16_add(sx, Lanes::i(s), Lanes::i(x1[j]));
                    sy = Madd<Arch>::madd16_add(sy, Lanes::i(t), Lanes::i(x1[j]));
                }
                const i32 a = xsimd::reduce_add(sa);
                const i32 b = xsimd::reduce_add(sb);
                const i32 c = xsimd::reduce_add(sc);
                const i32 x = xsimd::reduce_add(sx);
                const i32 y = xsimd::reduce_add(sy);
                const i32 det = a * c - b * b;
                if(det == 0) { return false; }
                // e0 = steps (x c - y b) / det, e1 = steps (a y - b x) / det: integers up to about 1.6e8, divided in f32.
                const f32 q0 = static_cast<f32>(steps * (x * c - y * b)) / static_cast<f32>(det);
                const f32 q1 = static_cast<f32>(steps * (a * y - b * x)) / static_cast<f32>(det);
                const f32 limit = static_cast<f32>(max_value) + 1.0f;
                const auto floor_of = [limit](f32 q) {
                    const f32 clamped = q < -1.0f ? -1.0f : (q > limit ? limit : q);
                    const auto t = static_cast<i32>(clamped);  // truncates toward 0; floor below 0
                    return static_cast<f32>(t) > clamped ? t - 1 : t;
                };
                const i32 f0 = floor_of(q0);
                const i32 f1 = floor_of(q1);
                // The four candidates, clamped to [0, max_value], evaluated together and judged in this order.
                const auto m = static_cast<i32>(max_value);
                const auto clamp = [m](i32 e) { return e < 0 ? 0 : (e > m ? m : e); };
                const i32 c0[4] = {f0, f0 + 1, f0, f0 + 1};
                const i32 c1[4] = {f1, f1, f1 + 1, f1 + 1};
                i32 e0[slots];
                i32 e1[slots];
                for(u32 k = 0; k < slots; ++k) {
                    e0[k] = clamp(c0[k < 4 ? k : 0]);
                    e1[k] = clamp(c1[k < 4 ? k : 0]);
                }
                i32 error[slots];
                errors_of(e0, e1, 4, error);
                const u32 before = (eight ? best8 : best6).error;
                for(u32 k = 0; k < 4; ++k) { judge(static_cast<u32>(e0[k]), static_cast<u32>(e1[k]), static_cast<u32>(error[k])); }
                return (eight ? best8 : best6).error < before;
            }

            void refine_passes_of(bool eight, u32 passes) {
                for(u32 pass = 0; pass < passes; ++pass) {
                    if(!refine(eight)) { break; }
                }
            }

            // +-1 steps of either or both endpoints from the best pair, in a fixed order, while one lowers the error.
            void hill_climb() {
                SLOP_PROFILE(stage_hill_climb);
                static constexpr i32 moves[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {1, 1}, {-1, 1}, {1, -1}};
                const auto m = static_cast<i32>(max_value);
                for(u32 step = 0; step < hill_climb_steps; ++step) {
                    const Pair start = best;
                    // The moves that keep both endpoints in [0, max_value], evaluated together (the others as the start
                    // pair, unjudged), then judged in order.
                    i32 e0[slots];
                    i32 e1[slots];
                    bool valid[8];
                    for(u32 k = 0; k < slots; ++k) {
                        const auto& move = moves[k < 8 ? k : 0];
                        const i32 a = static_cast<i32>(start.e0) + move[0];
                        const i32 b = static_cast<i32>(start.e1) + move[1];
                        const bool in = a >= 0 && a <= m && b >= 0 && b <= m;
                        if(k < 8) { valid[k] = in; }
                        e0[k] = in ? a : static_cast<i32>(start.e0);
                        e1[k] = in ? b : static_cast<i32>(start.e1);
                    }
                    i32 error[slots];
                    errors_of(e0, e1, 8, error);
                    for(u32 k = 0; k < 8; ++k) {
                        if(valid[k]) { judge(static_cast<u32>(e0[k]), static_cast<u32>(e1[k]), static_cast<u32>(error[k])); }
                    }
                    if(best.error >= start.error) { break; }
                }
            }

            // ---- Stages ------------------------------------------------------------------------------------------
            // A search stage is its regions, its least-squares passes (8-value mode, then 6-value mode), then from High
            // on the hill climb; a block whose error is 0 after a stage stops there. Balanced alone runs its least
            // squares block-parallel, after the regions of every block of the chunk (ChannelKernel::search_refine). High
            // and Production run every stage of a block in one go: its stages read nearby rows of the span tables,
            // which then stay in the cache.

            void regions_of(u32 stage) {
                SLOP_PROFILE(stage_regions);
                const bool extreme = touches_extreme();
                // From High on, the pairs of the previous stage's regions are skipped.
                const Region* inside8 = stage == 0 ? nullptr : &region_of(stage - 1, true, true);
                const Region* inside6 = stage == 0 ? nullptr : &region_of(stage - 1, false, extreme);
                region(true, lo, hi, region_of(stage, true, true), inside8);
                regions6(region_of(stage, false, extreme), inside6);
            }

            // Whether the block is finished (its error is 0): later stages cannot improve it.
            auto stage(u32 s) -> bool {
                regions_of(s);
                refine_passes_of(true, refine_passes);
                refine_passes_of(false, refine_passes);
                if(s > 0) { hill_climb(); }
                return best.error == 0;
            }

            // pass 0: Balanced's regions; otherwise every stage up to the tier's (High, Production).
            void run(u32 pass, Tier tier) {
                prepare_rows();
                if(pass == 0) {
                    regions_of(0);
                    return;
                }
                if(stage(0) || stage(1) || tier < Tier::Production) { return; }
                static_cast<void>(stage(2));
            }
        };

        // A per-block pass of the search (Search::run) over a chunk's blocks that are not exact yet (block b is
        // pixels[16 b ..]). Unused by the AVX-512 kernels, which run the AVX2 kernel's.
        template<class Arch>
        [[maybe_unused]] void search_chunk_on(const u32* pixels, u32 n, u32 channel, const ChannelParams& params, const SpanTablePointers& spans, State& state, u32 pass) {
            for(u32 b = 0; b < n; ++b) {
                if(state.error[0][b] == 0) { continue; }
                Search<Arch> search{pixels + static_cast<std::size_t>(b) * 16, channel, params, spans, state, b};
                search.run(pass, params.tier);
                search.save(state, b);
            }
        }

        template<class Arch>
        void search_pass(const u32* pixels, u32 n, u32 channel, const ChannelParams& params, const SpanTablePointers& spans, State& state, u32 pass) {
#if SLOP_KERNEL_AVX2
            // The AVX-512 kernels run the AVX2 kernel's per-block passes (bc4.hpp: search_chunk_avx2).
            if constexpr(std::is_base_of_v<xsimd::avx512f, Arch>) {
                search_chunk_avx2(pixels, n, channel, params, spans, state, pass);
            } else {
                search_chunk_on<Arch>(pixels, n, channel, params, spans, state, pass);
            }
#else
            search_chunk_on<Arch>(pixels, n, channel, params, spans, state, pass);
#endif
        }

        // Balanced's least-squares passes on the chunk's blocks that are not exact yet, packed into the lanes.
        template<class Arch>
        void refine_pass(const u32* pixels, u32 n, u32 channel, const ChannelParams& params, State& state) {
            using Kernel = ChannelKernel<Arch>;
            constexpr u32 W = Kernel::W;
            u32 ids[chunk];
            u32 count = 0;
            for(u32 b = 0; b < n; ++b) {
                ids[count] = b;
                count += state.error[0][b] != 0 ? 1u : 0u;
            }
            for(u32 g = 0; g < count; g += W) {
                Kernel kernel{pixels, ids + g, count - g < W ? count - g : W, channel, params, false};
                kernel.restore(state);
                kernel.search_refine();
                kernel.save(state);
            }
        }

        // One chunk of n <= chunk blocks: block b is pixels[16 b ..] and goes to out + b * stride. C = 2 (BC5): the
        // channels `channel` and `channel` + 1, each block's two blocks side by side (store_pair), each channel with
        // its own State, exactly as two calls with C = 1 would.
        template<class Arch, u32 C>
        void encode_chunk(const u32* pixels, u32 n, u32 channel, const ChannelParams& params, const SpanTablePointers& spans, u8* out, std::size_t stride, State* state) {
            static_assert(C == 1 || C == 2);
            using Kernel = ChannelKernel<Arch>;
            constexpr u32 W = Kernel::W;
            const auto lanes_at = [n](u32 g) { return n - g < W ? n - g : W; };
            if(params.tier < Tier::Balanced) {
                for(u32 g = 0; g < n; g += W) {
                    Kernel a{pixels, g, lanes_at(g), channel, params};
                    a.front(params.tier);
                    if constexpr(C == 1) {
                        a.store(out, stride);
                    } else {
                        Kernel b{pixels, g, lanes_at(g), channel + 1, params};
                        b.front(params.tier);
                        Kernel::store_pair(a, b, out, stride);
                    }
                }
                return;
            }
            for(u32 g = 0; g < n; g += W) {
                for(u32 c = 0; c < C; ++c) {
                    Kernel kernel{pixels, g, lanes_at(g), channel + c, params};
                    kernel.front(params.tier);
                    kernel.save(state[c]);
                }
            }
            // The search (Search::run).
            for(u32 c = 0; c < C; ++c) {
                if(params.tier == Tier::Balanced) {
                    search_pass<Arch>(pixels, n, channel + c, params, spans, state[c], 0);
                    refine_pass<Arch>(pixels, n, channel + c, params, state[c]);
                } else {
                    search_pass<Arch>(pixels, n, channel + c, params, spans, state[c], 1);
                }
            }
            for(u32 g = 0; g < n; g += W) {
                Kernel a{pixels, g, lanes_at(g), channel, params, false};
                a.restore(state[0]);
                if constexpr(C == 1) {
                    a.store(out, stride);
                } else {
                    Kernel b{pixels, g, lanes_at(g), channel + 1, params, false};
                    b.restore(state[1]);
                    Kernel::store_pair(a, b, out, stride);
                }
            }
        }

        // C = 1: channel `channel` of each block to out + b * stride. C = 2 (BC5): channels 0 and 1, R's 8 bytes at
        // out + b * stride, G's after them.
        template<class Arch, u32 C = 1>
        void encode_channel_blocks_on(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride) {
            const SpanTablePointers spans = params.tier >= Tier::Balanced ? span_tables() : SpanTablePointers{};
            State state[C];
            for(u32 base = 0; base < count; base += chunk) {
                const u32 n = count - base < chunk ? count - base : chunk;
                encode_chunk<Arch, C>(pixels + static_cast<std::size_t>(base) * 16, n, channel, params, spans, out + static_cast<std::size_t>(base) * stride, stride, state);
            }
        }

        // BC2's alpha blocks: block b (pixels[16 b ..]) to out + b * stride.
        template<class Arch>
        void encode_bc2_alpha_blocks_on(const u32* pixels, u32 count, u8* out, std::size_t stride) {
            for(u32 b = 0; b < count; ++b) {
                Bytes<Arch>::bc2_alpha(Bytes<Arch>::channel_of(pixels + static_cast<std::size_t>(b) * 16, 3, false), out + static_cast<std::size_t>(b) * stride);
            }
        }

        template<class Arch>
        void encode_channel_pair_blocks_on(const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride) {
            encode_channel_blocks_on<Arch, 2>(pixels, count, 0, params, out, stride);
        }
    }
}

#undef SLOP_PROFILE
