#pragma once

// The BCn decoder on SIMD vectors: one block at a time, its 16 pixels in vector lanes (SSE4.2: a row of 4 per xmm,
// AVX2: two rows per ymm, AVX-512: the whole block in one zmm). It gives the scalar decoder's bytes (src/decode.cpp),
// so bcdec's (BC3's alpha rounded as BC4).
//
// This header is compiled once per instruction set (src/decode_kernel_<isa>.cpp, each with its own compiler flags), and
// src/decode.cpp runs the widest kernel the CPU supports; src/kernel_prelude.hpp has the rules that make that safe. So
// nothing here calls the scalar decoder's helpers: the palettes are worked out again below, with the same arithmetic.
//
// BC1-BC5: a pixel's index goes to its 32-bit lane (the index bits broadcast, then shifted by the lane's own amount:
// vpsrlvd, or on SSE4.2 a multiply by a power of two and one shift), and picks its palette entry: vpermd from the
// palette's words on AVX2 and AVX-512, pshufb from its bytes on SSE4.2. The channel palettes (BC4, BC5, BC3's alpha)
// are 8 lanes of the D3D weights at once.
//
// BC7: one function per mode, so every field sits at a constant bit position. The index bits are widened to the same
// width for every pixel (a 0 bit put back above each anchor index), and then read like BC1's. A pixel's endpoints come
// from its subset as a palette lookup, its weights from the weight table, and the interpolation
// a * (64 - w) + b * w + 32 >> 6 is pmaddubsw on the endpoints' bytes interleaved, with (64 - w, w) byte pairs.
//
// BC6H: one function per mode too. The header's runs of bits go to their fields, the few endpoints are worked out as
// the scalar decoder does (sign extension, transform, unquantize), and then each channel is 16 pixels of 32-bit lanes
// (xsimd batches): the interpolation, the 31/64 (31/32 signed) scaling, and for RGBA32F the half to float conversion,
// exact (subnormal halves through an integer to float conversion, so the CPU's denormal modes do not matter).

#include "kernel_prelude.hpp"

#include "bc6h_tables.hpp"
#include "bc7_tables.hpp"
#include "decode.hpp"

namespace slop::detail::decode {
    namespace {
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto load16(const u8* p) -> u32 {
            u16 v = 0;
            std::memcpy(&v, p, 2);
            return v;
        }

        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto load32(const u8* p) -> u32 {
            u32 v = 0;
            std::memcpy(&v, p, 4);
            return v;
        }

        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto load64(const u8* p) -> u64 {
            u64 v = 0;
            std::memcpy(&v, p, 8);
            return v;
        }

        // ---- BC1 colours (the scalar decoder's color_palette) ---------------------------------------------------------
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto word(u32 r, u32 g, u32 b, u32 a) -> u32 { return r | (g << 8) | (b << 16) | (a << 24); }

        // The 4 entries as RGBA words (R in the low byte). four_only: BC2 / BC3's colour, always the 4-colour mode.
        SLOP_KERNEL_FORCE_INLINE void color_palette(const u8* block, bool four_only, u32 (&palette)[4]) {
            const u32 c0 = load16(block);
            const u32 c1 = load16(block + 2);
            const u32 r0 = (c0 >> 11) & 31u;
            const u32 g0 = (c0 >> 5) & 63u;
            const u32 b0 = c0 & 31u;
            const u32 r1 = (c1 >> 11) & 31u;
            const u32 g1 = (c1 >> 5) & 63u;
            const u32 b1 = c1 & 31u;
            palette[0] = word(((r0 * 527) + 23) >> 6, ((g0 * 259) + 33) >> 6, ((b0 * 527) + 23) >> 6, 255);
            palette[1] = word(((r1 * 527) + 23) >> 6, ((g1 * 259) + 33) >> 6, ((b1 * 527) + 23) >> 6, 255);
            if(c0 > c1 || four_only) {
                palette[2] = word(((((2 * r0) + r1) * 351) + 61) >> 7, ((((2 * g0) + g1) * 2763) + 1039) >> 11, ((((2 * b0) + b1) * 351) + 61) >> 7, 255);
                palette[3] = word((((r0 + (2 * r1)) * 351) + 61) >> 7, (((g0 + (2 * g1)) * 2763) + 1039) >> 11, (((b0 + (2 * b1)) * 351) + 61) >> 7, 255);
            } else {
                palette[2] = word((((r0 + r1) * 1053) + 125) >> 8, (((g0 + g1) * 4145) + 1019) >> 11, (((b0 + b1) * 1053) + 125) >> 8, 255);
                palette[3] = 0;
            }
        }

        // ---- The channel palettes (BC4, BC5, BC3's alpha) -----------------------------------------------------------
        // Entry k = (a[k] * e0 + b[k] * e1 + add[k]) >> 16 (arithmetic), which is the scalar channel_palette: the
        // endpoints themselves (weight 65536), the D3D weights rounded (+32768), and the 6-value mode's fixed 0 / max
        // as an addend alone.
        struct ChannelWeights {
            alignas(32) i32 a[8];
            alignas(32) i32 b[8];
            alignas(32) i32 add[8];
        };

        constexpr i32 half = 32768;
        constexpr ChannelWeights weights8 = {
            {65536, 0, 56173, 46812, 37450, 28086, 18724, 9363},
            {0, 65536, 9363, 18724, 28086, 37450, 46812, 56173},
            {half, half, half, half, half, half, half, half},
        };
        constexpr ChannelWeights weights6_unorm = {
            {65536, 0, 52429, 39321, 26215, 13107, 0, 0},
            {0, 65536, 13107, 26215, 39321, 52429, 0, 0},
            {half, half, half, half, half, half, half, (255 * 65536) + half},
        };
        constexpr ChannelWeights weights6_snorm = {
            {65536, 0, 52429, 39321, 26215, 13107, 0, 0},
            {0, 65536, 13107, 26215, 39321, 52429, 0, 0},
            {half, half, half, half, half, half, (-127 * 65536) + half, (127 * 65536) + half},
        };

        // The endpoints of a channel block and the weights of its mode.
        struct ChannelEnds {
            i32 e0;
            i32 e1;
            const ChannelWeights* weights;
        };

        template<bool Signed>
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto channel_ends(const u8* block) -> ChannelEnds {
            i32 e0 = block[0];
            i32 e1 = block[1];
            if constexpr(Signed) {
                e0 = static_cast<i8>(block[0]);
                e1 = static_cast<i8>(block[1]);
                e0 = e0 < -127 ? -127 : e0;
                e1 = e1 < -127 ? -127 : e1;
            }
            const ChannelWeights* w = &weights8;
            if(e0 <= e1) { w = Signed ? &weights6_snorm : &weights6_unorm; }
            return {e0, e1, w};
        }

        // ---- Vector operations, one struct per instruction set (all with the same members) -------------------------
        // A kernel file defines SLOP_DECODE_KERNEL_<ISA> before it includes this header, which then has only its struct.
        // P: the 16 pixels as 32-bit lanes, pixel i (row-major) in lane i.
        //   indices<K, Mask>(h0, h1): lane i = (h >> (K * (i % 8))) & Mask, h = h0 for pixels 0-7, h1 for 8-15.
        //   colors(palette, idx): palette[idx] of 4 RGBA words.
        //   channel(ends) and channel_bytes<Shift>(table, idx): an 8-entry channel palette, then (entry & 0xFF) << Shift.
#if defined(SLOP_DECODE_KERNEL_SSE42)
        struct Sse {
            using arch = xsimd::sse4_2;
            static constexpr u32 n = 4;  // registers per P

            struct P {
                __m128i v[4];
            };

            template<u32 K, u32 Mask>
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto indices(u32 h0, u32 h1) -> P {
                // (h << (3K - K x)) >> 3K: the multiply shifts lane x left by its own amount.
                const __m128i scale = _mm_setr_epi32(1 << (3 * K), 1 << (2 * K), 1 << K, 1);
                const __m128i mask = _mm_set1_epi32(static_cast<i32>(Mask));
                const u32 rows[4] = {h0, h0 >> (4 * K), h1, h1 >> (4 * K)};
                P p;
                for(u32 r = 0; r < 4; ++r) {
                    p.v[r] = _mm_and_si128(_mm_srli_epi32(_mm_mullo_epi32(_mm_set1_epi32(static_cast<i32>(rows[r])), scale), 3 * K), mask);
                }
                return p;
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto colors(const u32 (&palette)[4], const P& idx) -> P {
                const __m128i table = _mm_setr_epi32(static_cast<i32>(palette[0]), static_cast<i32>(palette[1]), static_cast<i32>(palette[2]), static_cast<i32>(palette[3]));
                const __m128i spread = _mm_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
                const __m128i bytes = _mm_set1_epi32(0x03020100);
                P p;
                for(u32 r = 0; r < 4; ++r) {
                    const __m128i pick = _mm_add_epi8(_mm_shuffle_epi8(_mm_slli_epi32(idx.v[r], 2), spread), bytes);
                    p.v[r] = _mm_shuffle_epi8(table, pick);
                }
                return p;
            }

            struct Table {
                __m128i bytes;  // the 8 entries as bytes
            };

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto channel(const ChannelEnds& e) -> Table {
                const __m128i a = _mm_set1_epi32(e.e0);
                const __m128i b = _mm_set1_epi32(e.e1);
                const ChannelWeights& w = *e.weights;
                const auto lanes = [&](u32 at) {
                    const __m128i wa = _mm_load_si128(reinterpret_cast<const __m128i*>(w.a + at));
                    const __m128i wb = _mm_load_si128(reinterpret_cast<const __m128i*>(w.b + at));
                    const __m128i add = _mm_load_si128(reinterpret_cast<const __m128i*>(w.add + at));
                    const __m128i v = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(wa, a), _mm_mullo_epi32(wb, b)), add), 16);
                    return _mm_and_si128(v, _mm_set1_epi32(0xFF));
                };
                const __m128i words16 = _mm_packus_epi32(lanes(0), lanes(4));
                return {_mm_packus_epi16(words16, words16)};
            }

            template<u32 Shift>
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto channel_bytes(const Table& t, const P& idx) -> P {
                const __m128i zero_rest = _mm_set1_epi32(static_cast<i32>(0x80808000u));  // pshufb: bytes 1-3 to 0
                P p;
                for(u32 r = 0; r < 4; ++r) {
                    p.v[r] = _mm_shuffle_epi8(t.bytes, _mm_or_si128(idx.v[r], zero_rest));
                    if constexpr(Shift != 0) { p.v[r] = _mm_slli_epi32(p.v[r], Shift); }
                }
                return p;
            }

            template<u32 Shift>
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto shl(const P& a) -> P {
                P p;
                for(u32 r = 0; r < 4; ++r) { p.v[r] = _mm_slli_epi32(a.v[r], Shift); }
                return p;
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto either(const P& a, const P& b) -> P {
                P p;
                for(u32 r = 0; r < 4; ++r) { p.v[r] = _mm_or_si128(a.v[r], b.v[r]); }
                return p;
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto with(const P& a, u32 bits) -> P {
                P p;
                for(u32 r = 0; r < 4; ++r) { p.v[r] = _mm_or_si128(a.v[r], _mm_set1_epi32(static_cast<i32>(bits))); }
                return p;
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto splat(u32 v) -> P {
                P p;
                for(u32 r = 0; r < 4; ++r) { p.v[r] = _mm_set1_epi32(static_cast<i32>(v)); }
                return p;
            }

            // table[idx] of 16 bytes into each lane's low byte.
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto bytes_at(__m128i table, const P& idx) -> P {
                const __m128i zero_rest = _mm_set1_epi32(static_cast<i32>(0x80808000u));
                P p;
                for(u32 r = 0; r < 4; ++r) { p.v[r] = _mm_shuffle_epi8(table, _mm_or_si128(idx.v[r], zero_rest)); }
                return p;
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto sub_from(u32 c, const P& a) -> P {
                P p;
                for(u32 r = 0; r < 4; ++r) { p.v[r] = _mm_sub_epi32(_mm_set1_epi32(static_cast<i32>(c)), a.v[r]); }
                return p;
            }

            // Per byte channel: (a * (64 - w) + b * w + 32) >> 6, w's lane = (64 - wc, wc, 64 - wa, wa) as bytes (RGB, A).
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto interpolate(const P& a, const P& b, const P& w) -> P {
                const __m128i low = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 4, 5, 4, 5, 6, 7);
                const __m128i high = _mm_setr_epi8(8, 9, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 14, 15);
                const __m128i round = _mm_set1_epi16(32);
                P p;
                for(u32 r = 0; r < 4; ++r) {
                    const __m128i l = _mm_maddubs_epi16(_mm_unpacklo_epi8(a.v[r], b.v[r]), _mm_shuffle_epi8(w.v[r], low));
                    const __m128i h = _mm_maddubs_epi16(_mm_unpackhi_epi8(a.v[r], b.v[r]), _mm_shuffle_epi8(w.v[r], high));
                    p.v[r] = _mm_packus_epi16(_mm_srli_epi16(_mm_add_epi16(l, round), 6), _mm_srli_epi16(_mm_add_epi16(h, round), 6));
                }
                return p;
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto shuffle(const P& a, __m128i control) -> P {
                P p;
                for(u32 r = 0; r < 4; ++r) { p.v[r] = _mm_shuffle_epi8(a.v[r], control); }
                return p;
            }

            // BC6H: lo = R | G << 16 and hi = B | A << 16 per pixel, to RGBA16F pixels.
            SLOP_KERNEL_FORCE_INLINE static void store_halves(const P& lo, const P& hi, u8* out, usize pitch) {
                for(u32 r = 0; r < 4; ++r) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (r * pitch)), _mm_unpacklo_epi32(lo.v[r], hi.v[r]));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (r * pitch) + 16), _mm_unpackhi_epi32(lo.v[r], hi.v[r]));
                }
            }

            // BC6H: the bits of R, G, B and A as floats, to RGBA32F pixels (a 4 x 4 transpose per row).
            SLOP_KERNEL_FORCE_INLINE static void store_floats(const P& cr, const P& cg, const P& cb, const P& ca, u8* out, usize pitch) {
                for(u32 r = 0; r < 4; ++r) {
                    const __m128i t0 = _mm_unpacklo_epi32(cr.v[r], cg.v[r]);
                    const __m128i t1 = _mm_unpackhi_epi32(cr.v[r], cg.v[r]);
                    const __m128i t2 = _mm_unpacklo_epi32(cb.v[r], ca.v[r]);
                    const __m128i t3 = _mm_unpackhi_epi32(cb.v[r], ca.v[r]);
                    u8* row = out + (r * pitch);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(row), _mm_unpacklo_epi64(t0, t2));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(row + 16), _mm_unpackhi_epi64(t0, t2));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(row + 32), _mm_unpacklo_epi64(t1, t3));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(row + 48), _mm_unpackhi_epi64(t1, t3));
                }
            }

            SLOP_KERNEL_FORCE_INLINE static void store(const P& p, u8* out, usize pitch) {
                for(u32 r = 0; r < 4; ++r) { _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (r * pitch)), p.v[r]); }
            }
        };
#endif

#if defined(SLOP_DECODE_KERNEL_AVX2)
        struct Avx2 {
            using arch = xsimd::avx2;
            static constexpr u32 n = 2;

            struct P {
                __m256i v[2];  // rows 0-1, rows 2-3
            };

            template<u32 K, u32 Mask>
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto indices(u32 h0, u32 h1) -> P {
                const __m256i shifts = _mm256_setr_epi32(0, K, 2 * K, 3 * K, 4 * K, 5 * K, 6 * K, 7 * K);
                const __m256i mask = _mm256_set1_epi32(static_cast<i32>(Mask));
                return {{_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<i32>(h0)), shifts), mask),
                    _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<i32>(h1)), shifts), mask)}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto colors(const u32 (&palette)[4], const P& idx) -> P {
                const __m256i table = _mm256_broadcastsi128_si256(
                    _mm_setr_epi32(static_cast<i32>(palette[0]), static_cast<i32>(palette[1]), static_cast<i32>(palette[2]), static_cast<i32>(palette[3])));
                return {{_mm256_permutevar8x32_epi32(table, idx.v[0]), _mm256_permutevar8x32_epi32(table, idx.v[1])}};
            }

            struct Table {
                __m256i words;  // the 8 entries, & 0xFF
            };

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto channel(const ChannelEnds& e) -> Table {
                const ChannelWeights& w = *e.weights;
                const __m256i wa = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.a));
                const __m256i wb = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.b));
                const __m256i add = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.add));
                const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(wa, _mm256_set1_epi32(e.e0)), _mm256_mullo_epi32(wb, _mm256_set1_epi32(e.e1))), add);
                return {_mm256_and_si256(_mm256_srai_epi32(sum, 16), _mm256_set1_epi32(0xFF))};
            }

            template<u32 Shift>
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto channel_bytes(const Table& t, const P& idx) -> P {
                P p = {{_mm256_permutevar8x32_epi32(t.words, idx.v[0]), _mm256_permutevar8x32_epi32(t.words, idx.v[1])}};
                if constexpr(Shift != 0) { p = shl<Shift>(p); }
                return p;
            }

            template<u32 Shift>
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto shl(const P& a) -> P {
                return {{_mm256_slli_epi32(a.v[0], Shift), _mm256_slli_epi32(a.v[1], Shift)}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto either(const P& a, const P& b) -> P {
                return {{_mm256_or_si256(a.v[0], b.v[0]), _mm256_or_si256(a.v[1], b.v[1])}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto with(const P& a, u32 bits) -> P {
                const __m256i v = _mm256_set1_epi32(static_cast<i32>(bits));
                return {{_mm256_or_si256(a.v[0], v), _mm256_or_si256(a.v[1], v)}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto splat(u32 v) -> P {
                const __m256i x = _mm256_set1_epi32(static_cast<i32>(v));
                return {{x, x}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto bytes_at(__m128i table, const P& idx) -> P {
                const __m256i t = _mm256_broadcastsi128_si256(table);
                const __m256i zero_rest = _mm256_set1_epi32(static_cast<i32>(0x80808000u));
                return {{_mm256_shuffle_epi8(t, _mm256_or_si256(idx.v[0], zero_rest)), _mm256_shuffle_epi8(t, _mm256_or_si256(idx.v[1], zero_rest))}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto sub_from(u32 c, const P& a) -> P {
                const __m256i x = _mm256_set1_epi32(static_cast<i32>(c));
                return {{_mm256_sub_epi32(x, a.v[0]), _mm256_sub_epi32(x, a.v[1])}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto interpolate(const P& a, const P& b, const P& w) -> P {
                const __m256i low = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 4, 5, 4, 5, 6, 7));
                const __m256i high = _mm256_broadcastsi128_si256(_mm_setr_epi8(8, 9, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 14, 15));
                const __m256i round = _mm256_set1_epi16(32);
                P p;
                for(u32 h = 0; h < 2; ++h) {
                    const __m256i l = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(a.v[h], b.v[h]), _mm256_shuffle_epi8(w.v[h], low));
                    const __m256i u = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(a.v[h], b.v[h]), _mm256_shuffle_epi8(w.v[h], high));
                    p.v[h] = _mm256_packus_epi16(_mm256_srli_epi16(_mm256_add_epi16(l, round), 6), _mm256_srli_epi16(_mm256_add_epi16(u, round), 6));
                }
                return p;
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto shuffle(const P& a, __m128i control) -> P {
                const __m256i c = _mm256_broadcastsi128_si256(control);
                return {{_mm256_shuffle_epi8(a.v[0], c), _mm256_shuffle_epi8(a.v[1], c)}};
            }

            SLOP_KERNEL_FORCE_INLINE static void store_halves(const P& lo, const P& hi, u8* out, usize pitch) {
                for(u32 h = 0; h < 2; ++h) {
                    const __m256i l = _mm256_unpacklo_epi32(lo.v[h], hi.v[h]);  // pixels 0, 1 of each row
                    const __m256i u = _mm256_unpackhi_epi32(lo.v[h], hi.v[h]);  // pixels 2, 3
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (2 * h * pitch)), _mm256_permute2x128_si256(l, u, 0x20));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (((2 * h) + 1) * pitch)), _mm256_permute2x128_si256(l, u, 0x31));
                }
            }

            SLOP_KERNEL_FORCE_INLINE static void store_floats(const P& cr, const P& cg, const P& cb, const P& ca, u8* out, usize pitch) {
                for(u32 h = 0; h < 2; ++h) {
                    const __m256i t0 = _mm256_unpacklo_epi32(cr.v[h], cg.v[h]);
                    const __m256i t1 = _mm256_unpackhi_epi32(cr.v[h], cg.v[h]);
                    const __m256i t2 = _mm256_unpacklo_epi32(cb.v[h], ca.v[h]);
                    const __m256i t3 = _mm256_unpackhi_epi32(cb.v[h], ca.v[h]);
                    const __m256i px[4] = {_mm256_unpacklo_epi64(t0, t2), _mm256_unpackhi_epi64(t0, t2), _mm256_unpacklo_epi64(t1, t3), _mm256_unpackhi_epi64(t1, t3)};
                    for(u32 x = 0; x < 4; ++x) {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (2 * h * pitch) + (16 * x)), _mm256_castsi256_si128(px[x]));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (((2 * h) + 1) * pitch) + (16 * x)), _mm256_extracti128_si256(px[x], 1));
                    }
                }
            }

            SLOP_KERNEL_FORCE_INLINE static void store(const P& p, u8* out, usize pitch) {
                for(u32 h = 0; h < 2; ++h) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (2 * h * pitch)), _mm256_castsi256_si128(p.v[h]));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (((2 * h) + 1) * pitch)), _mm256_extracti128_si256(p.v[h], 1));
                }
            }
        };
#endif

#if defined(SLOP_DECODE_KERNEL_AVX512)
        struct Avx512 {
            using arch = xsimd::avx512bw;
            static constexpr u32 n = 1;

            struct P {
                __m512i v[1];
            };

            template<u32 K, u32 Mask>
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto indices(u32 h0, u32 h1) -> P {
                const __m512i shifts = _mm512_setr_epi32(0, K, 2 * K, 3 * K, 4 * K, 5 * K, 6 * K, 7 * K, 0, K, 2 * K, 3 * K, 4 * K, 5 * K, 6 * K, 7 * K);
                const __m512i h = _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(static_cast<i32>(h0)), _mm512_set1_epi32(static_cast<i32>(h1)));
                return {{_mm512_and_si512(_mm512_srlv_epi32(h, shifts), _mm512_set1_epi32(static_cast<i32>(Mask)))}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto colors(const u32 (&palette)[4], const P& idx) -> P {
                const __m512i table = _mm512_broadcast_i32x4(
                    _mm_setr_epi32(static_cast<i32>(palette[0]), static_cast<i32>(palette[1]), static_cast<i32>(palette[2]), static_cast<i32>(palette[3])));
                return {{_mm512_permutexvar_epi32(idx.v[0], table)}};
            }

            struct Table {
                __m512i words;  // the 8 entries in lanes 0-7, & 0xFF (the indices never reach lanes 8-15)
            };

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto channel(const ChannelEnds& e) -> Table {
                const ChannelWeights& w = *e.weights;
                const __m256i wa = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.a));
                const __m256i wb = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.b));
                const __m256i add = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.add));
                const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(wa, _mm256_set1_epi32(e.e0)), _mm256_mullo_epi32(wb, _mm256_set1_epi32(e.e1))), add);
                return {{_mm512_castsi256_si512(_mm256_and_si256(_mm256_srai_epi32(sum, 16), _mm256_set1_epi32(0xFF)))}};
            }

            template<u32 Shift>
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto channel_bytes(const Table& t, const P& idx) -> P {
                P p = {_mm512_permutexvar_epi32(idx.v[0], t.words)};
                if constexpr(Shift != 0) { p.v[0] = _mm512_slli_epi32(p.v[0], Shift); }
                return p;
            }

            template<u32 Shift>
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto shl(const P& a) -> P {
                return {{_mm512_slli_epi32(a.v[0], Shift)}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto either(const P& a, const P& b) -> P { return {{_mm512_or_si512(a.v[0], b.v[0])}}; }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto with(const P& a, u32 bits) -> P { return {{_mm512_or_si512(a.v[0], _mm512_set1_epi32(static_cast<i32>(bits)))}}; }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto splat(u32 v) -> P { return {{_mm512_set1_epi32(static_cast<i32>(v))}}; }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto bytes_at(__m128i table, const P& idx) -> P {
                return {{_mm512_shuffle_epi8(_mm512_broadcast_i32x4(table), _mm512_or_si512(idx.v[0], _mm512_set1_epi32(static_cast<i32>(0x80808000u))))}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto sub_from(u32 c, const P& a) -> P { return {{_mm512_sub_epi32(_mm512_set1_epi32(static_cast<i32>(c)), a.v[0])}}; }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto interpolate(const P& a, const P& b, const P& w) -> P {
                const __m512i low = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 4, 5, 4, 5, 6, 7));
                const __m512i high = _mm512_broadcast_i32x4(_mm_setr_epi8(8, 9, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 14, 15));
                const __m512i round = _mm512_set1_epi16(32);
                const __m512i l = _mm512_maddubs_epi16(_mm512_unpacklo_epi8(a.v[0], b.v[0]), _mm512_shuffle_epi8(w.v[0], low));
                const __m512i u = _mm512_maddubs_epi16(_mm512_unpackhi_epi8(a.v[0], b.v[0]), _mm512_shuffle_epi8(w.v[0], high));
                return {{_mm512_packus_epi16(_mm512_srli_epi16(_mm512_add_epi16(l, round), 6), _mm512_srli_epi16(_mm512_add_epi16(u, round), 6))}};
            }

            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE static auto shuffle(const P& a, __m128i control) -> P { return {{_mm512_shuffle_epi8(a.v[0], _mm512_broadcast_i32x4(control))}}; }

            SLOP_KERNEL_FORCE_INLINE static void store_halves(const P& lo, const P& hi, u8* out, usize pitch) {
                const __m512i l = _mm512_unpacklo_epi32(lo.v[0], hi.v[0]);
                const __m512i u = _mm512_unpackhi_epi32(lo.v[0], hi.v[0]);
                const __m512i rows01 = _mm512_shuffle_i64x2(l, u, 0x44);  // l0 l1 u0 u1
                const __m512i rows23 = _mm512_shuffle_i64x2(l, u, 0xEE);  // l2 l3 u2 u3
                const __m512i order = _mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7);  // l0 u0 l1 u1
                const __m512i a = _mm512_permutexvar_epi64(order, rows01);
                const __m512i b = _mm512_permutexvar_epi64(order, rows23);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm512_castsi512_si256(a));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + pitch), _mm512_extracti64x4_epi64(a, 1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (2 * pitch)), _mm512_castsi512_si256(b));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (3 * pitch)), _mm512_extracti64x4_epi64(b, 1));
            }

            SLOP_KERNEL_FORCE_INLINE static void store_floats(const P& cr, const P& cg, const P& cb, const P& ca, u8* out, usize pitch) {
                const __m512i t0 = _mm512_unpacklo_epi32(cr.v[0], cg.v[0]);
                const __m512i t1 = _mm512_unpackhi_epi32(cr.v[0], cg.v[0]);
                const __m512i t2 = _mm512_unpacklo_epi32(cb.v[0], ca.v[0]);
                const __m512i t3 = _mm512_unpackhi_epi32(cb.v[0], ca.v[0]);
                const __m512i px[4] = {_mm512_unpacklo_epi64(t0, t2), _mm512_unpackhi_epi64(t0, t2), _mm512_unpacklo_epi64(t1, t3), _mm512_unpackhi_epi64(t1, t3)};
                for(u32 x = 0; x < 4; ++x) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (16 * x)), _mm512_castsi512_si128(px[x]));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + pitch + (16 * x)), _mm512_extracti32x4_epi32(px[x], 1));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (2 * pitch) + (16 * x)), _mm512_extracti32x4_epi32(px[x], 2));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (3 * pitch) + (16 * x)), _mm512_extracti32x4_epi32(px[x], 3));
                }
            }

            SLOP_KERNEL_FORCE_INLINE static void store(const P& p, u8* out, usize pitch) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm512_castsi512_si128(p.v[0]));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + pitch), _mm512_extracti32x4_epi32(p.v[0], 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (2 * pitch)), _mm512_extracti32x4_epi32(p.v[0], 2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + (3 * pitch)), _mm512_extracti32x4_epi32(p.v[0], 3));
            }
        };
#endif

        // ---- The blocks -------------------------------------------------------------------------------------------------
        [[nodiscard]] constexpr auto is_channel_format(Format f) -> bool {
            return f == Format::BC4_UNORM || f == Format::BC4_SNORM || f == Format::BC5_UNORM || f == Format::BC5_SNORM;
        }

        // A block's 4 x 4 RGBA8 pixels, row y at out + y * pitch.
        template<typename O, Format F>
        SLOP_KERNEL_FORCE_INLINE void palette_block(const u8* block, u8* out, usize pitch) {
            using P = typename O::P;
            if constexpr(F == Format::BC1) {
                u32 palette[4];
                color_palette(block, false, palette);
                const u32 bits = load32(block + 4);
                O::store(O::colors(palette, O::template indices<2, 3>(bits & 0xFFFFu, bits >> 16)), out, pitch);
            } else if constexpr(F == Format::BC2 || F == Format::BC3) {
                u32 palette[4];
                color_palette(block + 8, true, palette);
                for(u32& c : palette) { c &= 0x00FFFFFFu; }
                const u32 bits = load32(block + 12);
                const P rgb = O::colors(palette, O::template indices<2, 3>(bits & 0xFFFFu, bits >> 16));
                if constexpr(F == Format::BC2) {
                    const P a = O::template indices<4, 15>(load32(block), load32(block + 4));  // 4 bits, times 17
                    O::store(O::either(rgb, O::either(O::template shl<24>(a), O::template shl<28>(a))), out, pitch);
                } else {
                    const u64 abits = load64(block) >> 16;
                    const P ai = O::template indices<3, 7>(static_cast<u32>(abits & 0xFFFFFFu), static_cast<u32>(abits >> 24));
                    O::store(O::either(rgb, O::template channel_bytes<24>(O::channel(channel_ends<false>(block)), ai)), out, pitch);
                }
            } else {
                static_assert(is_channel_format(F));
                constexpr bool is_signed = F == Format::BC4_SNORM || F == Format::BC5_SNORM;
                constexpr u32 one = (is_signed ? 127u : 255u) << 24;  // G and B are 0, A is 1
                const u64 rbits = load64(block) >> 16;
                const P ri = O::template indices<3, 7>(static_cast<u32>(rbits & 0xFFFFFFu), static_cast<u32>(rbits >> 24));
                const P r = O::template channel_bytes<0>(O::channel(channel_ends<is_signed>(block)), ri);
                if constexpr(F == Format::BC4_UNORM || F == Format::BC4_SNORM) {
                    O::store(O::with(r, one), out, pitch);
                } else {
                    const u64 gbits = load64(block + 8) >> 16;
                    const P gi = O::template indices<3, 7>(static_cast<u32>(gbits & 0xFFFFFFu), static_cast<u32>(gbits >> 24));
                    const P g = O::template channel_bytes<8>(O::channel(channel_ends<is_signed>(block + 8)), gi);
                    O::store(O::with(O::either(r, g), one), out, pitch);
                }
            }
        }


        // ---- BC7 --------------------------------------------------------------------------------------------------------
        // The tables of bc7_tables.hpp and common.hpp, copied at compile time into plain arrays (kernel code reads no
        // std::array at run time).
        struct Bc7Tables {
            u16 one[4][64];      // [subsets]: the pixels of subset 1 (2 subsets) or of subset 1 of 3
            u16 two[64];         // 3 subsets: the pixels of subset 2
            u8 anchor[4][64];    // [subsets]: subset 1's anchor
            u8 anchor2[64];      // 3 subsets: subset 2's anchor
            alignas(16) u8 weights[5][16];  // [index bits]: the weights out of 64
            alignas(16) u8 rotation[4][16];  // pshufb controls: alpha swapped with R, G or B
        };

        constexpr Bc7Tables bc7_tables = [] {
            Bc7Tables t{};
            for(u32 p = 0; p < 64; ++p) {
                t.one[2][p] = bc7::partitions2[p];
                t.one[3][p] = bc7::partitions3[0][p];
                t.two[p] = bc7::partitions3[1][p];
                t.anchor[2][p] = bc7::anchors2[p];
                t.anchor[3][p] = bc7::anchors3[0][p];
                t.anchor2[p] = bc7::anchors3[1][p];
            }
            for(u32 k = 0; k < 4; ++k) { t.weights[2][k] = static_cast<u8>(bc7::weights2[k]); }
            for(u32 k = 0; k < 8; ++k) { t.weights[3][k] = static_cast<u8>(weights3[k]); }
            for(u32 k = 0; k < 16; ++k) { t.weights[4][k] = static_cast<u8>(weights4[k]); }
            for(u32 r = 0; r < 4; ++r) {
                for(u32 i = 0; i < 16; ++i) {
                    u32 c = i % 4;
                    if(r != 0 && c == 3) {
                        c = r - 1;
                    } else if(r != 0 && c == r - 1) {
                        c = 3;
                    }
                    t.rotation[r][i] = static_cast<u8>(((i / 4) * 4) + c);
                }
            }
            return t;
        }();

        // The lowest set bit of a nonzero byte.
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto lowest_bit(u32 x) -> u32 {
#if defined(__GNUC__) || defined(__clang__)
            return static_cast<u32>(__builtin_ctz(x));
#else
            unsigned long index = 0;
            _BitScanForward(&index, x);
            return static_cast<u32>(index);
#endif
        }

        // count (< 64) bits of the 128-bit block from bit pos, the first one lowest.
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto bits_at(u64 lo, u64 hi, u32 pos, u32 count) -> u64 {
            u64 v = 0;
            if(pos >= 64) {
                v = hi >> (pos - 64);
            } else if(pos == 0) {
                v = lo;
            } else {
                v = (lo >> pos) | (hi << (64 - pos));
            }
            return v & ((u64{1} << count) - 1u);
        }

        // A 0 bit put in at bit pos, the bits from pos up moved one higher.
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto insert_zero(u64 v, u32 pos) -> u64 { return (v & ((u64{1} << pos) - 1u)) | ((v >> pos) << (pos + 1)); }

        // A field of n bits (the p-bit included) widened to 8 bits: its top bits repeated below it.
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto expand_bits(u32 v, u32 n) -> u32 {
            v <<= 8 - n;
            return v | (v >> n);
        }

        // The per-pixel lanes of an index stream widened to Bits per pixel.
        template<typename O, u32 Bits>
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto stream_lanes(u64 widened) -> typename O::P {
            constexpr u64 low_mask = (u64{1} << (8 * Bits)) - 1u;
            return O::template indices<Bits, (1u << Bits) - 1u>(static_cast<u32>(widened & low_mask), static_cast<u32>(widened >> (8 * Bits)));
        }

        // The (64 - w, w) byte pairs of a lane's weights: RGB's, then A's.
        template<typename O>
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto weight_pairs(const typename O::P& wc, const typename O::P& wa) -> typename O::P {
            const typename O::P c = O::either(O::sub_from(64, wc), O::template shl<8>(wc));
            const typename O::P a = O::either(O::sub_from(64, wa), O::template shl<8>(wa));
            return O::either(c, O::template shl<16>(a));
        }

        template<typename O, u32 M>
        SLOP_KERNEL_FORCE_INLINE void bc7_mode(const u8* block, u8* out, usize pitch) {
            using P = typename O::P;
            constexpr bc7::Mode mode = bc7::modes[M];
            constexpr u32 subsets = mode.subsets;
            constexpr u32 endpoints = 2 * subsets;
            constexpr u32 cb = mode.color_bits;
            constexpr u32 ab = mode.alpha_bits;
            constexpr u32 ib = mode.index_bits;
            constexpr u32 ib2 = mode.index2_bits;
            constexpr u32 pbit_count = mode.pbits == bc7::PBits::Unique ? endpoints : (mode.pbits == bc7::PBits::Shared ? subsets : 0);
            constexpr u32 at_partition = M + 1;
            constexpr u32 at_rotation = at_partition + mode.partition_bits;
            constexpr u32 at_isel = at_rotation + mode.rotation_bits;
            constexpr u32 at_color = at_isel + mode.isel_bits;
            constexpr u32 at_alpha = at_color + (3 * endpoints * cb);
            constexpr u32 at_pbits = at_alpha + (endpoints * ab);
            constexpr u32 at_index = at_pbits + pbit_count;
            constexpr u32 index_length = (16 * ib) - subsets;
            constexpr u32 at_index2 = at_index + index_length;
            constexpr u32 index2_length = ib2 == 0 ? 0 : (16 * ib2) - 1;
            static_assert(at_index2 + index2_length == 128);

            const u64 lo = load64(block);
            const u64 hi = load64(block + 8);
            const u32 partition = static_cast<u32>(bits_at(lo, hi, at_partition, mode.partition_bits));
            const u32 rotation = static_cast<u32>(bits_at(lo, hi, at_rotation, mode.rotation_bits));
            const u32 isel = static_cast<u32>(bits_at(lo, hi, at_isel, mode.isel_bits));

            // The endpoints, widened to 8 bits, as RGBA words: ends[0][s], ends[1][s] for subset s.
            u32 e[6][4] = {};
            for(u32 c = 0; c < 3; ++c) {
                for(u32 j = 0; j < endpoints; ++j) { e[j][c] = static_cast<u32>(bits_at(lo, hi, at_color + (((c * endpoints) + j) * cb), cb)); }
            }
            for(u32 j = 0; j < endpoints; ++j) { e[j][3] = static_cast<u32>(bits_at(lo, hi, at_alpha + (j * ab), ab)); }
            constexpr u32 pbit = pbit_count == 0 ? 0 : 1;
            for(u32 j = 0; j < endpoints; ++j) {
                if constexpr(pbit_count != 0) {
                    const u32 p = static_cast<u32>(bits_at(lo, hi, at_pbits + (mode.pbits == bc7::PBits::Unique ? j : j / 2), 1));
                    for(u32& v : e[j]) { v = (v << 1) | p; }
                }
                for(u32 c = 0; c < 3; ++c) { e[j][c] = expand_bits(e[j][c], cb + pbit); }
                e[j][3] = ab == 0 ? 255u : expand_bits(e[j][3], ab + pbit);
            }
            u32 ends[2][4] = {};
            for(u32 s = 0; s < subsets; ++s) {
                for(u32 k = 0; k < 2; ++k) { ends[k][s] = word(e[(2 * s) + k][0], e[(2 * s) + k][1], e[(2 * s) + k][2], e[(2 * s) + k][3]); }
            }

            // The indices, every pixel's widened to ib bits (a 0 put back above each anchor's).
            u64 stream = bits_at(lo, hi, at_index, index_length);
            stream = insert_zero(stream, ib - 1);
            if constexpr(subsets == 2) {
                stream = insert_zero(stream, (bc7_tables.anchor[2][partition] * ib) + ib - 1);
            } else if constexpr(subsets == 3) {
                const u32 a1 = bc7_tables.anchor[3][partition];
                const u32 a2 = bc7_tables.anchor2[partition];
                const u32 first = a1 < a2 ? a1 : a2;
                const u32 second = a1 < a2 ? a2 : a1;
                stream = insert_zero(stream, (first * ib) + ib - 1);
                stream = insert_zero(stream, (second * ib) + ib - 1);
            }
            const __m128i table = _mm_load_si128(reinterpret_cast<const __m128i*>(bc7_tables.weights[ib]));
            P wc = O::bytes_at(table, stream_lanes<O, ib>(stream));
            P wa = wc;
            if constexpr(ib2 != 0) {
                const u64 stream2 = insert_zero(bits_at(lo, hi, at_index2, index2_length), ib2 - 1);
                const P w2 = O::bytes_at(_mm_load_si128(reinterpret_cast<const __m128i*>(bc7_tables.weights[ib2])), stream_lanes<O, ib2>(stream2));
                if(isel == 0) {
                    wa = w2;
                } else {
                    wc = w2;
                }
            }
            const P w = weight_pairs<O>(wc, wa);

            P a;
            P b;
            if constexpr(subsets == 1) {
                a = O::splat(ends[0][0]);
                b = O::splat(ends[1][0]);
            } else {
                const u32 one = bc7_tables.one[subsets][partition];
                P subset = O::template indices<1, 1>(one & 0xFFu, one >> 8);
                if constexpr(subsets == 3) {
                    const u32 two = bc7_tables.two[partition];
                    subset = O::either(subset, O::template shl<1>(O::template indices<1, 1>(two & 0xFFu, two >> 8)));
                }
                a = O::colors(ends[0], subset);
                b = O::colors(ends[1], subset);
            }
            P px = O::interpolate(a, b, w);
            if constexpr(mode.rotation_bits != 0) {
                if(rotation != 0) { px = O::shuffle(px, _mm_load_si128(reinterpret_cast<const __m128i*>(bc7_tables.rotation[rotation]))); }
            }
            O::store(px, out, pitch);
        }

        template<typename O>
        SLOP_KERNEL_FORCE_INLINE void bc7_block(const u8* block, u8* out, usize pitch) {
            if(block[0] == 0) {
                O::store(O::splat(0), out, pitch);  // no mode bit: transparent black
                return;
            }
            switch(lowest_bit(block[0])) {
            case 0: bc7_mode<O, 0>(block, out, pitch); break;
            case 1: bc7_mode<O, 1>(block, out, pitch); break;
            case 2: bc7_mode<O, 2>(block, out, pitch); break;
            case 3: bc7_mode<O, 3>(block, out, pitch); break;
            case 4: bc7_mode<O, 4>(block, out, pitch); break;
            case 5: bc7_mode<O, 5>(block, out, pitch); break;
            case 6: bc7_mode<O, 6>(block, out, pitch); break;
            default: bc7_mode<O, 7>(block, out, pitch); break;
            }
        }


        // ---- BC6H -------------------------------------------------------------------------------------------------------
        // bc6h_tables.hpp's modes, layout and shapes as plain arrays (kernel code reads no std::array at run time).
        struct Bc6hMode {
            u32 regions = 0;
            u32 base = 0;
            u32 delta[3] = {};
            bool transformed = false;
            u32 run_count = 0;
            u8 field[24] = {};
            u8 lsb[24] = {};
            u8 count[24] = {};
            u8 at[24] = {};
            bool reversed[24] = {};
        };

        struct Bc6hTables {
            Bc6hMode mode[bc6h::mode_count] = {};
            u8 mode_of[32] = {};  // the mode of the first 5 bits; 0xFF: reserved
            u16 shapes[bc6h::shape_count] = {};
            u8 anchor[bc6h::shape_count] = {};
        };

        constexpr u8 bc6h_reserved = 0xFF;

        constexpr Bc6hTables bc6h_tables = [] {
            Bc6hTables t;
            for(u32 m = 0; m < bc6h::mode_count; ++m) {
                const bc6h::Mode& mode = bc6h::modes[m];
                Bc6hMode& d = t.mode[m];
                d.regions = mode.regions;
                d.base = mode.base_bits;
                for(u32 c = 0; c < 3; ++c) { d.delta[c] = mode.delta_bits[c]; }
                d.transformed = mode.transformed;
                d.run_count = mode.run_count;
                for(u32 r = 0; r < mode.run_count; ++r) {
                    d.field[r] = mode.runs[r].field;
                    d.lsb[r] = mode.runs[r].lsb;
                    d.count[r] = mode.runs[r].count;
                    d.reversed[r] = mode.runs[r].reversed;
                    d.at[r] = bc6h::layout.run[m][r];
                }
            }
            for(u32 c = 0; c < 32; ++c) {
                t.mode_of[c] = bc6h_reserved;
                for(u32 m = 0; m < bc6h::mode_count; ++m) {
                    const bc6h::Mode& mode = bc6h::modes[m];
                    const u32 mask = (1u << mode.code_bits) - 1u;
                    if((c & mask) == mode.code && (mode.code_bits == 5 || (c & 3u) < 2u)) { t.mode_of[c] = static_cast<u8>(m); }
                }
            }
            for(u32 k = 0; k < bc6h::shape_count; ++k) {
                t.shapes[k] = bc6h::shapes[k];
                t.anchor[k] = bc6h::anchor2[k];
            }
            return t;
        }();
        static_assert(bc6h_tables.mode_of[0x13] == bc6h_reserved && bc6h_tables.mode_of[0x1F] == bc6h_reserved && bc6h_tables.mode_of[0x04] == 0);

        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto reverse_bits(u32 v, u32 count) -> u32 {
            u32 r = 0;
            for(u32 i = 0; i < count; ++i) { r |= ((v >> i) & 1u) << (count - 1 - i); }
            return r;
        }

        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto sign_extend(i32 v, u32 bits) -> i32 {
            const u32 shift = 32 - bits;
            return static_cast<i32>(static_cast<u32>(v) << shift) >> shift;
        }

        // Endpoint field -> 16-bit intermediate, as the scalar decoder (bcdec / D3D).
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto unquantize(i32 q, u32 bits, bool is_signed) -> i32 {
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

        template<typename O>
        using Lanes = xsimd::batch<i32, typename O::arch>;

        // RGBA32F bits of halves in 32-bit lanes (half_to_float of src/half.hpp, exact).
        template<typename O>
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto half_bits_to_float_bits(Lanes<O> h) -> Lanes<O> {
            using L = Lanes<O>;
            const L sign = (h & L(0x8000)) << 16;
            const L exponent = (h >> 10) & L(0x1F);
            L normal = ((h & L(0x7FFF)) << 13) + L(112 << 23);
            normal = xsimd::select(exponent == L(0x1F), normal | L(0x7F800000), normal);  // inf / NaN
            const L subnormal = xsimd::bitwise_cast<i32>(xsimd::to_float(h & L(0x3FF)) * xsimd::batch<f32, typename O::arch>(0x1p-24f));
            return xsimd::select(exponent == L(0), subnormal, normal) | sign;
        }

        template<typename O, bool Signed, u32 M>
        SLOP_KERNEL_FORCE_INLINE void bc6h_mode(u64 lo, u64 hi, bool floats, u8* out, usize pitch) {
            using P = typename O::P;
            using L = Lanes<O>;
            constexpr const Bc6hMode& mode = bc6h_tables.mode[M];
            constexpr bool two = mode.regions == 2;
            constexpr u32 endpoints = 2 * mode.regions;

            // The fields from their runs: endpoint * 3 + channel, then the shape.
            i32 field[13] = {};
            for(u32 r = 0; r < mode.run_count; ++r) {
                u32 v = static_cast<u32>(bits_at(lo, hi, mode.at[r], mode.count[r]));
                if(mode.reversed[r]) { v = reverse_bits(v, mode.count[r]); }
                field[mode.field[r]] |= static_cast<i32>(v << mode.lsb[r]);
            }

            // Absolute endpoints (bcdec's order of sign extension and transform), then unquantized.
            i32 e[4][3] = {};
            for(u32 c = 0; c < 3; ++c) {
                for(u32 i = 0; i < endpoints; ++i) { e[i][c] = field[(i * 3) + c]; }
                if constexpr(Signed) { e[0][c] = sign_extend(e[0][c], mode.base); }
                if constexpr(mode.transformed || Signed) {
                    for(u32 i = 1; i < endpoints; ++i) { e[i][c] = sign_extend(e[i][c], mode.delta[c]); }
                }
                if constexpr(mode.transformed) {
                    for(u32 i = 1; i < endpoints; ++i) {
                        e[i][c] = (e[i][c] + e[0][c]) & static_cast<i32>((1u << mode.base) - 1u);
                        if constexpr(Signed) { e[i][c] = sign_extend(e[i][c], mode.base); }
                    }
                }
                for(u32 i = 0; i < endpoints; ++i) { e[i][c] = unquantize(e[i][c], mode.base, Signed); }
            }

            // The weights: 4-bit indices with one region, 3-bit with two; each anchor's has one bit less.
            P w;
            P region = O::splat(0);
            if constexpr(two) {
                const u32 shape = static_cast<u32>(field[bc6h::field_d]);
                u64 stream = insert_zero(bits_at(lo, hi, 82, 46), 2);
                stream = insert_zero(stream, (bc6h_tables.anchor[shape] * 3u) + 2);
                w = O::bytes_at(_mm_load_si128(reinterpret_cast<const __m128i*>(bc7_tables.weights[3])), stream_lanes<O, 3>(stream));
                const u32 mask = bc6h_tables.shapes[shape];
                region = O::template indices<1, 1>(mask & 0xFFu, mask >> 8);
            } else {
                const u64 stream = insert_zero(bits_at(lo, hi, 65, 63), 3);
                w = O::bytes_at(_mm_load_si128(reinterpret_cast<const __m128i*>(bc7_tables.weights[4])), stream_lanes<O, 4>(stream));
            }

            // Per channel: (a * (64 - w) + b * w + 32) >> 6 as (a * 64 + (b - a) * w + 32) >> 6, then the scaling.
            P ch[3];
            for(u32 c = 0; c < 3; ++c) {
                for(u32 k = 0; k < O::n; ++k) {
                    const L wk(w.v[k]);
                    L a(e[0][c]);
                    L b(e[1][c]);
                    if constexpr(two) {
                        const auto in_one = L(region.v[k]) != L(0);
                        a = xsimd::select(in_one, L(e[2][c]), a);
                        b = xsimd::select(in_one, L(e[3][c]), b);
                    }
                    const L v = ((a << 6) + ((b - a) * wk) + L(32)) >> 6;
                    L h;
                    if constexpr(Signed) {
                        const L m = (xsimd::abs(v) * L(31)) >> 5;
                        h = m | xsimd::select((v < L(0)) & (m != L(0)), L(0x8000), L(0));
                    } else {
                        h = (v * L(31)) >> 6;
                    }
                    ch[c].v[k] = h;
                }
            }
            if(floats) {
                for(u32 c = 0; c < 3; ++c) {
                    for(u32 k = 0; k < O::n; ++k) { ch[c].v[k] = half_bits_to_float_bits<O>(L(ch[c].v[k])); }
                }
                O::store_floats(ch[0], ch[1], ch[2], O::splat(0x3F800000u), out, pitch);
            } else {
                O::store_halves(O::either(ch[0], O::template shl<16>(ch[1])), O::with(ch[2], 0x3C00u << 16), out, pitch);
            }
        }

        template<typename O, bool Signed>
        SLOP_KERNEL_FORCE_INLINE void bc6h_block(const u8* block, bool floats, u8* out, usize pitch) {
            const u64 lo = load64(block);
            const u64 hi = load64(block + 8);
            switch(bc6h_tables.mode_of[lo & 31u]) {
            case 0: bc6h_mode<O, Signed, 0>(lo, hi, floats, out, pitch); break;
            case 1: bc6h_mode<O, Signed, 1>(lo, hi, floats, out, pitch); break;
            case 2: bc6h_mode<O, Signed, 2>(lo, hi, floats, out, pitch); break;
            case 3: bc6h_mode<O, Signed, 3>(lo, hi, floats, out, pitch); break;
            case 4: bc6h_mode<O, Signed, 4>(lo, hi, floats, out, pitch); break;
            case 5: bc6h_mode<O, Signed, 5>(lo, hi, floats, out, pitch); break;
            case 6: bc6h_mode<O, Signed, 6>(lo, hi, floats, out, pitch); break;
            case 7: bc6h_mode<O, Signed, 7>(lo, hi, floats, out, pitch); break;
            case 8: bc6h_mode<O, Signed, 8>(lo, hi, floats, out, pitch); break;
            case 9: bc6h_mode<O, Signed, 9>(lo, hi, floats, out, pitch); break;
            case 10: bc6h_mode<O, Signed, 10>(lo, hi, floats, out, pitch); break;
            case 11: bc6h_mode<O, Signed, 11>(lo, hi, floats, out, pitch); break;
            case 12: bc6h_mode<O, Signed, 12>(lo, hi, floats, out, pitch); break;
            case 13: bc6h_mode<O, Signed, 13>(lo, hi, floats, out, pitch); break;
            default: {
                // A reserved mode: RGB 0, A 1.
                const typename O::P zero = O::splat(0);
                if(floats) {
                    O::store_floats(zero, zero, zero, O::splat(0x3F800000u), out, pitch);
                } else {
                    O::store_halves(zero, O::splat(0x3C00u << 16), out, pitch);
                }
                break;
            }
            }
        }

        template<typename O, Format F>
        void blocks_of(const u8* blocks, u32 count, bool floats, u8* out, usize pitch) {
            constexpr usize block_bytes = (F == Format::BC1 || F == Format::BC4_UNORM || F == Format::BC4_SNORM) ? 8 : 16;
            for(u32 k = 0; k < count; ++k) {
                if constexpr(F == Format::BC6H_UF16 || F == Format::BC6H_SF16) {
                    bc6h_block<O, F == Format::BC6H_SF16>(blocks + (k * block_bytes), floats, out + (static_cast<usize>(k) * (floats ? 64 : 32)), pitch);
                } else if constexpr(F == Format::BC7) {
                    bc7_block<O>(blocks + (k * block_bytes), out + (static_cast<usize>(k) * 16), pitch);
                } else {
                    palette_block<O, F>(blocks + (k * block_bytes), out + (static_cast<usize>(k) * 16), pitch);
                }
            }
        }

        // The kernel: count whole blocks of one block row, block k to out + 16 k * pixel size, rows pitch apart.
        template<typename O>
        void decode_blocks_on(Format format, PixelType type, const u8* blocks, u32 count, u8* out, usize pitch) {
            const bool floats = type == PixelType::RGBA32_FLOAT;
            switch(format) {
            case Format::BC1: blocks_of<O, Format::BC1>(blocks, count, floats, out, pitch); break;
            case Format::BC2: blocks_of<O, Format::BC2>(blocks, count, floats, out, pitch); break;
            case Format::BC3: blocks_of<O, Format::BC3>(blocks, count, floats, out, pitch); break;
            case Format::BC4_UNORM: blocks_of<O, Format::BC4_UNORM>(blocks, count, floats, out, pitch); break;
            case Format::BC4_SNORM: blocks_of<O, Format::BC4_SNORM>(blocks, count, floats, out, pitch); break;
            case Format::BC5_UNORM: blocks_of<O, Format::BC5_UNORM>(blocks, count, floats, out, pitch); break;
            case Format::BC5_SNORM: blocks_of<O, Format::BC5_SNORM>(blocks, count, floats, out, pitch); break;
            case Format::BC6H_UF16: blocks_of<O, Format::BC6H_UF16>(blocks, count, floats, out, pitch); break;
            case Format::BC6H_SF16: blocks_of<O, Format::BC6H_SF16>(blocks, count, floats, out, pitch); break;
            case Format::BC7: blocks_of<O, Format::BC7>(blocks, count, floats, out, pitch); break;
            }
        }
    }
}
