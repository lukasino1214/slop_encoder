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
// The work comes in passes over chunks of up to 256 blocks (encode_chunk):
//   - The front: Realtime and Fast, one block per lane of i32 vectors (ChannelKernel). The pixels are SWAR pairs,
//     pixel i in the low and pixel i + 8 in the high half of a lane, so the distances and their squares are 16-bit
//     operations and multiply-adds (madd16): a palette entry is one madd16, and a pixel pair's distance to it three
//     16-bit operations.
//   - The search: Balanced, High and Production, for the blocks whose error is not 0 yet. Its regions run one block at
//     a time (Search): rows of pairs with the same span d, the base endpoints in vector lanes (u16), and each pixel's
//     error along a row is one row of the span tables (bc4.hpp) read at an offset, two operations per pixel and chunk
//     of bases. Balanced's least squares then run on those blocks packed into the lanes, as Fast's do (one block's
//     least squares are a chain of dependent steps). From High on, a block runs every stage in one go instead, its
//     least squares too (the indices with the 16 pixels in vector lanes), as its stages read nearby rows of the span
//     tables, which then stay in the cache. The least-squares and hill climb candidates of one block are evaluated
//     together, one per lane, then judged in order. The AVX-512 kernels run the AVX2 kernel's per-block search: its
//     rows and candidate sets are short, and a 512-bit vector only half used costs as much as a full one.
//   - The store: the winner's indices, one block per lane again.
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
            // acc + madd16(a, b): one vpdpwssd with AVX-512 VNNI.
            [[nodiscard]] static auto madd16_add(const I& acc, const I& a, const I& b) -> I {
                if constexpr(vnni) {
#if XSIMD_WITH_AVX512VNNI_AVX512BW
                    return I(_mm512_dpwssd_epi32(acc, a, b));
#endif
                } else {
                    return acc + madd16(a, b);
                }
            }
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

            // Each pixel's squared distance to its nearest palette entry, summed. xp: the pixels as SWAR pairs,
            // pixel n | pixel n + 8 << 16.
            [[nodiscard]] static auto error(const I (&xp)[8], const I (&p)[8]) -> I {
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
            ChannelKernel(const u32* pixels, u32 first, u32 lanes, u32 channel, const ChannelParams& params)
                : first_{first}, lanes_{lanes}, max_value_{static_cast<i32>(params.max_value)}, offset_{params.snorm ? 127 : 0} {
                load(pixels, channel, params);
            }

            // Lane b holds block ids[b] of pixels, for b < lanes (ids must outlive the kernel).
            ChannelKernel(const u32* pixels, const u32* ids, u32 lanes, u32 channel, const ChannelParams& params)
                : ids_{ids}, lanes_{lanes}, max_value_{static_cast<i32>(params.max_value)}, offset_{params.snorm ? 127 : 0} {
                load(pixels, channel, params);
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
                I p[8];
                palette(best_.e0, best_.e1, p);
                I low{0};
                I high{0};
                fit(p, nullptr, &low, &high);
                const I e0 = (best_.e0 - I(offset_)) & I(0xFF);
                const I e1 = (best_.e1 - I(offset_)) & I(0xFF);
                alignas(64) u32 words[2][W];
                xsimd::bitwise_cast<u32>(e0 | (e1 << 8) | ((low & I(0xFFFF)) << 16)).store_aligned(words[0]);
                xsimd::bitwise_cast<u32>(((low >> 16) & I(0xFF)) | (high << 8)).store_aligned(words[1]);
                const auto write = [&](u32 b, u8* o) {
                    if constexpr(std::endian::native == std::endian::little) {
                        std::memcpy(o, &words[0][b], 4);
                        std::memcpy(o + 4, &words[1][b], 4);
                    } else {
                        for(u32 w = 0; w < 2; ++w) {
                            for(u32 k = 0; k < 4; ++k) { o[4 * w + k] = static_cast<u8>(words[w][b] >> (8 * k)); }
                        }
                    }
                };
                if(ids_ == nullptr) {
                    for(u32 b = 0; b < lanes_; ++b) { write(b, out + static_cast<std::size_t>(first_ + b) * stride); }
                } else {
                    for(u32 b = 0; b < lanes_; ++b) { write(b, out + static_cast<std::size_t>(ids_[b]) * stride); }
                }
            }

        private:
            SLOP_KERNEL_FORCE_INLINE void load(const u32* pixels, u32 channel, const ChannelParams& params) {
                SLOP_PROFILE(stage_load);
                // A block's 16 pixels are contiguous: W rows of W pixels, transposed to one pixel of every lane per
                // vector, for each W pixels.
                const auto* source = reinterpret_cast<const i32*>(pixels);
                const i32* block[W];
                if(ids_ == nullptr) {
                    for(u32 b = 0; b < W; ++b) { block[b] = source + static_cast<std::size_t>(first_ + (b < lanes_ ? b : lanes_ - 1)) * 16; }
                } else {
                    for(u32 b = 0; b < W; ++b) { block[b] = source + static_cast<std::size_t>(ids_[b < lanes_ ? b : lanes_ - 1]) * 16; }
                }
                I x[16];
                for(u32 t = 0; t < 16 / W; ++t) {
                    I rows[W];
                    for(u32 b = 0; b < W; ++b) { rows[b] = I::load_unaligned(block[b] + t * W); }
                    xsimd::transpose(rows, rows + W);
                    for(u32 k = 0; k < W; ++k) { x[t * W + k] = rows[k]; }
                }
                const auto shift = static_cast<i32>(8 * channel);
                for(u32 i = 0; i < 16; ++i) {
                    x[i] = (x[i] >> shift) & I(0xFF);
                    if(params.snorm) { x[i] = xsimd::max(x[i] ^ I(0x80), I(1)) - I(1); }
                }
                for(u32 i = 0; i < 8; ++i) { xp_[i] = x[i] | (x[i + 8] << 16); }
                I l = x[0];
                I h = x[0];
                for(u32 i = 1; i < 16; ++i) {
                    l = xsimd::min(l, x[i]);
                    h = xsimd::max(h, x[i]);
                }
                lo_ = l;
                hi_ = h;
                // The inner range leaves out 0 (from the minimum) and max_value (from the maximum) only: with any other
                // value present they cannot change the other end, and without one the range comes out empty
                // (inner_lo > inner_hi) all the same.
                const MI extreme = (l == I(0)) | (h == I(max_value_));
                inner_lo_ = l;
                inner_hi_ = h;
                if(xsimd::any(extreme)) {
                    I il{255};
                    I ih{0};
                    for(u32 i = 0; i < 16; ++i) {
                        il = xsimd::min(il, xsimd::select(x[i] == I(0), I(255), x[i]));
                        ih = xsimd::max(ih, xsimd::select(x[i] == I(max_value_), I(0), x[i]));
                    }
                    inner_lo_ = xsimd::select(extreme, il, l);
                    inner_hi_ = xsimd::select(extreme, ih, h);
                }
                extreme_ = extreme;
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
            [[nodiscard]] auto error(const I (&p)[8]) const -> I { return Lanes::error(xp_, p); }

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

            // Read from lanes - count on: 0 for the count lanes of a chunk inside the row, all ones for the rest.
            struct PastEnd {
                alignas(64) u16 v[2 * lanes];
            };
            static constexpr PastEnd past_end = [] {
                PastEnd p{};
                for(u32 l = lanes; l < 2 * lanes; ++l) { p.v[l] = 0xFFFF; }
                return p;
            }();

            struct Pair {
                u32 e0 = 0;
                u32 e1 = 0;
                u32 error = none;
            };

            u8 v[16] = {};
            u32 max_value = 255;
            const u16* spans = nullptr;
            Pair best;   // over both modes
            Pair best8;  // e0 > e1
            Pair best6;  // e0 <= e1
            u32 lo = 255;
            u32 hi = 0;
            u32 inner_lo = 255;  // range of the values other than 0 and max_value
            u32 inner_hi = 0;
            u16 fixed6[16] = {};  // squared distance of each pixel to the 6-value mode's fixed 0 / max entries
            u16 fixed6_least = 0;  // the least of them
            u8 ordered[16] = {};   // the values in the order the rows add them up
            u16 ordered_fixed6[16] = {};  // fixed6 in that order
            i32 offset[16] = {};          // pixel i of a row chunk at base c reads table + c + offset[i]
            I xp[8];                      // every lane: pixel n | pixel n + 8 << 16
            H x8[HV];                     // 8 x per pixel lane
            H x1[HV];                     // x per pixel lane
            H in16[HV];                   // all ones on the lanes of the 16 pixels

            Search(const u32* pixel16, u32 channel, const ChannelParams& params, const u16* span_rows, const State& s, u32 b)
                : max_value{params.max_value}, spans{span_rows} {
                const u32 shift = 8 * channel;
                for(u32 i = 0; i < 16; ++i) { v[i] = value_of(pixel16[i], shift, params.snorm); }
                Pair* p[3] = {&best, &best8, &best6};
                for(u32 m = 0; m < 3; ++m) {
                    p[m]->e0 = static_cast<u32>(s.e0[m][b]);
                    p[m]->e1 = static_cast<u32>(s.e1[m][b]);
                    p[m]->error = static_cast<u32>(s.error[m][b]);
                }
                u8 l = 255;
                u8 h = 0;
                for(u32 i = 0; i < 16; ++i) {
                    l = v[i] < l ? v[i] : l;
                    h = v[i] > h ? v[i] : h;
                }
                lo = inner_lo = l;  // without a 0 or max_value, the inner range is the whole range
                hi = inner_hi = h;
                for(u32 n = 0; n < 8; ++n) { xp[n] = I(static_cast<i32>(u32{v[n]} | (u32{v[n + 8]} << 16))); }
                alignas(64) i16 lanes8[HV * HS] = {};
                alignas(64) i16 lanes1[HV * HS] = {};
                alignas(64) i16 mask[HV * HS] = {};
                for(u32 n = 0; n < 16; ++n) {
                    lanes8[n] = static_cast<i16>(8 * v[n]);
                    lanes1[n] = static_cast<i16>(v[n]);
                    mask[n] = -1;
                }
                for(u32 j = 0; j < HV; ++j) {
                    x8[j] = H::load_aligned(lanes8 + j * HS);
                    x1[j] = H::load_aligned(lanes1 + j * HS);
                    in16[j] = H::load_aligned(mask + j * HS);
                }
                if(touches_extreme()) {
                    u8 il = 255;
                    u8 ih = 0;
                    for(u32 i = 0; i < 16; ++i) {
                        const u8 no_zero = v[i] == 0 ? u8{255} : v[i];
                        const u8 no_top = v[i] == max_value ? u8{0} : v[i];
                        il = no_zero < il ? no_zero : il;
                        ih = no_top > ih ? no_top : ih;
                    }
                    inner_lo = il;
                    inner_hi = ih;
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
                    Lanes::error(xp, p).store_unaligned(error + c);
                }
            }

            void judge(u32 a, u32 b, u32 error) {
                const Pair pair{.e0 = a, .e1 = b, .error = error};
                if(error < best.error) { best = pair; }
                Pair& mode = a > b ? best8 : best6;
                if(error < mode.error) { mode = pair; }
            }

            // ---- Rows ------------------------------------------------------------------------------------------

            void prepare_rows() {
                for(u32 i = 0; i < 16; ++i) {
                    const u32 f = min_of(v[i], max_value - v[i]);
                    fixed6[i] = static_cast<u16>(f * f);
                }
                u16 m = 0xFFFF;
                for(u32 i = 0; i < 16; ++i) { m = fixed6[i] < m ? fixed6[i] : m; }
                fixed6_least = m;
                // The rows add the pixels up in this order: the smallest and largest values alternately (the ones most
                // pairs miss), so the first half of a sum already rules most pairs out. Pixel i's rank among the keys
                // v << 4 | i (distinct, so ties go by position) is how many keys are smaller: a count in vector lanes
                // instead of a sort's branches.
                alignas(64) i16 keys[HV * HS] = {};
                for(u32 i = 0; i < 16; ++i) { keys[i] = static_cast<i16>(u32{v[i]} << 4 | i); }
                H key[HV];
                H rank[HV];
                for(u32 j = 0; j < HV; ++j) {
                    key[j] = H::load_aligned(keys + j * HS);
                    rank[j] = H(0);
                }
                for(u32 i = 0; i < 16; ++i) {
                    const H ki(keys[i]);
                    for(u32 j = 0; j < HV; ++j) { rank[j] = rank[j] + xsimd::select(key[j] > ki, H(1), H(0)); }
                }
                alignas(64) i16 ranks[HV * HS];
                for(u32 j = 0; j < HV; ++j) { rank[j].store_aligned(ranks + j * HS); }
                // Rank r: the smallest four (r 0..3), the largest four (15..12), the next smallest (4..7), the next
                // largest (11..8). Pixels 0..3 and 4..7 go to two sums, so the smallest four and the largest four come
                // first.
                static constexpr u8 at_rank[16] = {0, 1, 2, 3, 8, 9, 10, 11, 15, 14, 13, 12, 7, 6, 5, 4};
                for(u32 i = 0; i < 16; ++i) {
                    const u32 at = at_rank[ranks[i]];
                    ordered[at] = v[i];
                    ordered_fixed6[at] = fixed6[i];
                    offset[at] = 255 - static_cast<i32>(v[i]);
                }
            }

            // Adds 8 pixels' table entries into sum, in two sums of 4 to shorten the chain of dependent adds; sums
            // saturate at 65535. bounded: each entry is at most the pixel's bound (the 6-value mode's fixed entries).
            template<bool bounded>
            static void add_pixels(const u16* at, const i32* offset, const u16* bound, U (&sum)[vectors]) {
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

            // Every pair of one mode and span d whose base endpoint (e1 in the 8-value mode, e0 in the 6-value mode)
            // lies in [first, last] but not in [skip_first, skip_last], and keeps both endpoints in [0, max_value], in
            // ascending order of the base. Lane l of a chunk holds base c + l; pixel value x reads the span table's
            // entry for x - (c + l), its squared distance to the nearest entry of the palette at that base (sums
            // saturate at 65535, above any error that can win: the bounding box alone keeps every pixel within 19 of an
            // entry).
            void row(bool eight, u32 d, i32 first, i32 last, i32 skip_first, i32 skip_last) {
                first = max_i(first, 0);
                last = min_i(last, static_cast<i32>(max_value - d));
                if(skip_first <= skip_last) {
                    // Trim the skipped part off either end; what is left in the middle is the gap.
                    if(skip_first <= first) { first = max_i(first, skip_last + 1); }
                    if(skip_last >= last) { last = min_i(last, skip_first - 1); }
                }
                if(first > last) { return; }
                scan(eight, d, spans + row_of(eight, d), first, last, skip_first, skip_last);
            }

            // The chunks of a row over its table (a row of the span tables).
            void scan(bool eight, u32 d, const u16* table, i32 first, i32 last, i32 skip_first, i32 skip_last) {
                SLOP_PROFILE(stage_in_scan);
                // Pixel i of the chunk at base c reads from table + c + offset[i]: entry 255 - x + c is for x - c.
                // In the 6-value mode a pixel costs at most its distance to the fixed 0 / max entries. When every
                // such distance is at least the mode's best error, leaving that bound out changes no sum that can
                // win: a sum it would lower is at least that error either way (the best only falls along the row).
                const bool plain = eight || fixed6_least >= best6.error;
                // The bases left of the gap, then right of it (one segment when there is no gap).
                // Pairs in the gap were judged before, so judging them again cannot change anything (only a strictly
                // lower error replaces a pair); skip the gap only when that takes fewer chunks.
                const auto chunks = [](i32 n) { return (n + static_cast<i32>(lanes) - 1) / static_cast<i32>(lanes); };
                const bool gap = skip_first <= skip_last && skip_first > first && skip_last < last &&
                                 chunks(skip_first - first) + chunks(last - skip_last) < chunks(last - first + 1);
                const i32 segments[2][2] = {{first, gap ? skip_first - 1 : last}, {gap ? skip_last + 1 : last + 1, last}};
                for(const auto& segment : segments) {
                    const i32 seg_first = segment[0];
                    const i32 seg_last = segment[1];
                    for(i32 c = seg_first; c <= seg_last; c += static_cast<i32>(lanes)) {
                        const u16* at = table + c;
                        const u32 count = min_of(lanes, static_cast<u32>(seg_last - c) + 1);
                        const u16* pad = past_end.v + lanes - count;
                        U sum[vectors];
                        for(u32 n = 0; n < vectors; ++n) { sum[n] = U::load_unaligned(pad + n * U::size); }
                        if(plain) {
                            add_pixels<false>(at, offset, ordered_fixed6, sum);
                        } else {
                            add_pixels<true>(at, offset, ordered_fixed6, sum);
                        }
                        // Only a sum below the mode's best can change anything; half a sum is already a bound.
                        if(!any_below(sum, eight ? best8.error : best6.error)) { continue; }
                        if(plain) {
                            add_pixels<false>(at, offset + 8, ordered_fixed6 + 8, sum);
                        } else {
                            add_pixels<true>(at, offset + 8, ordered_fixed6 + 8, sum);
                        }
                        // Only a sum below the mode's best can change anything (the best over both modes is no higher).
                        if(!any_below(sum, eight ? best8.error : best6.error)) { continue; }
                        U least = sum[0];
                        for(u32 n = 1; n < vectors; ++n) { least = xsimd::min(least, sum[n]); }
                        const u16 low = xsimd::reduce_min(least);
                        // The first lane at the minimum, from the byte mask of the lanes equal to it (two bits per lane).
                        u64 hits = 0;
                        for(u32 n = 0; n < vectors; ++n) {
                            const B bytes = xsimd::bitwise_cast<u8>(xsimd::select(sum[n] == U(low), U(0xFFFF), U(0)));
                            hits |= static_cast<u64>((bytes != B(0)).mask()) << (n * 2 * U::size);
                        }
                        const u32 base = static_cast<u32>(c) + lowest_bit(hits) / 2;
                        if(eight) {
                            judge(base + d, base, low);
                        } else {
                            judge(base, base + d, low);
                        }
                    }
                }
            }

            // A Region around [l, h] in one mode (steps: 7 in the 8-value mode, 5 in the 6-value mode), as rows of
            // spans d ascending, each with the bases in ascending order. Pairs inside `inside` (a smaller region
            // around the same range that already ran) are skipped.
            void region(bool eight, u32 l, u32 h, const Region& g, const Region* inside) {
                const i32 steps = eight ? 7 : 5;
                const auto span = static_cast<i32>(h - l);
                const auto low = static_cast<i32>(l);
                const auto high = static_cast<i32>(h);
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
                    const auto quarters = [&](i32 q) { return (q * span + 4 * steps - 1) / (4 * steps) + r.margin; };
                    Bounds b;
                    b.in = quarters(r.inset);
                    b.out = quarters(r.outset);
                    b.d_lo = max_i(eight ? 1 : 0, span - 2 * b.in);
                    b.d_hi = min_i(min_i(static_cast<i32>(max_value), span + quarters(r.extend)), span + 2 * b.out);
                    return b;
                };
                const Bounds outer = bounds(g);
                const Bounds inner = inside != nullptr ? bounds(*inside) : Bounds{};
                for(i32 d = outer.d_lo; d <= outer.d_hi; ++d) {
                    const i32 first = outer.first(low, high, d);
                    const i32 last = outer.last(low, high, d);
                    const bool skip = d >= inner.d_lo && d <= inner.d_hi;
                    row(eight, static_cast<u32>(d), first, last, skip ? inner.first(low, high, d) : 1, skip ? inner.last(low, high, d) : 0);
                }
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
                u32 n_low = 1;
                for(; n_low <= g.trim && n_low < most; ++n_low) {
                    u8 next = 255;
                    u8 found = 0;
                    const auto after = static_cast<u8>(low[n_low - 1]);
                    for(u32 i = 0; i < 16; ++i) {
                        const bool above = v[i] > after && v[i] != max_value;
                        const u8 candidate = above ? v[i] : u8{255};
                        next = candidate < next ? candidate : next;
                        found = above ? u8{1} : found;
                    }
                    if(found == 0) { break; }
                    low[n_low] = next;
                }
                u32 n_high = 1;
                for(; n_high <= g.trim && n_high < most; ++n_high) {
                    u8 next = 0;
                    u8 found = 0;
                    const auto below = static_cast<u8>(top[n_high - 1]);
                    for(u32 i = 0; i < 16; ++i) {
                        const bool under = v[i] < below && v[i] != 0;
                        const u8 candidate = under ? v[i] : u8{0};
                        next = candidate > next ? candidate : next;
                        found = under ? u8{1} : found;
                    }
                    if(found == 0) { break; }
                    top[n_high] = next;
                }
                const u32 inside_trim = inside != nullptr ? inside->trim : 0;
                for(u32 tl = 0; tl <= g.trim && tl < n_low; ++tl) {
                    for(u32 th = 0; tl + th <= g.trim && th < n_high; ++th) {
                        if(low[tl] > top[th]) { continue; }
                        u32 cost = 0;  // what the dropped values cost on the fixed 0 / max entries alone
                        if(tl + th != 0) {
                            for(u32 i = 0; i < 16; ++i) {
                                const u32 x = v[i];
                                if(x != 0 && x < low[tl]) { cost += x * x; }
                                if(x != max_value && x > top[th]) { cost += (max_value - x) * (max_value - x); }
                            }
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
        [[maybe_unused]] void search_chunk_on(const u32* pixels, u32 n, u32 channel, const ChannelParams& params, const u16* spans, State& state, u32 pass) {
            for(u32 b = 0; b < n; ++b) {
                if(state.error[0][b] == 0) { continue; }
                Search<Arch> search{pixels + static_cast<std::size_t>(b) * 16, channel, params, spans, state, b};
                search.run(pass, params.tier);
                search.save(state, b);
            }
        }

        template<class Arch>
        void search_pass(const u32* pixels, u32 n, u32 channel, const ChannelParams& params, const u16* spans, State& state, u32 pass) {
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
                Kernel kernel{pixels, ids + g, count - g < W ? count - g : W, channel, params};
                kernel.restore(state);
                kernel.search_refine();
                kernel.save(state);
            }
        }

        // One chunk of n <= chunk blocks: block b is pixels[16 b ..] and goes to out + b * stride.
        template<class Arch>
        void encode_chunk(const u32* pixels, u32 n, u32 channel, const ChannelParams& params, const u16* spans, u8* out, std::size_t stride, State& state) {
            using Kernel = ChannelKernel<Arch>;
            constexpr u32 W = Kernel::W;
            const auto lanes_at = [n](u32 g) { return n - g < W ? n - g : W; };
            if(params.tier < Tier::Balanced) {
                for(u32 g = 0; g < n; g += W) {
                    Kernel kernel{pixels, g, lanes_at(g), channel, params};
                    kernel.front(params.tier);
                    kernel.store(out, stride);
                }
                return;
            }
            for(u32 g = 0; g < n; g += W) {
                Kernel kernel{pixels, g, lanes_at(g), channel, params};
                kernel.front(params.tier);
                kernel.save(state);
            }
            // The search (Search::run).
            if(params.tier == Tier::Balanced) {
                search_pass<Arch>(pixels, n, channel, params, spans, state, 0);
                refine_pass<Arch>(pixels, n, channel, params, state);
            } else {
                search_pass<Arch>(pixels, n, channel, params, spans, state, 1);
            }
            for(u32 g = 0; g < n; g += W) {
                Kernel kernel{pixels, g, lanes_at(g), channel, params};
                kernel.restore(state);
                kernel.store(out, stride);
            }
        }

        template<class Arch>
        void encode_channel_blocks_on(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride) {
            const u16* spans = params.tier >= Tier::Balanced ? span_tables() : nullptr;
            State state;
            for(u32 base = 0; base < count; base += chunk) {
                const u32 n = count - base < chunk ? count - base : chunk;
                encode_chunk<Arch>(pixels + static_cast<std::size_t>(base) * 16, n, channel, params, spans, out + static_cast<std::size_t>(base) * stride, stride, state);
            }
        }
    }
}

#undef SLOP_PROFILE
