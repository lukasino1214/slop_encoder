#pragma once

// The colour encoder of BC1, BC2 and BC3 on SIMD vectors: one block per lane (16 blocks per vector on AVX-512, 8 on
// AVX2, 4 on SSE4.2 and NEON).
//
// This header is compiled once per instruction set (src/bc1_kernel_<isa>.cpp, each with its own compiler flags), and
// src/bc1.cpp runs the widest kernel the CPU supports. Two rules make that safe:
//   - The same bytes everywhere. A lane does exactly the arithmetic a block-at-a-time encoder does for its block, in
//     the same order: no fused multiply-add (the library builds with -ffp-contract=off and nothing here calls fma),
//     exact division only, and nothing crosses lanes except loop bounds and early exits. So a block's bytes depend
//     neither on the vector width nor on the blocks that share its vector.
//   - No shared code compiled for the wrong CPU. Everything here has internal linkage (an unnamed namespace) or is a
//     template on the instruction set, and it calls no function of a shared non-template type at run time (no
//     std::array, std::min, ...): the linker could otherwise keep, say, the AVX-512 copy of such a function for the
//     SSE4.2 kernel. The standard headers can still emit such functions by themselves (with the DLL runtime, MSVC's
//     <ostream>, which xsimd includes, emits std::time_get<...>::_Getvals in every file), so they are compiled for the
//     x86-64 baseline below whatever this file's flags. cmake/check_kernel_objects.cmake (a test) checks the objects.
//
// The algorithm (the tiers are listed in bc1.hpp). Every candidate endpoint pair is judged by evaluate(), which builds
// the palette exactly as the decoder does and picks the nearest entry for every pixel; a candidate replaces the best
// one only when its exact error is strictly lower. A stage runs on a mask of the lanes that need it and leaves the
// other lanes untouched, so each lane follows the path its block alone would take.
//
// Balanced and above run as passes over chunks of up to 256 blocks (encode_chunk): the first pass takes every block up
// to Balanced's cluster fit, and each later stage is a pass over just the blocks that need it, packed into full vectors
// (in an order that gives the split scans of a vector similar ranges). Between passes a block's state is kept in
// State; the rest is recomputed from its pixels. Which blocks share a vector changes only the speed.
//
// Inside the encoder palette entries are in linear order: 0 = q0, then the interpolants, then q1 (t = 0, 1/3, 2/3, 1
// in 4-colour mode; 0, 1/2, 1 in 3-colour mode). The BC1 order is applied when the block is stored. Swapping the two
// endpoints (and reversing the indices) gives exactly the same decoded colours, so the endpoint order the decoder
// needs to pick a mode costs nothing. Indices are kept packed, 2 bits per pixel (pixel i in bits 2i and 2i + 1).

// Every standard header this file and xsimd include, for the x86-64 baseline (SSE2): functions declared between push
// and pop get target("no-sse3"), which also turns off everything built on SSE3 (SSSE3, SSE4, AVX, ...). They are
// first included here, so the later includes find them done. The intrinsics keep their own targets, so they come
// first. Only clang has the pragma; with other compilers, the check above is what guards the build.
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
    #include <immintrin.h>
    #pragma clang attribute push(__attribute__((target("no-sse3"))), apply_to = function)
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <climits>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <version>
#if defined(_WIN32)
    #include <malloc.h>
#endif
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
    #pragma clang attribute pop
#endif

#include "bc1.hpp"
#include "bc1_tables.hpp"

#include <xsimd/xsimd.hpp>

// evaluate() is called from a dozen places; inlined everywhere it gains 1-4% at Realtime to Balanced. (Inlining
// refine and sort_points as well gains nothing more.)
#if defined(_MSC_VER) && !defined(__clang__)
    #define SLOP_KERNEL_FORCE_INLINE __forceinline
#else
    #define SLOP_KERNEL_FORCE_INLINE [[gnu::always_inline]] inline
#endif

#if defined(SLOP_KERNEL_PROFILE) && (defined(__x86_64__) || defined(_M_X64)) && defined(_MSC_VER) && !defined(__clang__)
    #include <intrin.h>
#endif

namespace slop::detail::bc1 {
    namespace {
        constexpr f32 infinity = std::numeric_limits<f32>::infinity();

        // SLOP_PROFILE(stage): adds the cycles to the end of the enclosing scope to profile_cycles[stage] (bc1.hpp).
#if defined(SLOP_KERNEL_PROFILE) && (defined(__x86_64__) || defined(_M_X64))
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto cycles() -> u64 {
    #if defined(_MSC_VER) && !defined(__clang__)
            return __rdtsc();
    #else
            return __builtin_ia32_rdtsc();
    #endif
        }

        struct ProfileScope {
            u32 stage;
            u64 start;
            explicit ProfileScope(u32 s) : stage{s}, start{cycles()} {}
            ProfileScope(const ProfileScope&) = delete;
            auto operator=(const ProfileScope&) -> ProfileScope& = delete;
            ~ProfileScope() { profile_cycles[stage] += cycles() - start; }
        };
    #define SLOP_PROFILE(stage) const ProfileScope profile_scope{stage}
#else
    #define SLOP_PROFILE(stage) static_cast<void>(0)
#endif

        // ---- Tuning ------------------------------------------------------------------------------------------------
        constexpr u32 power_iterations = 3;
        constexpr u32 realtime_iterations = 2;  // least squares passes
        constexpr i32 refine_radius = 1;        // per-channel endpoint search, in field steps
        constexpr u32 fast_iterations = 2;      // refine passes
        constexpr u32 three_color_iterations = 2;
        constexpr u32 split_iterations = 2;  // refine passes from a cluster split
        constexpr i32 window = 1;            // Balanced: cluster boundaries tried on each side of the current ones
        // Mean squared error per pixel and channel (times the channel weights): the cluster fits run above it, the
        // single-colour fit of the mean below the flat one.
        constexpr f32 cluster_gate = 0.5f;
        constexpr f32 flat_gate = 4.0f;
        constexpr u32 production_rounds = 2;
        constexpr u32 production_splits = 4;  // best cluster splits refined per round
        constexpr u32 hill_climb_steps = 32;

        constexpr i32 lane_index[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

        // expand() of every 5-bit field, as floats (the snap of split_error on AVX-512).
        struct Expand5 {
            alignas(64) f32 v[32];
        };
        constexpr Expand5 expand5_table = [] {
            Expand5 t{};
            for(i32 q = 0; q < 32; ++q) { t.v[q] = static_cast<f32>(expand(0, q)); }
            return t;
        }();

        [[nodiscard]] constexpr auto max_field(u32 channel) -> i32 { return channel == 1 ? 63 : 31; }

        // ---- Chunks ----------------------------------------------------------------------------------------------
        // Blocks are encoded in chunks of up to `chunk` blocks, in passes (encode_chunk): the stages that run on few
        // blocks then run on full vectors of them.
        constexpr u32 chunk = 256;

        // The stages a block still needs (State::code), from its state after the stages before them.
        enum : u32 {
            want_cluster4 = 1u << 0,  // Balanced: the cluster fit near the best solution, 4 colours
            want_cluster3 = 1u << 1,  // and 3 colours
            want_high4 = 1u << 2,     // High: every split, 4 colours
            want_high3 = 1u << 3,     // and 3 colours (transparent pixels)
            want_production4 = 1u << 4,
            want_production3_single = 1u << 5,  // opaque BC1 blocks: one round of the 3-colour mode
            want_production3_rounds = 1u << 6,  // blocks with transparent pixels
            want_hill_climb = 1u << 7,
            want_cluster = want_cluster4 | want_cluster3,
            want_high = want_high4 | want_high3,
            want_all = 0xFFu,
        };

        // The State fields a pass moves, besides the codes, flags and point counts.
        enum : u32 {
            move_best = 1u << 0,  // the best solution
            move_axis = 1u << 1,  // the principal axis (the first sort of the points)
            move_rank = 1u << 2,  // the order of the points: read by High where the best endpoints are equal
        };

        // The state of a chunk's blocks between passes, one entry per block: what a later pass reads. Everything
        // else a stage uses is recomputed from the pixels, or only used by the first pass (the mean, the axis
        // extremes).
        struct State {
            i32 ends[chunk];  // the best solution: its endpoints as 565 colours (q0 in the low half), its error and indices
            f32 error[chunk];
            i32 index[chunk];
            i32 flags[chunk];  // colours << 2; 1: solid, 2: the points were sorted once
            f32 axis[3][chunk];
            i32 rank[2][chunk];  // pixel i's rank in bits 4 (i % 8) of rank[i / 8]
            i32 code[chunk];     // want_ bits
            i32 points[chunk];   // number of points (distinct colours), 0 until known
            i32 order[chunk];    // the order of the Balanced cluster passes (see cluster_order)
        };

        template<class Arch>
        class ColorKernel {
        public:
            using F = xsimd::batch<f32, Arch>;
            using I = xsimd::batch<i32, Arch>;
            using M = xsimd::batch_bool<f32, Arch>;
            using MI = xsimd::batch_bool<i32, Arch>;
            static constexpr u32 W = static_cast<u32>(F::size);
            static_assert(W <= 16 && I::size == F::size);

            // Lane b holds block ids[b] of pixels, for b < lanes. The other lanes repeat the last block and are dead:
            // no stage runs on them.
            ColorKernel(const u32* pixels, const u32* ids, u32 lanes, const KernelParams& params)
                : four_only_{params.four_color_only},
                  integer_error_{has_madd && params.integer_weights},
                  unit_weights_{params.w[0] == 1.0f && params.w[1] == 1.0f && params.w[2] == 1.0f} {
                SLOP_PROFILE(stage_load);
                for(u32 c = 0; c < 3; ++c) {
                    w_[c] = params.w[c];
                    scale_[c] = params.scale[c];
                    iw_[c] = params.iw[c];
                }
                alignas(64) i32 position[W];
                for(u32 b = 0; b < W; ++b) { position[b] = static_cast<i32>(ids[b < lanes ? b : lanes - 1]); }
                position_ = I::load_aligned(position);
                live_ = I::load_unaligned(lane_index) < I(static_cast<i32>(lanes));
                // A block's 16 pixels are contiguous: W rows of W pixels, transposed to one pixel of every lane per
                // vector, for each W pixels.
                const auto* source = reinterpret_cast<const i32*>(pixels);
                for(u32 t = 0; t < 16 / W; ++t) {
                    I rows[W];
                    for(u32 b = 0; b < W; ++b) { rows[b] = I::load_unaligned(source + static_cast<std::size_t>(position[b]) * 16 + t * W); }
                    xsimd::transpose(rows, rows + W);
                    for(u32 k = 0; k < W; ++k) { rgba_[t * W + k] = rows[k]; }
                }
                I transparent{0};
                I opaque{16};
                for(u32 i = 0; i < 16; ++i) {
                    for(u32 c = 0; c < 3; ++c) {
                        xi_[c][i] = (rgba_[i] >> static_cast<i32>(8 * c)) & I(0xFF);
                        x_[c][i] = to_f(xi_[c][i]);
                    }
                    if(integer_error_) {
                        xrg_[i] = (xi_[0][i] << 1) | (xi_[1][i] << 17);
                        xb_[i] = (xi_[2][i] << 1) | I(1 << 16);
                    }
                    xrb_[i] = rgba_[i] & I(0x00FF00FF);
                    xg1_[i] = xi_[1][i] | I(1 << 16);
                    mask_[i] = F(1.0f);
                    opaque_[i] = MI(true);
                    rank_[i] = I(0);
                    if(!four_only_ && params.alpha_threshold > 0) {
                        const MI clear = ((rgba_[i] >> 24) & I(0xFF)) < I(static_cast<i32>(params.alpha_threshold));
                        transparent = transparent | xsimd::select(clear, I(1 << i), I(0));
                        mask_[i] = xsimd::select(to_m(clear), F(0.0f), F(1.0f));
                        opaque_[i] = !clear;
                        opaque = xsimd::select(clear, opaque - I(1), opaque);
                    }
                }
                opaque_count_ = opaque;
                for(u32 i = 0; i < 16; ++i) { opaque_bits_ = opaque_bits_ | xsimd::select(opaque_[i], I(static_cast<i32>(3u << (2 * i))), I(0)); }
                valid_ = live_ & (opaque > I(0));
                const MI none_clear = transparent == I(0);
                four_ = four_only_ ? MI(true) : none_clear;
                three_ = four_only_ ? MI(false) : (!none_clear | MI(params.allow_three_color));
                gate_unit_ = to_f(opaque) * (w_[0] + w_[1] + w_[2]);
                best_.error = F(infinity);
            }

            // ---- Stages ----------------------------------------------------------------------------------------------
            // The tiers run as passes over a chunk of blocks (encode_chunk): the first pass runs every block up to the
            // cluster fit, and each later pass runs one stage on the blocks that need it, packed into full vectors.
            // A block's state between passes is its State entry; the passes a block takes, in order, and what each
            // does to it, are those of the block-at-a-time encoder.

            // Realtime, Fast, and Balanced up to its cluster fit.
            void front(Tier tier) {
                {
                    SLOP_PROFILE(stage_realtime);
                    realtime();
                }
                MI alive = alive_now();
                if(tier < Tier::Fast || !xsimd::any(alive)) { return; }
                {
                    SLOP_PROFILE(stage_fast);
                    fast(alive);
                }
                alive = alive_now();
                if(tier < Tier::Balanced || !xsimd::any(alive)) { return; }
                SLOP_PROFILE(stage_balanced_front);
                balanced_front(alive);
            }

            // The stage of a pass: the lanes whose code has `bit` (and are live).
            void stage(u32 bit) {
                const MI lanes = live_ & ((code_ & I(static_cast<i32>(bit))) != I(0));
                if(!xsimd::any(lanes)) { return; }
                switch(bit) {
                case want_cluster4: {
                    SLOP_PROFILE(stage_cluster4);
                    balanced_cluster<4>(lanes);
                } break;
                case want_cluster3: {
                    SLOP_PROFILE(stage_cluster3);
                    balanced_cluster<3>(lanes);
                } break;
                case want_high4: {
                    SLOP_PROFILE(stage_high4);
                    high_of<4>(lanes);
                } break;
                case want_high3: {
                    SLOP_PROFILE(stage_high3);
                    high_of<3>(lanes);
                } break;
                case want_production4: {
                    SLOP_PROFILE(stage_production4);
                    production4(lanes);
                } break;
                case want_production3_single: {
                    SLOP_PROFILE(stage_production3_single);
                    production3_single(lanes);
                } break;
                case want_production3_rounds: {
                    SLOP_PROFILE(stage_production3_rounds);
                    production3_rounds(lanes);
                } break;
                case want_hill_climb: {
                    SLOP_PROFILE(stage_hill_climb);
                    hill_climb(lanes);
                } break;
                default: break;
                }
            }

            // The stages each lane needs, from its state now (see State::code). Bits in keep stay as restored.
            [[nodiscard]] auto codes(u32 keep) const -> I {
                const MI alive = alive_now();
                const MI gated = alive & !to_mi(best_.error <= cluster_gate * gate_unit_);
                const auto bit = [](const MI& m, u32 b) { return xsimd::select(m, I(static_cast<i32>(b)), I(0)); };
                // The cluster fit of Balanced needs 3 or 4 colours, High runs it in 4-colour mode unless transparent
                // pixels force 3, and Production runs every mode the block allows.
                const I fresh = bit(gated & (best_.colors == I(4)), want_cluster4) | bit(gated & (best_.colors == I(3)), want_cluster3) | bit(gated & four_, want_high4) |
                    bit(gated & !four_, want_high3) | bit(alive & four_, want_production4) | bit(alive & three_ & four_, want_production3_single) |
                    bit(alive & three_ & !four_, want_production3_rounds) | bit(alive, want_hill_climb);
                return (code_ & I(static_cast<i32>(keep))) | (fresh & I(static_cast<i32>(~keep)));
            }

            // Saves the fields a later pass reads (move_ bits), and the codes, flags and point count.
            void save(State& s, u32 lanes, u32 keep, u32 fields) const {
                SLOP_PROFILE(stage_save_restore);
                alignas(64) i32 p[W];
                position_.store_aligned(p);
                const auto put = [&p, lanes](i32* field, const I& v) {
                    alignas(64) i32 t[W];
                    v.store_aligned(t);
                    for(u32 b = 0; b < lanes; ++b) { field[p[b]] = t[b]; }
                };
                const auto put_f = [&put](f32* field, const F& v) { put(reinterpret_cast<i32*>(field), xsimd::bitwise_cast<i32>(v)); };
                if((fields & move_best) != 0) {
                    put(s.ends, pack565(best_.q0) | (pack565(best_.q1) << 16));
                    put_f(s.error, best_.error);
                    put(s.index, best_.index);
                }
                if((fields & move_axis) != 0) {
                    for(u32 c = 0; c < 3; ++c) { put_f(s.axis[c], axis_[c]); }
                }
                if((fields & move_rank) != 0) {
                    for(u32 h = 0; h < 2; ++h) {
                        I packed{0};
                        for(u32 i = 0; i < 8; ++i) { packed = packed | (rank_[h * 8 + i] << static_cast<i32>(4 * i)); }
                        put(s.rank[h], packed);
                    }
                }
                put(s.flags, (best_.colors << 2) | xsimd::select(solid_, I(1), I(0)) | xsimd::select(have_points_, I(2), I(0)));
                put(s.code, codes(keep));
                put(s.points, points_built_ ? count_ : I(0));
                if(points_built_) { put(s.order, cluster_order()); }
            }

            // Builds the points (for State::points and State::order).
            void count_points() {
                SLOP_PROFILE(stage_points);
                if(!points_built_) { build_points(); }
            }

            // Balanced's cluster fit scans the cluster ends after where the best solution's index 2 cluster starts:
            // blocks with the same start and number of points scan the same ends. (Only the speed depends on this.)
            [[nodiscard]] auto cluster_order() const -> I {
                I start{0};
                for(u32 i = 0; i < 16; ++i) { start = xsimd::select(leader_[i] & (index_at(best_.index, i) < I(2)), start + I(1), start); }
                return start * 17 + count_;
            }

            void restore(const State& s, u32 fields) {
                SLOP_PROFILE(stage_save_restore);
                const auto get = [this](const i32* field) { return I::gather(field, position_); };
                const auto get_f = [this](const f32* field) { return F::gather(field, position_); };
                const I flags = get(s.flags);
                if((fields & move_best) != 0) {
                    const I ends = get(s.ends);
                    for(u32 e = 0; e < 2; ++e) {
                        const I v = ends >> static_cast<i32>(16 * e);
                        I (&q)[3] = e == 0 ? best_.q0 : best_.q1;
                        q[0] = (v >> 11) & I(31);
                        q[1] = (v >> 5) & I(63);
                        q[2] = v & I(31);
                    }
                    best_.colors = flags >> 2;
                    best_.error = get_f(s.error);
                    best_.index = get(s.index);
                }
                if((fields & move_axis) != 0) {
                    for(u32 c = 0; c < 3; ++c) { axis_[c] = get_f(s.axis[c]); }
                }
                if((fields & move_rank) != 0) {
                    for(u32 h = 0; h < 2; ++h) {
                        const I packed = get(s.rank[h]);
                        for(u32 i = 0; i < 8; ++i) { rank_[h * 8 + i] = (packed >> static_cast<i32>(4 * i)) & I(15); }
                    }
                }
                solid_ = (flags & I(1)) != I(0);
                have_points_ = (flags & I(2)) != I(0);
                code_ = get(s.code);
            }

            // Writes the block of each live lane to out + id * stride.
            void store(u8* out, std::size_t stride) const {
                SLOP_PROFILE(stage_store);
                I c0 = pack565(best_.q0);
                I c1 = pack565(best_.q1);
                const MI four = best_.colors == I(4);
                // The decoder picks the mode from the endpoint order: c0 > c1 for 4 colours, c0 <= c1 for 3. Swapping
                // the endpoints reverses the linear indices.
                const MI swap = (four & (c0 < c1)) | (!four & (c1 < c0));
                const I first = xsimd::select(swap, c1, c0);
                const I second = xsimd::select(swap, c0, c1);
                const I last = xsimd::select(four, I(3), I(2));
                I bits{0};
                for(u32 i = 0; i < 16; ++i) {
                    I k = index_at(best_.index, i);
                    k = xsimd::select(swap, last - k, k);
                    // Linear order to BC1 order: 4 colours 0 1 2 3 -> 0 2 3 1, 3 colours 0 1 2 -> 0 2 1.
                    const I hi = k >> 1;
                    const I lo = k & I(1);
                    I code = xsimd::select(four, ((hi ^ lo) << 1) | hi, (lo << 1) | hi);
                    code = xsimd::select(opaque_[i], code, I(3));
                    bits = bits | (code << static_cast<i32>(2 * i));
                }
                // No counted pixel: both endpoints 0, every index 3 (transparent black, or black in BC2 / BC3).
                const I e0 = xsimd::select(valid_, first, I(0));
                const I e1 = xsimd::select(valid_, second, I(0));
                bits = xsimd::select(valid_, bits, I(-1));
                // The block's two words, little-endian: the endpoints (e0 in the low half), then the indices.
                alignas(64) u32 words[2][W];
                alignas(64) i32 p[W];
                alignas(64) i32 live[W];
                xsimd::bitwise_cast<u32>(e0 | (e1 << 16)).store_aligned(words[0]);
                xsimd::bitwise_cast<u32>(bits).store_aligned(words[1]);
                position_.store_aligned(p);
                xsimd::select(live_, I(1), I(0)).store_aligned(live);
                for(u32 b = 0; b < W; ++b) {
                    if(live[b] == 0) { break; }
                    u8* o = out + static_cast<std::size_t>(p[b]) * stride;
                    if constexpr(std::endian::native == std::endian::little) {
                        std::memcpy(o, &words[0][b], 4);
                        std::memcpy(o + 4, &words[1][b], 4);
                    } else {
                        for(u32 w = 0; w < 2; ++w) {
                            for(u32 k = 0; k < 4; ++k) { o[4 * w + k] = static_cast<u8>(words[w][b] >> (8 * k)); }
                        }
                    }
                }
            }

        private:
            struct Solution {
                I q0[3] = {I(0), I(0), I(0)};
                I q1[3] = {I(0), I(0), I(0)};
                I colors{0};  // palette entries in use: 4, 3, or 1 (equal endpoints when 3-colour mode is not allowed)
                F error{infinity};
                I index{0};  // packed
            };

            // A partition of the points sorted along an axis into contiguous clusters: [0, i), [i, j), [j, k), [k, n)
            // for 4 colours; [0, i), [i, j), [j, n) for 3.
            struct Split {
                F error{infinity};
                I i{0};
                I j{0};
                I k{0};
            };

            // Prefix sums of the points in sorted order, [n][lane]: weight and weighted colour of points [0, n).
            struct Prefix {
                alignas(64) f32 w[17][W];
                alignas(64) f32 x[3][17][W];
            };

            bool four_only_ = false;  // BC2/BC3: always decoded in 4-colour mode
            bool integer_error_ = false;  // the exact error with integers (KernelParams::integer_weights)
            bool unit_weights_ = false;   // and the weights are 1, 1, 1
            i32 iw_[3] = {};
            I position_;              // each lane's block, within the chunk
            MI live_{false};          // the lanes that hold a block of the pass
            I code_{0};               // State::code
            f32 w_[3] = {};
            f32 scale_[3] = {};  // sqrt of the weights: the space in which the error is Euclidean

            I rgba_[16];
            I xi_[3][16];   // the channels, as integers
            F x_[3][16];    // and as floats
            F mask_[16];    // 1 for the pixels the error counts, 0 for transparent ones
            // For the integer error: each pixel's R, G as 16-bit halves (2r | 2g << 16), and B with a 1 (2b | 1 << 16).
            I xrg_[16];
            I xb_[16];
            MI opaque_[16];  // the same as masks
            I opaque_bits_{0};  // 3 << 2i for the counted pixels i: masks packed indices
            // Two channel sums per add (SWAR): r | b << 16, and g | 1 << 16 (the count in the high half). Sums over 16
            // pixels stay below 2^16 in each half.
            I xrb_[16];
            I xg1_[16];
            I opaque_count_;
            bool have_totals_ = false;
            I total_[3];  // the sum of each channel over the counted pixels
            MI valid_;  // at least one counted pixel
            MI four_;   // 4-colour mode allowed (no transparent pixels)
            MI three_;  // 3-colour mode allowed
            F gate_unit_;

            Solution best_;
            MI solid_{false};
            F mean_[3] = {F(0.0f), F(0.0f), F(0.0f)};
            F axis_[3] = {F(1.0f), F(1.0f), F(1.0f)};  // principal axis, in the weighted space
            I low_[3] = {I(0), I(0), I(0)};             // the pixels with the lowest and highest projection, quantized
            I high_[3] = {I(0), I(0), I(0)};

            // The distinct colours of the counted pixels, for the cluster fit. A point is the first pixel of its colour
            // (its leader); its weight is the number of pixels of that colour.
            bool points_built_ = false;
            MI have_points_{false};  // lanes whose points were sorted at least once
            MI leader_[16];
            I first_[16];  // the leader of each pixel's colour
            // A leader's weight w and weighted colour (w r, w g, w b), two per lane: w r | w b << 16 and w g | w << 16
            // (each at most 16 * 255); 0 for the other pixels.
            I wrb_[16];
            I wgw_[16];
            I count_;      // number of points
            I rank_[16];    // position of each pixel's colour along the current sort axis

            // ---- Integer instructions xsimd does not wrap -------------------------------------------------------------
            // The 16-bit halves of a 32-bit lane as two signed 16-bit integers (lo, hi).
            using H = xsimd::batch<i16, Arch>;
            static constexpr bool zmm = std::is_base_of_v<xsimd::avx512bw, Arch>;
            static constexpr bool ymm = std::is_base_of_v<xsimd::avx2, Arch>;
            static constexpr bool xmm = std::is_base_of_v<xsimd::sse2, Arch>;
            static constexpr bool vnni = std::is_base_of_v<xsimd::avx512vnni<xsimd::avx512bw>, Arch>;
#if defined(__aarch64__) || defined(_M_ARM64)
            static constexpr bool neon64 = std::is_base_of_v<xsimd::neon64, Arch>;
#else
            static constexpr bool neon64 = false;
#endif
            // madd16 is one instruction (pmaddwd, or three on NEON): the integer error uses it.
            static constexpr bool has_madd = zmm || ymm || xmm || neon64;

            // a.lo * b.lo + a.hi * b.hi in every lane (pmaddwd).
            // The x86 intrinsics are compiled only where xsimd has the instruction set (so not off x86-64).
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
            // The halves subtracted, and multiplied (the low 16 bits of each product), separately.
            [[nodiscard]] static auto sub16(const I& a, const I& b) -> I { return xsimd::bitwise_cast<i32>(xsimd::bitwise_cast<i16>(a) - xsimd::bitwise_cast<i16>(b)); }
            [[nodiscard]] static auto mul16(const I& a, const I& b) -> I { return xsimd::bitwise_cast<i32>(xsimd::bitwise_cast<i16>(a) * xsimd::bitwise_cast<i16>(b)); }

            // ---- Small helpers ---------------------------------------------------------------------------------------

            [[nodiscard]] static auto to_mi(const M& m) -> MI { return xsimd::batch_bool_cast<i32>(m); }
            [[nodiscard]] static auto to_m(const MI& m) -> M { return xsimd::batch_bool_cast<f32>(m); }
            [[nodiscard]] static auto to_f(const I& v) -> F { return xsimd::batch_cast<f32>(v); }
            [[nodiscard]] static auto to_i(const F& v) -> I { return xsimd::batch_cast<i32>(v); }  // truncates
            // std::min and std::max, exactly (b < a ? b : a and a < b ? b : a).
            [[nodiscard]] static auto min_of(const F& a, const F& b) -> F { return xsimd::select(b < a, b, a); }
            [[nodiscard]] static auto max_of(const F& a, const F& b) -> F { return xsimd::select(a < b, b, a); }
            [[nodiscard]] static auto clamp_i(const I& v, i32 lo, i32 hi) -> I { return xsimd::min(xsimd::max(v, I(lo)), I(hi)); }
            [[nodiscard]] static auto index_at(const I& packed, u32 i) -> I { return (packed >> static_cast<i32>(2 * i)) & I(3); }
            [[nodiscard]] static auto gather(const i32* table, const I& index) -> I { return I::gather(table, clamp_i(index, 0, 255)); }

            [[nodiscard]] static auto pack565(const I (&q)[3]) -> I { return (q[0] << 11) | (q[1] << 5) | q[2]; }
            // The decoder's arithmetic (bc1_tables.hpp), lane-wise.
            // (v * A + B) >> S for v in 0..32767 (and A, B below 2^15): one madd16 of (v, 1) and (A, B).
            template<i32 A, i32 B, i32 S>
            [[nodiscard]] static auto affine(const I& v) -> I {
                static_assert(A < (1 << 15) && B < (1 << 15));
                if constexpr(has_madd) {
                    return madd16(v | I(1 << 16), I(A | (B << 16))) >> S;
                } else {
                    return (v * A + B) >> S;
                }
            }
            [[nodiscard]] static auto expand(u32 c, const I& q) -> I { return c == 1 ? affine<259, 33, 6>(q) : affine<527, 23, 6>(q); }
            [[nodiscard]] static auto third(u32 c, const I& s) -> I { return c == 1 ? affine<2763, 1039, 11>(s) : affine<351, 61, 7>(s); }
            [[nodiscard]] static auto half(u32 c, const I& s) -> I { return c == 1 ? affine<4145, 1019, 11>(s) : affine<1053, 125, 8>(s); }
            // p * (n * p - 2 * sum): a palette value's term of the squared error of the n pixels (colour sum sum) on it.
            // p is 0..255, n * p at most 16 * 255 and the bracket in -8160..4080, so 16-bit products serve.
            [[nodiscard]] static auto entry_term(const I& p, const I& n, const I& two_sum) -> I {
                if constexpr(has_madd) {
                    return madd16(p, mul16(n, p) - two_sum);
                } else {
                    return p * (n * p - two_sum);
                }
            }
            // acc + entry_term(p, n, two_sum).
            [[nodiscard]] static auto add_entry_term(const I& acc, const I& p, const I& n, const I& two_sum) -> I {
                if constexpr(has_madd) {
                    return madd16_add(acc, p, mul16(n, p) - two_sum);
                } else {
                    return acc + p * (n * p - two_sum);
                }
            }

            // A fixed-order (pairwise) sum, minimum and maximum over the 16 pixels.
            [[nodiscard]] static auto sum16(const F (&v)[16]) -> F {
                F s[8];
                for(u32 i = 0; i < 8; ++i) { s[i] = v[i] + v[i + 8]; }
                for(u32 i = 0; i < 4; ++i) { s[i] = s[i] + s[i + 4]; }
                for(u32 i = 0; i < 2; ++i) { s[i] = s[i] + s[i + 2]; }
                return s[0] + s[1];
            }

            [[nodiscard]] static auto min16(const F (&v)[16]) -> F {
                F s[8];
                for(u32 i = 0; i < 8; ++i) { s[i] = min_of(v[i], v[i + 8]); }
                for(u32 i = 0; i < 4; ++i) { s[i] = min_of(s[i], s[i + 4]); }
                for(u32 i = 0; i < 2; ++i) { s[i] = min_of(s[i], s[i + 2]); }
                return min_of(s[0], s[1]);
            }

            [[nodiscard]] static auto max16(const F (&v)[16]) -> F {
                F s[8];
                for(u32 i = 0; i < 8; ++i) { s[i] = max_of(v[i], v[i + 8]); }
                for(u32 i = 0; i < 4; ++i) { s[i] = max_of(s[i], s[i + 4]); }
                for(u32 i = 0; i < 2; ++i) { s[i] = max_of(s[i], s[i + 2]); }
                return max_of(s[0], s[1]);
            }

            static void blend(Solution& to, const Solution& from, const MI& m) {
                for(u32 c = 0; c < 3; ++c) {
                    to.q0[c] = xsimd::select(m, from.q0[c], to.q0[c]);
                    to.q1[c] = xsimd::select(m, from.q1[c], to.q1[c]);
                }
                to.colors = xsimd::select(m, from.colors, to.colors);
                to.error = xsimd::select(to_m(m), from.error, to.error);
                to.index = xsimd::select(m, from.index, to.index);
            }

            void consider(const Solution& s, const MI& active) { blend(best_, s, active & to_mi(s.error < best_.error)); }

            // The lanes a later stage could still improve. (The error never grows, so this is the same as dropping the
            // lanes whose error reached 0 after each stage.)
            [[nodiscard]] auto alive_now() const -> MI { return valid_ & !solid_ & !to_mi(best_.error <= F(0.0f)); }

            // The nearest field to an 8-bit value v in 0..255 (bc1_tables.hpp: nearest_field).
            [[nodiscard]] static auto nearest(u32 c, const I& v) -> I { return c == 1 ? (v * 253 + 385) >> 10 : (v * 249 + 921) >> 11; }

            // The nearest field to an 8-bit value given as a float (clamped to 0..255).
            [[nodiscard]] static auto quantize(u32 c, const F& value) -> I {
                const F v = xsimd::select(value > F(0.0f), xsimd::select(value < F(255.0f), value, F(255.0f)), F(0.0f));
                return nearest(c, to_i(v + F(0.5f)));
            }

            // ---- Exact evaluation ------------------------------------------------------------------------------------

            // The nearest of the first N palette entries for every pixel, and the weighted error. Masked: entry k
            // counts only in lanes whose valid[k] is set.
            template<u32 N, bool Masked>
            [[nodiscard]] auto select_entries(const F (&p)[4][3], const MI (&valid)[4], I& index) const -> F {
                F err[16];
                I packed{0};
                for(u32 i = 0; i < 16; ++i) {
                    F best{0.0f};
                    I best_k{0};
                    for(u32 k = 0; k < N; ++k) {
                        const F d0 = x_[0][i] - p[k][0];
                        const F d1 = x_[1][i] - p[k][1];
                        const F d2 = x_[2][i] - p[k][2];
                        const F d = w_[0] * d0 * d0 + w_[1] * d1 * d1 + w_[2] * d2 * d2;
                        if(k == 0) {
                            best = d;
                            continue;
                        }
                        M less = d < best;
                        if constexpr(Masked) { less = less & to_m(valid[k]); }
                        best = xsimd::select(less, d, best);
                        best_k = xsimd::select(to_mi(less), I(static_cast<i32>(k)), best_k);
                    }
                    packed = packed | (best_k << static_cast<i32>(2 * i));
                    err[i] = best * mask_[i];
                }
                index = packed;
                return sum16(err);
            }

            // select_entries with integers, for integer weights (integer_error_): the same indices and the same error.
            // The error of a block is an integer below 2^24, so the floats of select_entries hold every value exactly,
            // and this is that error. Each entry's distance is computed as 4 * distance + k: the least of those over k is
            // the least distance and, among equal ones, the first entry, as in select_entries.
            //   4 * distance = (2r - 2pr)^2 + (2g - 2pg)^2 + (2b - 2pb)^2 (times the weights), from 16-bit halves:
            //   madd16(drg, drg) for R and G, and madd16((db, k), (db, 1)) = db^2 + k for B and the entry number.
            template<u32 N, bool Masked, bool Unit>
            [[nodiscard]] auto select_entries_int(const I (&p)[4][3], const MI (&valid)[4], I& index) const -> F {
                I prg[N];
                I pb[N];
                for(u32 k = 0; k < N; ++k) {
                    prg[k] = (p[k][0] << 1) | (p[k][1] << 17);
                    pb[k] = p[k][2] << 1;
                }
                const I wrg{iw_[0] | (iw_[1] << 16)};
                const I wb{iw_[2] | (1 << 16)};
                I packed{0};
                I total{0};
                for(u32 i = 0; i < 16; ++i) {
                    I best{0};
                    for(u32 k = 0; k < N; ++k) {
                        const I drg = sub16(xrg_[i], prg[k]);
                        const I db1 = sub16(xb_[i], pb[k]);  // (db, 1)
                        // (db, k): the high half 1 + (k - 1), modulo 2^16.
                        const I dbk = k == 1 ? db1 : db1 + I(static_cast<i32>((k - 1u) << 16));
                        I d;
                        if constexpr(Unit) {
                            d = madd16_add(madd16(drg, drg), dbk, db1);
                        } else {
                            d = madd16_add(madd16(mul16(drg, wrg), drg), mul16(dbk, wb), db1);
                        }
                        if(k == 0) {
                            best = d;
                            continue;
                        }
                        if constexpr(Masked) { d = xsimd::select(valid[k], d, I(std::numeric_limits<i32>::max())); }
                        best = xsimd::min(best, d);
                    }
                    packed = packed | ((best & I(3)) << static_cast<i32>(2 * i));
                    total = total + xsimd::select(opaque_[i], best >> 2, I(0));
                }
                index = packed;
                return to_f(total);
            }

            template<u32 N, bool Masked>
            [[nodiscard]] auto select_entries(const I (&p)[4][3], const MI (&valid)[4], I& index) const -> F {
                if constexpr(has_madd) {
                    if(integer_error_) {
                        return unit_weights_ ? select_entries_int<N, Masked, true>(p, valid, index) : select_entries_int<N, Masked, false>(p, valid, index);
                    }
                }
                F pf[4][3];
                for(u32 k = 0; k < N; ++k) {
                    for(u32 c = 0; c < 3; ++c) { pf[k][c] = to_f(p[k][c]); }
                }
                return select_entries<N, Masked>(pf, valid, index);
            }

            // The decoder's palette for endpoints q0, q1 in the requested mode (4 or 3 per lane), the nearest entry for
            // every pixel, and the exact weighted error. Equal endpoints decode in 3-colour mode in BC1, whatever was
            // requested.
            [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto evaluate(const I (&q0)[3], const I (&q1)[3], const I& colors) const -> Solution {
                SLOP_PROFILE(stage_in_evaluate);
                Solution s;
                for(u32 c = 0; c < 3; ++c) {
                    s.q0[c] = q0[c];
                    s.q1[c] = q1[c];
                }
                s.colors = colors;
                if(!four_only_) {
                    const MI equal = (colors == I(4)) & (pack565(q0) == pack565(q1));
                    s.colors = xsimd::select(equal, xsimd::select(three_, I(3), I(1)), colors);
                }
                const MI is4 = s.colors == I(4);
                I p[4][3];
                for(u32 c = 0; c < 3; ++c) {
                    const I ea = expand(c, q0[c]);
                    const I eb = expand(c, q1[c]);
                    p[0][c] = ea;
                    p[1][c] = xsimd::select(is4, third(c, q0[c] + q0[c] + q1[c]), half(c, q0[c] + q1[c]));
                    p[2][c] = xsimd::select(is4, third(c, q0[c] + q1[c] + q1[c]), eb);
                    p[3][c] = xsimd::select(is4, eb, I(0));
                }
                const MI valid[4] = {MI(true), s.colors > I(1), s.colors > I(2), is4};
                if(xsimd::all(is4)) {
                    s.error = select_entries<4, false>(p, valid, s.index);
                } else if(xsimd::all(s.colors == I(3))) {
                    s.error = select_entries<3, false>(p, valid, s.index);
                } else {
                    s.error = select_entries<4, true>(p, valid, s.index);
                }
                return s;
            }

            // ---- Endpoints from indices ------------------------------------------------------------------------------

            // For one channel and fixed indices: the fields (a, b) within Radius of (base0, base1) with the least exact
            // error, sum over k of P_k * (count_k * P_k - 2 * sum_k) (the squared error up to a constant; exact in 32
            // bits). The first minimum in (a, b) order wins.
            template<u32 Channel, u32 Colors, i32 Radius>
            static void search_channel(const I (&count)[4], const I (&sum)[4], I& q0, I& q1) {
                constexpr i32 side = 2 * Radius + 1;
                constexpr i32 max = max_field(Channel);
                constexpr u32 last = Colors - 1;
                // The candidate fields of each end and their terms of the error (integers: the order of the sum
                // does not matter).
                I two_sum[Colors];
                for(u32 k = 0; k < Colors; ++k) { two_sum[k] = sum[k] + sum[k]; }
                I a[side];
                I b[side];
                I end_a[side];
                I end_b[side];
                for(i32 d = 0; d < side; ++d) {
                    a[d] = clamp_i(q0 + I(d - Radius), 0, max);
                    b[d] = clamp_i(q1 + I(d - Radius), 0, max);
                    end_a[d] = entry_term(expand(Channel, a[d]), count[0], two_sum[0]);
                    end_b[d] = entry_term(expand(Channel, b[d]), count[last], two_sum[last]);
                }
                I best{0};
                for(i32 m = 0; m < side * side; ++m) {
                    const i32 da = m / side;
                    const i32 db = m % side;
                    I v = end_a[da] + end_b[db];
                    if constexpr(Colors == 4) {
                        const I p1 = third(Channel, a[da] + a[da] + b[db]);
                        const I p2 = third(Channel, a[da] + b[db] + b[db]);
                        v = add_entry_term(add_entry_term(v, p1, count[1], two_sum[1]), p2, count[2], two_sum[2]);
                    } else {
                        const I p1 = half(Channel, a[da] + b[db]);
                        v = add_entry_term(v, p1, count[1], two_sum[1]);
                    }
                    if(m == 0) {
                        best = v;
                        q0 = a[da];
                        q1 = b[db];
                        continue;
                    }
                    const MI less = v < best;
                    best = xsimd::select(less, v, best);
                    q0 = xsimd::select(less, a[da], q0);
                    q1 = xsimd::select(less, b[db], q1);
                }
            }

            // Least squares endpoints for fixed indices, then for each channel separately the pair of fields within
            // Radius of their rounding that minimises the exact error for those indices. False in lanes where every
            // pixel has one index.
            template<u32 Colors, i32 Radius>
            [[nodiscard]] auto fit_endpoints(const I& index, I (&q0)[3], I (&q1)[3]) const -> MI {
                SLOP_PROFILE(stage_in_fit);
                // Pixel count and colour sum per index, exact: from the sums over the counted pixels whose index has
                // bit 0 set, bit 1 set, and both (3 colours: indices 1 and 2, never both). Two sums per add: r | b << 16
                // and g | count << 16.
                const I counted = index & opaque_bits_;
                const I both_bits = counted & (counted >> 1);
                I rb_lo{0};
                I rb_hi{0};
                I rb_both{0};
                I g_lo{0};
                I g_hi{0};
                I g_both{0};
                for(u32 i = 0; i < 16; ++i) {
                    const MI lo = (counted & I(static_cast<i32>(1u << (2 * i)))) != I(0);
                    const MI hi = (counted & I(static_cast<i32>(2u << (2 * i)))) != I(0);
                    rb_lo = xsimd::select(lo, rb_lo + xrb_[i], rb_lo);
                    g_lo = xsimd::select(lo, g_lo + xg1_[i], g_lo);
                    rb_hi = xsimd::select(hi, rb_hi + xrb_[i], rb_hi);
                    g_hi = xsimd::select(hi, g_hi + xg1_[i], g_hi);
                    if constexpr(Colors == 4) {
                        const MI both = (both_bits & I(static_cast<i32>(1u << (2 * i)))) != I(0);
                        rb_both = xsimd::select(both, rb_both + xrb_[i], rb_both);
                        g_both = xsimd::select(both, g_both + xg1_[i], g_both);
                    }
                }
                const I low16{0xFFFF};
                const I n_lo = g_lo >> 16;
                const I n_hi = g_hi >> 16;
                const I n_both = g_both >> 16;
                const I s_lo[3] = {rb_lo & low16, g_lo & low16, rb_lo >> 16};
                const I s_hi[3] = {rb_hi & low16, g_hi & low16, rb_hi >> 16};
                const I s_both[3] = {rb_both & low16, g_both & low16, rb_both >> 16};
                I count[4];
                I sum[3][4];
                count[0] = opaque_count_ - n_lo - n_hi + n_both;
                count[1] = n_lo - n_both;
                count[2] = n_hi - n_both;
                count[3] = n_both;
                for(u32 c = 0; c < 3; ++c) {
                    sum[c][0] = total_[c] - s_lo[c] - s_hi[c] + s_both[c];
                    sum[c][1] = s_lo[c] - s_both[c];
                    sum[c][2] = s_hi[c] - s_both[c];
                    sum[c][3] = s_both[c];
                }
                // Weights of the endpoints in palette entry k: (1 - t, t) with t = k / (Colors - 1).
                constexpr f32 step = 1.0f / static_cast<f32>(Colors - 1);
                F aa{0.0f};
                F ab{0.0f};
                F bb{0.0f};
                for(u32 k = 0; k < Colors; ++k) {
                    const f32 t = static_cast<f32>(k) * step;
                    const F n = to_f(count[k]);
                    aa = aa + n * (1.0f - t) * (1.0f - t);
                    ab = ab + n * (1.0f - t) * t;
                    bb = bb + n * t * t;
                }
                const F det = aa * bb - ab * ab;
                const MI ok = to_mi(det > F(1e-4f));  // false: every pixel on one index
                const F inv = F(1.0f) / det;
                for(u32 c = 0; c < 3; ++c) {
                    F ax{0.0f};
                    F bx{0.0f};
                    for(u32 k = 0; k < Colors; ++k) {
                        const f32 t = static_cast<f32>(k) * step;
                        ax = ax + (1.0f - t) * to_f(sum[c][k]);
                        bx = bx + t * to_f(sum[c][k]);
                    }
                    q0[c] = quantize(c, (bb * ax - ab * bx) * inv);
                    q1[c] = quantize(c, (aa * bx - ab * ax) * inv);
                }
                if constexpr(Radius > 0) {
                    search_channel<0, Colors, Radius>(count, sum[0], q0[0], q1[0]);
                    search_channel<1, Colors, Radius>(count, sum[1], q0[1], q1[1]);
                    search_channel<2, Colors, Radius>(count, sum[2], q0[2], q1[2]);
                }
                return ok;
            }

            // From a starting assignment: endpoints from its indices, re-index, repeat while the error drops. Runs on the
            // lanes in active, whose start must use Colors entries.
            template<u32 Colors, i32 Radius>
            void refine(const Solution& start, u32 iterations, MI active) {
                ensure_totals();
                Solution current = start;
                for(u32 it = 0; it < iterations; ++it) {
                    if(!xsimd::any(active)) { return; }
                    I q0[3];
                    I q1[3];
                    active = active & fit_endpoints<Colors, Radius>(current.index, q0, q1);
                    if(!xsimd::any(active)) { return; }
                    const Solution next = evaluate(q0, q1, I(static_cast<i32>(Colors)));
                    // Equal endpoints may decode in another mode; that solution is final.
                    active = active & to_mi(next.error < current.error);
                    blend(current, next, active);
                    consider(current, active);
                    active = active & !to_mi(current.error <= F(0.0f)) & (current.colors == I(static_cast<i32>(Colors)));
                }
            }

            // total_, for fit_endpoints (principal_axis computes it too).
            void ensure_totals() {
                if(have_totals_) { return; }
                I rb{0};
                I g{0};
                for(u32 i = 0; i < 16; ++i) {
                    rb = rb + xsimd::select(opaque_[i], xrb_[i], I(0));
                    g = g + xsimd::select(opaque_[i], xi_[1][i], I(0));
                }
                total_[0] = rb & I(0xFFFF);
                total_[1] = g;
                total_[2] = rb >> 16;
                have_totals_ = true;
            }

            // start is copied first: it may be best_, which the 4-colour pass changes (in other lanes).
            void refine(const Solution& from, i32 radius, u32 iterations, const MI& active) {
                const Solution start = from;
                const MI four = active & (start.colors == I(4));
                const MI three = active & (start.colors == I(3));
                if(xsimd::any(four)) {
                    switch(radius) {
                    case 0: refine<4, 0>(start, iterations, four); break;
                    case 1: refine<4, 1>(start, iterations, four); break;
                    default: refine<4, 2>(start, iterations, four); break;
                    }
                }
                if(xsimd::any(three)) {
                    switch(radius) {
                    case 0: refine<3, 0>(start, iterations, three); break;
                    case 1: refine<3, 1>(start, iterations, three); break;
                    default: refine<3, 2>(start, iterations, three); break;
                    }
                }
            }

            // ---- Single colours --------------------------------------------------------------------------------------

            // The best encodings of one colour: the nearest endpoint; the 4-colour interpolant nearest to it; the
            // 3-colour midpoint nearest to it. For a solid block, the best of these is the best encoding there is.
            void solid_candidates(const I (&colour)[3], const MI& active) {
                I single[3];
                I t0[3];
                I t1[3];
                I h0[3];
                I h1[3];
                for(u32 c = 0; c < 3; ++c) {
                    single[c] = nearest(c, colour[c]);
                    t0[c] = gather(wide_tables.third0[c], colour[c]);
                    t1[c] = gather(wide_tables.third1[c], colour[c]);
                    h0[c] = gather(wide_tables.half0[c], colour[c]);
                    h1[c] = gather(wide_tables.half1[c], colour[c]);
                }
                consider(evaluate(single, single, xsimd::select(four_, I(4), I(3))), active);
                const MI four = active & four_;
                if(xsimd::any(four)) {
                    // Equal endpoints would decode in 3-colour mode: move one channel to another pair with the same
                    // 2a + b, which keeps the interpolant.
                    if(!four_only_) {
                        MI pending = pack565(t0) == pack565(t1);
                        for(u32 c = 0; c < 3; ++c) {
                            const I m = t0[c];
                            const MI down = pending & (m >= I(1)) & (m + I(2) <= I(max_field(c)));
                            t0[c] = xsimd::select(down, m - I(1), t0[c]);
                            t1[c] = xsimd::select(down, m + I(2), t1[c]);
                            pending = pending & !down;
                            const MI up = pending & (m >= I(2)) & (m + I(1) <= I(max_field(c)));
                            t0[c] = xsimd::select(up, m + I(1), t0[c]);
                            t1[c] = xsimd::select(up, m - I(2), t1[c]);
                            pending = pending & !up;
                        }
                    }
                    consider(evaluate(t0, t1, I(4)), four);
                }
                const MI three = active & three_;
                if(xsimd::any(three)) { consider(evaluate(h0, h1, I(3)), three); }
            }

            // ---- Realtime --------------------------------------------------------------------------------------------

            void principal_axis() {
                // Integer moments: n * covariance = n * sum(xy) - sum(x) * sum(y) is exact in 32 bits.
                I s[3] = {I(0), I(0), I(0)};
                I ss[6] = {I(0), I(0), I(0), I(0), I(0), I(0)};  // rr rg rb gg gb bb
                for(u32 i = 0; i < 16; ++i) {
                    const I r = xsimd::select(opaque_[i], xi_[0][i], I(0));
                    const I g = xsimd::select(opaque_[i], xi_[1][i], I(0));
                    const I b = xsimd::select(opaque_[i], xi_[2][i], I(0));
                    s[0] = s[0] + r;
                    s[1] = s[1] + g;
                    s[2] = s[2] + b;
                    // Products of 8-bit values fit the low 16 bits of a lane (the high half stays 0).
                    ss[0] = ss[0] + mul16(r, r);
                    ss[1] = ss[1] + mul16(r, g);
                    ss[2] = ss[2] + mul16(r, b);
                    ss[3] = ss[3] + mul16(g, g);
                    ss[4] = ss[4] + mul16(g, b);
                    ss[5] = ss[5] + mul16(b, b);
                }
                const I n = opaque_count_;
                for(u32 c = 0; c < 3; ++c) {
                    mean_[c] = to_f(s[c]) / to_f(n);
                    total_[c] = s[c];
                }
                have_totals_ = true;
                constexpr u32 entry[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
                F cov[3][3];
                for(u32 a = 0; a < 3; ++a) {
                    for(u32 b = 0; b < 3; ++b) { cov[a][b] = to_f(n * ss[entry[a][b]] - s[a] * s[b]) * scale_[a] * scale_[b]; }
                }
                // The largest diagonal entry (the first of equals) and its column.
                F largest = cov[0][0];
                const M one = cov[1][1] > largest;
                largest = xsimd::select(one, cov[1][1], largest);
                const M two = cov[2][2] > largest;
                largest = xsimd::select(two, cov[2][2], largest);
                const M usable = largest > F(0.0f);  // otherwise keep (1, 1, 1)
                // Scaled so the largest entry is 1, the iterates stay small without normalising each step (only the
                // direction matters).
                const F unit = F(1.0f) / largest;
                for(auto& row : cov) {
                    for(F& e : row) { e = e * unit; }
                }
                F v[3];
                for(u32 r = 0; r < 3; ++r) { v[r] = xsimd::select(two, cov[r][2], xsimd::select(one, cov[r][1], cov[r][0])); }
                for(u32 it = 0; it < power_iterations; ++it) {
                    F next[3];
                    for(u32 r = 0; r < 3; ++r) { next[r] = cov[r][0] * v[0] + cov[r][1] * v[1] + cov[r][2] * v[2]; }
                    for(u32 r = 0; r < 3; ++r) { v[r] = next[r]; }
                }
                const M nonzero = xsimd::abs(v[0]) + xsimd::abs(v[1]) + xsimd::abs(v[2]) > F(0.0f);
                for(u32 c = 0; c < 3; ++c) { axis_[c] = xsimd::select(usable & nonzero, v[c], F(1.0f)); }
            }

            void project(const F (&axis)[3], F (&t)[16]) const {
                const F a0 = axis[0] * scale_[0];
                const F a1 = axis[1] * scale_[1];
                const F a2 = axis[2] * scale_[2];
                for(u32 i = 0; i < 16; ++i) { t[i] = x_[0][i] * a0 + x_[1][i] * a1 + x_[2][i] * a2; }
            }

            void realtime() {
                // Solid: every counted pixel has the colour of the first one.
                I reference{0};
                I first_colour[3] = {I(0), I(0), I(0)};
                for(u32 i = 16; i-- > 0;) {
                    reference = xsimd::select(opaque_[i], rgba_[i], reference);
                    for(u32 c = 0; c < 3; ++c) { first_colour[c] = xsimd::select(opaque_[i], xi_[c][i], first_colour[c]); }
                }
                I differs{0};
                for(u32 i = 0; i < 16; ++i) { differs = differs | xsimd::select(opaque_[i], (rgba_[i] ^ reference) & I(0x00FFFFFF), I(0)); }
                solid_ = valid_ & (differs == I(0));
                if(xsimd::any(solid_)) { solid_candidates(first_colour, solid_); }
                const MI rest = valid_ & !solid_;
                if(!xsimd::any(rest)) { return; }

                principal_axis();
                // The counted pixels with the lowest and highest projection (the first of equals).
                F t[16];
                project(axis_, t);
                F low[16];
                F high[16];
                for(u32 i = 0; i < 16; ++i) {
                    low[i] = xsimd::select(mask_[i] > F(0.0f), t[i], F(infinity));
                    high[i] = xsimd::select(mask_[i] > F(0.0f), t[i], F(-infinity));
                }
                const F low_t = min16(low);
                const F high_t = max16(high);
                I lo[3] = {I(0), I(0), I(0)};
                I hi[3] = {I(0), I(0), I(0)};
                for(u32 i = 16; i-- > 0;) {
                    const MI at_low = to_mi(low[i] == low_t);
                    const MI at_high = to_mi(high[i] == high_t);
                    for(u32 c = 0; c < 3; ++c) {
                        lo[c] = xsimd::select(at_low, xi_[c][i], lo[c]);
                        hi[c] = xsimd::select(at_high, xi_[c][i], hi[c]);
                    }
                }
                for(u32 c = 0; c < 3; ++c) {
                    low_[c] = nearest(c, lo[c]);
                    high_[c] = nearest(c, hi[c]);
                }
                // Indices from the position between the extremes, then least squares. The block is not solid, so the
                // extremes differ, but their projections may still be equal when the axis is degenerate.
                const I colors = xsimd::select(four_, I(4), I(3));
                const MI spread = rest & to_mi(high_t > low_t);
                if(xsimd::any(spread)) {
                    const F top = to_f(colors - I(1));
                    const F to_index = top / (high_t - low_t);
                    Solution start;
                    start.colors = colors;
                    I packed{0};
                    for(u32 i = 0; i < 16; ++i) {
                        F k = xsimd::floor((t[i] - low_t) * to_index + F(0.5f));
                        k = xsimd::select(k < F(0.0f), F(0.0f), xsimd::select(top < k, top, k));
                        packed = packed | (to_i(k) << static_cast<i32>(2 * i));
                    }
                    start.index = packed;
                    refine(start, 0, realtime_iterations, spread);
                }
                // Least squares fails when every pixel got one index: the extremes themselves.
                const MI unset = rest & !to_mi(best_.error < F(infinity));
                if(xsimd::any(unset)) { consider(evaluate(low_, high_, colors), unset); }
            }

            // ---- Fast, Balanced --------------------------------------------------------------------------------------

            void fast(const MI& active) { refine(best_, refine_radius, fast_iterations, active); }

            void balanced_front(const MI& active) {
                // Opaque BC1 blocks that may use the 3-colour mode: its own fit from the axis extremes (blocks with
                // transparent pixels use the mode from the start).
                const MI three = active & four_ & three_;
                if(xsimd::any(three)) {
                    const Solution start = evaluate(low_, high_, I(3));
                    consider(start, three);
                    refine(start, refine_radius, three_color_iterations, three);
                }
                // Near-flat blocks: the mean as one palette entry (from the single-colour tables).
                const MI flat = active & to_mi(best_.error <= flat_gate * gate_unit_);
                if(xsimd::any(flat)) {
                    const F before = best_.error;
                    I mean[3];
                    for(u32 c = 0; c < 3; ++c) { mean[c] = to_i(mean_[c] + F(0.5f)); }
                    solid_candidates(mean, flat);
                    const MI better = flat & to_mi(best_.error < before);
                    if(xsimd::any(better)) { refine(best_, refine_radius, fast_iterations, better); }
                }
            }

            // The cluster fit of Balanced, near the clusters of the best solution so far (which uses Colors), for the
            // lanes not yet within the cluster gate.
            template<u32 Colors>
            void balanced_cluster(const MI& lanes) {
                I at0;
                I at1;
                sort_along_best(lanes, at0, at1);
                refine_split(scan_window<Colors>(at0, at1, lanes), Colors, lanes);
            }

            // ---- Cluster fit -----------------------------------------------------------------------------------------

            // The points of every lane: colour keys, leaders, weights. Transparent pixels match no other pixel.
            void build_points() {
                SLOP_PROFILE(stage_in_build_points);
                // Transparent pixels get keys of their own (above every colour), so they equal no other pixel.
                I key[16];
                for(u32 i = 0; i < 16; ++i) { key[i] = xsimd::select(opaque_[i], rgba_[i] & I(0x00FFFFFF), I(static_cast<i32>(0x01000000u | i))); }
                // Each pair once: for i < j, j has an earlier equal pixel (the first such i is its leader), and i one
                // more of its colour after it.
                MI found[16];
                I same[16];
                for(u32 i = 0; i < 16; ++i) {
                    found[i] = MI(false);
                    first_[i] = I(static_cast<i32>(i));
                    same[i] = I(1);
                }
                for(u32 i = 0; i < 16; ++i) {
                    for(u32 j = i + 1; j < 16; ++j) {
                        const MI equal = key[i] == key[j];
                        first_[j] = xsimd::select(equal & !found[j], I(static_cast<i32>(i)), first_[j]);
                        found[j] = found[j] | equal;
                        same[i] = xsimd::select(equal, same[i] + I(1), same[i]);
                    }
                }
                I count{0};
                for(u32 i = 0; i < 16; ++i) {
                    leader_[i] = opaque_[i] & !found[i];
                    const I w = xsimd::select(leader_[i], same[i], I(0));
                    wrb_[i] = mul16(xrb_[i], w | (w << 16));
                    wgw_[i] = mul16(xg1_[i], w | (w << 16));
                    count = xsimd::select(leader_[i], count + I(1), count);
                }
                count_ = count;
                points_built_ = true;
            }

            // The points of the active lanes, sorted along the principal axis the first time.
            void ensure_points(const MI& active) {
                if(!points_built_) { build_points(); }
                const MI fresh = active & !have_points_;
                if(xsimd::any(fresh)) { (void)sort_points(axis_, fresh); }
                have_points_ = have_points_ | active;
            }

            // Sorts the points along an axis of the weighted space (ascending, equal keys in pixel order of their
            // leaders), in the active lanes; true in the lanes where the order changed. The rank of a colour is the
            // number of points before it.
            auto sort_points(const F (&axis)[3], const MI& active) -> MI {
                SLOP_PROFILE(stage_in_sort_points);
                const F a0 = axis[0] * scale_[0];
                const F a1 = axis[1] * scale_[1];
                const F a2 = axis[2] * scale_[2];
                F key[16];
                for(u32 i = 0; i < 16; ++i) { key[i] = x_[0][i] * a0 + x_[1][i] * a1 + x_[2][i] * a2; }
                // Point m comes before pixel i when key[m] < key[i], or the keys are equal and m < first_[i]. Each pair
                // m < i once: m before i is key[m] < key[i] or (not key[i] < key[m] and m < first_[i]); i before m is
                // key[i] < key[m] (first_[m] <= m < i). The keys are finite.
                I rank[16];
                for(u32 i = 0; i < 16; ++i) { rank[i] = I(0); }
                for(u32 i = 1; i < 16; ++i) {
                    for(u32 m = 0; m < i; ++m) {
                        const MI less = to_mi(key[m] < key[i]);
                        const MI greater = to_mi(key[i] < key[m]);
                        const MI m_first = leader_[m] & (less | (!greater & (I(static_cast<i32>(m)) < first_[i])));
                        rank[i] = xsimd::select(m_first, rank[i] + I(1), rank[i]);
                        rank[m] = xsimd::select(leader_[i] & greater, rank[m] + I(1), rank[m]);
                    }
                }
                MI changed{false};
                for(u32 i = 0; i < 16; ++i) {
                    changed = changed | (leader_[i] & (rank[i] != rank_[i]));
                    rank_[i] = xsimd::select(active, rank[i], rank_[i]);
                }
                return changed & active;
            }

            void prefix(Prefix& s) const {
                SLOP_PROFILE(stage_in_prefix);
                // Integer sums, two per lane (wrb_, wgw_), as floats: every sum is an integer at most 16 * 255, so the
                // floats are exact whatever the order. From n = the most points of any lane on, every point is in.
                for(u32 c = 0; c < 3; ++c) { F(0.0f).store_aligned(s.x[c][0]); }
                F(0.0f).store_aligned(s.w[0]);
                const auto n_max = static_cast<u32>(xsimd::reduce_max(count_));
                const I low16{0xFFFF};
                for(u32 n = 1; n <= 16; ++n) {
                    if(n > n_max) {
                        F::load_aligned(s.w[n - 1]).store_aligned(s.w[n]);
                        for(u32 c = 0; c < 3; ++c) { F::load_aligned(s.x[c][n - 1]).store_aligned(s.x[c][n]); }
                        continue;
                    }
                    I rb{0};
                    I gw{0};
                    for(u32 i = 0; i < 16; ++i) {
                        const MI in = rank_[i] < I(static_cast<i32>(n));
                        rb = xsimd::select(in, rb + wrb_[i], rb);
                        gw = xsimd::select(in, gw + wgw_[i], gw);
                    }
                    to_f(gw >> 16).store_aligned(s.w[n]);
                    to_f(rb & low16).store_aligned(s.x[0][n]);
                    to_f(gw & low16).store_aligned(s.x[1][n]);
                    to_f(rb >> 16).store_aligned(s.x[2][n]);
                }
            }

            // Error of the least squares endpoints a, b for cluster moments with a and b snapped to the 565 grid, up to
            // a constant (the weighted sum of the squared colours). Infinite when the moments are degenerate (all
            // weight on one palette entry).
            [[nodiscard]] auto split_error(const F& aa, const F& ab, const F& bb, const F (&ax)[3], const F (&bx)[3]) const -> F {
                const F det = aa * bb - ab * ab;
                const M valid = det > F(1e-4f);
                const F inv = F(1.0f) / xsimd::select(valid, det, F(1.0f));
                F e{0.0f};
                for(u32 c = 0; c < 3; ++c) {
                    // The nearest field (rounding the scaled value), expanded as the decoder does: (q * m + o) >> 6 with
                    // m, o = 527, 23 (5 bits) or 259, 33 (6 bits). In floats every step is exact (q * m + o stays below
                    // 2^24, and m / 64, o / 64 are exact), so this equals expand() without integer multiplies. AVX-512
                    // reads the 5-bit expansions from a 32-entry table instead (vpermt2ps), the same values.
                    const f32 to_field = static_cast<f32>(max_field(c)) / 255.0f;
                    const f32 m = c == 1 ? 259.0f / 64.0f : 527.0f / 64.0f;
                    const f32 o = c == 1 ? 33.0f / 64.0f : 23.0f / 64.0f;
                    const auto snap = [=](const F& v) {
                        const F clamped = xsimd::select(v > F(0.0f), xsimd::select(v < F(255.0f), v, F(255.0f)), F(0.0f));
#if XSIMD_WITH_AVX512BW
                        if constexpr(zmm) {
                            if(c != 1) {
                                const __m512i q = _mm512_cvttps_epi32(clamped * to_field + F(0.5f));
                                return F(_mm512_permutex2var_ps(_mm512_load_ps(expand5_table.v), q, _mm512_load_ps(expand5_table.v + 16)));
                            }
                        }
#endif
                        const F q = xsimd::floor(clamped * to_field + F(0.5f));
                        return xsimd::floor(q * m + F(o));
                    };
                    const F a = snap((bb * ax[c] - ab * bx[c]) * inv);
                    const F b = snap((aa * bx[c] - ab * ax[c]) * inv);
                    const F t = aa * a * a + bb * b * b + 2.0f * ab * a * b - 2.0f * a * ax[c] - 2.0f * b * bx[c];
                    e = e + (unit_weights_ ? t : w_[c] * t);  // 1 * t == t: the same error without the multiply
                }
                return xsimd::select(valid, e, F(infinity));
            }

            // Per-cluster-end bests of a scan: best[l] and best_at[l] = (i << 5) | j for clusters ending at last = l + 1.
            struct Scan {
                F best[16];
                I at[16];
            };

            void scan_init(Scan& r) const {
                for(u32 l = 0; l < 16; ++l) {
                    r.best[l] = F(infinity);
                    r.at[l] = I(0);
                }
            }

            // Scores one (i, j) for every cluster end `last` from `from` to `to`, valid where active and last is in
            // [lower, n]; keeps the strictly better ones.
            template<u32 Colors>
            void score(Scan& r, const Prefix& s, const MI& active, const F& w0, const F (&x0)[3], const F& wj, const F (&xj)[3], const I& lower, const I& at, u32 from, u32 to) const {
                const F w16 = F::load_aligned(s.w[16]);
                F x16[3];
                for(u32 c = 0; c < 3; ++c) { x16[c] = F::load_aligned(s.x[c][16]); }
                constexpr f32 third1 = 1.0f / 3.0f;
                constexpr f32 third2 = 2.0f / 3.0f;
                for(u32 last = from; last <= to; ++last) {
                    const M valid = to_m(active & (I(static_cast<i32>(last)) >= lower) & (I(static_cast<i32>(last)) <= count_));
                    if(!xsimd::any(valid)) { continue; }
                    const F w_to = F::load_aligned(s.w[last]);
                    F ax[3];
                    F bx[3];
                    F aa;
                    F bb;
                    F ab;
                    if constexpr(Colors == 3) {
                        const F w1 = w_to - w0;
                        aa = w0 + 0.25f * w1;
                        bb = (w16 - w_to) + 0.25f * w1;
                        ab = 0.25f * w1;
                        for(u32 c = 0; c < 3; ++c) {
                            const F x_to = F::load_aligned(s.x[c][last]);
                            const F x1 = x_to - x0[c];
                            ax[c] = x0[c] + 0.5f * x1;
                            bx[c] = (x16[c] - x_to) + 0.5f * x1;
                        }
                    } else {
                        const F w1 = wj - w0;
                        const F w2 = w_to - wj;
                        aa = w0 + (4.0f / 9.0f) * w1 + (1.0f / 9.0f) * w2;
                        bb = (w16 - w_to) + (1.0f / 9.0f) * w1 + (4.0f / 9.0f) * w2;
                        ab = (2.0f / 9.0f) * (w1 + w2);
                        for(u32 c = 0; c < 3; ++c) {
                            const F x_to = F::load_aligned(s.x[c][last]);
                            const F x1 = xj[c] - x0[c];
                            const F x2 = x_to - xj[c];
                            ax[c] = x0[c] + third2 * x1 + third1 * x2;
                            bx[c] = (x16[c] - x_to) + third1 * x1 + third2 * x2;
                        }
                    }
                    const F e = xsimd::select(valid, split_error(aa, ab, bb, ax, bx), F(infinity));
                    const u32 l = last - 1;
                    const M less = e < r.best[l];
                    r.best[l] = xsimd::select(less, e, r.best[l]);
                    r.at[l] = xsimd::select(to_mi(less), at, r.at[l]);
                }
            }

            // The best split of a scan (the least error, then the smallest cluster end).
            template<u32 Colors>
            [[nodiscard]] static auto best_split(const Scan& r) -> Split {
                Split top;
                top.error = min16(r.best);
                I at{0};
                I last{1};
                for(u32 l = 16; l-- > 0;) {
                    const MI equal = to_mi(r.best[l] == top.error);
                    at = xsimd::select(equal, r.at[l], at);
                    last = xsimd::select(equal, I(static_cast<i32>(l + 1)), last);
                }
                top.i = at >> 5;
                top.j = Colors == 3 ? last : (at & I(31));
                top.k = Colors == 3 ? I(0) : last;
                return top;
            }

            // The best K splits of a scan: the best split for each cluster end, inserted in order into a list kept
            // sorted by error (an equal error goes after the ones already there).
            template<u32 Colors, u32 K>
            static void best_splits(const Scan& r, Split (&top)[K]) {
                for(u32 l = 0; l < 16; ++l) {
                    Split s;
                    s.error = r.best[l];
                    s.i = r.at[l] >> 5;
                    s.j = Colors == 3 ? I(static_cast<i32>(l + 1)) : (r.at[l] & I(31));
                    s.k = Colors == 3 ? I(0) : I(static_cast<i32>(l + 1));
                    const M enter = s.error < top[K - 1].error;
                    if(!xsimd::any(enter)) { continue; }
                    Split old[K];
                    for(u32 m = 0; m < K; ++m) { old[m] = top[m]; }
                    for(u32 m = 0; m < K; ++m) {
                        // s goes to the first position whose entry it beats; the entries from there on move down one.
                        const M beats_here = m == K - 1 ? M(true) : (s.error < old[m].error);
                        const M beats_above = m == 0 ? M(false) : (s.error < old[m - 1].error);
                        const M shift = enter & beats_above;
                        const M place = enter & beats_here & !beats_above;
                        const MI shift_i = to_mi(shift);
                        const MI place_i = to_mi(place);
                        const Split& above = m == 0 ? old[0] : old[m - 1];
                        top[m].error = xsimd::select(shift, above.error, xsimd::select(place, s.error, old[m].error));
                        top[m].i = xsimd::select(shift_i, above.i, xsimd::select(place_i, s.i, old[m].i));
                        top[m].j = xsimd::select(shift_i, above.j, xsimd::select(place_i, s.j, old[m].j));
                        top[m].k = xsimd::select(shift_i, above.k, xsimd::select(place_i, s.k, old[m].k));
                    }
                }
            }

            // Every split of the sorted points into contiguous clusters (all i <= j <= last <= n), in the active lanes.
            template<u32 Colors>
            void scan_all(Scan& r, const MI& active) const {
                Prefix s;
                prefix(s);
                scan_init(r);
                const auto n_max = static_cast<u32>(xsimd::reduce_max(xsimd::select(active, count_, I(0))));
                for(u32 i = 0; i <= n_max; ++i) {
                    const MI at_i = active & (I(static_cast<i32>(i)) <= count_);
                    if(!xsimd::any(at_i)) { break; }
                    const F w0 = F::load_aligned(s.w[i]);
                    F x0[3];
                    for(u32 c = 0; c < 3; ++c) { x0[c] = F::load_aligned(s.x[c][i]); }
                    if constexpr(Colors == 3) {
                        score<3>(r, s, at_i, w0, x0, w0, x0, I(static_cast<i32>(i)), I(static_cast<i32>(i << 5)), i < 1 ? 1 : i, n_max);
                    } else {
                        for(u32 j = i; j <= n_max; ++j) {
                            const MI at_j = at_i & (I(static_cast<i32>(j)) <= count_);
                            if(!xsimd::any(at_j)) { break; }
                            const F wj = F::load_aligned(s.w[j]);
                            F xj[3];
                            for(u32 c = 0; c < 3; ++c) { xj[c] = F::load_aligned(s.x[c][j]); }
                            score<4>(r, s, at_j, w0, x0, wj, xj, I(static_cast<i32>(j)), I(static_cast<i32>((i << 5) | j)), j < 1 ? 1 : j, n_max);
                        }
                    }
                }
            }

            // Splits whose cluster starts lie within `window` of at0 (and at1), in the active lanes. Those positions
            // differ per lane, so their prefix sums are gathered.
            template<u32 Colors>
            [[nodiscard]] auto scan_window(const I& at0, const I& at1, const MI& active) const -> Split {
                Prefix s;
                prefix(s);
                Scan r;
                scan_init(r);
                const auto n_max = static_cast<u32>(xsimd::reduce_max(xsimd::select(active, count_, I(0))));
                const I lane = I::load_unaligned(lane_index);
                const auto load_at = [&lane](const f32* base, const I& index) { return F::gather(base, clamp_i(index, 0, 16) * static_cast<i32>(W) + lane); };
                for(i32 di = -window; di <= window; ++di) {
                    const I i = at0 + I(di);
                    const MI at_i = active & (i >= I(0)) & (i <= count_);
                    if(!xsimd::any(at_i)) { continue; }
                    const F w0 = load_at(&s.w[0][0], i);
                    F x0[3];
                    for(u32 c = 0; c < 3; ++c) { x0[c] = load_at(&s.x[c][0][0], i); }
                    if constexpr(Colors == 3) {
                        score<3>(r, s, at_i, w0, x0, w0, x0, i, i << 5, 1, n_max);
                    } else {
                        for(i32 dj = -window; dj <= window; ++dj) {
                            const I j = at1 + I(dj);
                            const MI at_j = at_i & (j >= i) & (j <= count_);
                            if(!xsimd::any(at_j)) { continue; }
                            const F wj = load_at(&s.w[0][0], j);
                            F xj[3];
                            for(u32 c = 0; c < 3; ++c) { xj[c] = load_at(&s.x[c][0][0], j); }
                            score<4>(r, s, at_j, w0, x0, wj, xj, j, (i << 5) | j, 1, n_max);
                        }
                    }
                }
                return best_split<Colors>(r);
            }

            // The pixel indices a split stands for.
            [[nodiscard]] auto split_indices(const Split& split, u32 colors) const -> I {
                I packed{0};
                for(u32 i = 0; i < 16; ++i) {
                    const I r = rank_[i];
                    I k = xsimd::select(r >= split.i, I(1), I(0)) + xsimd::select(r >= split.j, I(1), I(0));
                    if(colors == 4) { k = k + xsimd::select(r >= split.k, I(1), I(0)); }
                    k = xsimd::select(opaque_[i], k, I(0));
                    packed = packed | (k << static_cast<i32>(2 * i));
                }
                return packed;
            }

            // Endpoints from a split, refined.
            void refine_split(const Split& split, u32 colors, const MI& active) {
                const MI go = active & to_mi(split.error < F(infinity));
                if(!xsimd::any(go)) { return; }
                Solution start;
                start.colors = I(static_cast<i32>(colors));
                start.index = split_indices(split, colors);
                if(colors == 4) {
                    refine<4, refine_radius>(start, split_iterations, go);
                } else {
                    refine<3, refine_radius>(start, split_iterations, go);
                }
            }

            // Sorts the points along the endpoints of the best solution, and returns where its index 1 and index 2
            // clusters start in that order (its clusters are nearly contiguous there).
            void sort_along_best(const MI& active, I& at0, I& at1) {
                ensure_points(active);
                F axis[3];
                for(u32 c = 0; c < 3; ++c) { axis[c] = to_f(expand(c, best_.q1[c]) - expand(c, best_.q0[c])) * scale_[c]; }
                const MI nonzero = active & to_mi(xsimd::abs(axis[0]) + xsimd::abs(axis[1]) + xsimd::abs(axis[2]) > F(0.0f));
                if(xsimd::any(nonzero)) { (void)sort_points(axis, nonzero); }
                I count0{0};
                I count1{0};
                for(u32 i = 0; i < 16; ++i) {
                    const I k = index_at(best_.index, i);
                    count0 = xsimd::select(leader_[i] & (k == I(0)), count0 + I(1), count0);
                    count1 = xsimd::select(leader_[i] & (k == I(1)), count1 + I(1), count1);
                }
                at0 = count0;
                at1 = count0 + count1;
            }

            // ---- High, Production ------------------------------------------------------------------------------------

            // Every split of the points along the best endpoints (4-colour mode; 3-colour mode for blocks with
            // transparent pixels), for the lanes not yet within the cluster gate.
            template<u32 Colors>
            void high_of(const MI& lanes) {
                I at0;
                I at1;
                sort_along_best(lanes, at0, at1);
                Scan r;
                scan_all<Colors>(r, lanes);
                refine_split(best_split<Colors>(r), Colors, lanes);
            }

            // Least squares endpoints of a split, as floats, for the next axis (the principal axis where degenerate).
            void split_axis(const Split& split, u32 colors, F (&axis)[3]) const {
                const I index = split_indices(split, colors);
                F aa{0.0f};
                F ab{0.0f};
                F bb{0.0f};
                F ax[3] = {F(0.0f), F(0.0f), F(0.0f)};
                F bx[3] = {F(0.0f), F(0.0f), F(0.0f)};
                const f32 step = colors == 4 ? 1.0f / 3.0f : 0.5f;
                for(u32 i = 0; i < 16; ++i) {
                    const M counted = to_m(opaque_[i]);
                    const F t = to_f(index_at(index, i)) * step;
                    const F u = F(1.0f) - t;
                    aa = aa + xsimd::select(counted, u * u, F(0.0f));
                    ab = ab + xsimd::select(counted, u * t, F(0.0f));
                    bb = bb + xsimd::select(counted, t * t, F(0.0f));
                    for(u32 c = 0; c < 3; ++c) {
                        ax[c] = ax[c] + xsimd::select(counted, u * x_[c][i], F(0.0f));
                        bx[c] = bx[c] + xsimd::select(counted, t * x_[c][i], F(0.0f));
                    }
                }
                const F det = aa * bb - ab * ab;
                const M usable = det > F(1e-4f);
                for(u32 c = 0; c < 3; ++c) {
                    const F a = (bb * ax[c] - ab * bx[c]) / det;
                    const F b = (aa * bx[c] - ab * ax[c]) / det;
                    axis[c] = xsimd::select(usable, (b - a) * scale_[c], axis_[c]);  // the direction in the weighted space
                }
            }

            void hill_climb(MI active) {
                for(u32 step = 0; step < hill_climb_steps; ++step) {
                    active = active & to_mi(best_.error > F(0.0f));
                    if(!xsimd::any(active)) { return; }
                    const I colors = xsimd::select(best_.colors == I(1), xsimd::select(four_, I(4), I(3)), best_.colors);
                    Solution step_best = best_;
                    constexpr i32 deltas[2] = {-1, 1};
                    for(u32 c = 0; c < 3; ++c) {
                        for(u32 end = 0; end < 2; ++end) {
                            for(const i32 delta : deltas) {
                                I q0[3] = {best_.q0[0], best_.q0[1], best_.q0[2]};
                                I q1[3] = {best_.q1[0], best_.q1[1], best_.q1[2]};
                                I& f = end == 0 ? q0[c] : q1[c];
                                f = f + I(delta);
                                const MI inside = active & (f >= I(0)) & (f <= I(max_field(c)));
                                if(!xsimd::any(inside)) { continue; }
                                const Solution s = evaluate(q0, q1, colors);
                                blend(step_best, s, inside & to_mi(s.error < step_best.error));
                            }
                        }
                    }
                    active = active & to_mi(step_best.error < best_.error);
                    blend(best_, step_best, active);
                }
            }

            // One mode of Production: the iterated cluster fit.
            template<u32 Colors>
            void production_rounds_of(MI active) {
                for(u32 round = 0; round < production_rounds; ++round) {
                    if(!xsimd::any(active)) { return; }
                    Scan r;
                    scan_all<Colors>(r, active);
                    Split top[production_splits];
                    best_splits<Colors>(r, top);
                    for(const Split& split : top) { refine_split(split, Colors, active); }
                    const MI next = active & to_mi(top[0].error < F(infinity));
                    if(!xsimd::any(next)) { return; }
                    F axis[3];
                    split_axis(top[0], Colors, axis);
                    active = next & sort_points(axis, next);
                }
            }

            // Production, for the lanes alive after High: the iterated cluster fit in each mode the block allows, from
            // the principal axis (4 colours first), then the hill climb.
            void production4(const MI& lanes) {
                ensure_points(lanes);
                (void)sort_points(axis_, lanes);
                production_rounds_of<4>(lanes);
            }

            // Opaque blocks: one round of the 3-colour mode is enough (more rounds gain next to nothing).
            void production3_single(const MI& lanes) {
                ensure_points(lanes);
                (void)sort_points(axis_, lanes);
                Scan r;
                scan_all<3>(r, lanes);
                refine_split(best_split<3>(r), 3, lanes);
            }

            void production3_rounds(const MI& lanes) {
                ensure_points(lanes);
                (void)sort_points(axis_, lanes);
                production_rounds_of<3>(lanes);
            }
        };

        // One chunk of n <= chunk blocks: block b is pixels[16 b ..] and goes to out + b * stride.
        template<class Arch>
        void encode_chunk(const u32* pixels, u32 n, const KernelParams& params, u8* out, std::size_t stride, State& state) {
            using Kernel = ColorKernel<Arch>;
            constexpr u32 W = Kernel::W;
            u32 ids[chunk];
            for(u32 b = 0; b < n; ++b) { ids[b] = b; }
            const auto lanes_at = [n](u32 g) { return n - g < W ? n - g : W; };
            if(params.tier < Tier::Balanced) {
                for(u32 g = 0; g < n; g += W) {
                    Kernel kernel{pixels, ids + g, lanes_at(g), params};
                    kernel.front(params.tier);
                    kernel.store(out, stride);
                }
                return;
            }
            for(u32 g = 0; g < n; g += W) {
                Kernel kernel{pixels, ids + g, lanes_at(g), params};
                kernel.front(params.tier);
                kernel.count_points();
                kernel.save(state, lanes_at(g), 0, move_best | move_axis);
            }
            // A stage on the blocks that need it, packed W to a vector. keep: the codes it leaves as they are (those
            // of its own and earlier stages, and of the stages after it that it must not change).
            const auto pass = [&](u32 bit, u32 keep, u32 in, u32 out_fields) {
                // In order of the key (counting sort): the split scans run to the most points of a vector.
                const i32* key = (bit & want_cluster) != 0 ? state.order : state.points;
                u32 found[chunk];
                u32 m = 0;
                u32 start[17 * 17 + 1] = {};
                for(u32 b = 0; b < n; ++b) {
                    if((static_cast<u32>(state.code[b]) & bit) != 0) {
                        found[m++] = b;
                        ++start[key[b] + 1];
                    }
                }
                if(m == 0) { return; }
                for(u32 k = 1; k < 17 * 17 + 1; ++k) { start[k] += start[k - 1]; }
                u32 list[chunk];
                for(u32 k = 0; k < m; ++k) { list[start[key[found[k]]]++] = found[k]; }
                for(u32 g = 0; g < m; g += W) {
                    const u32 lanes = m - g < W ? m - g : W;
                    Kernel kernel{pixels, list + g, lanes, params};
                    kernel.restore(state, in);
                    kernel.stage(bit);
                    kernel.save(state, lanes, keep, out_fields);
                }
            };
            const bool high = params.tier >= Tier::High;
            const bool production = params.tier >= Tier::Production;
            const u32 cluster_out = move_best | (high ? move_rank : 0u);
            pass(want_cluster4, want_cluster, move_best | move_axis, cluster_out);
            pass(want_cluster3, want_cluster, move_best | move_axis, cluster_out);
            if(high) {
                pass(want_high4, want_cluster | want_high, move_best | move_axis | move_rank, move_best);
                pass(want_high3, want_cluster | want_high, move_best | move_axis | move_rank, move_best);
            }
            if(production) {
                // The production stages of a block are chosen when it enters Production: these passes keep the codes.
                pass(want_production4, want_all, move_best | move_axis, move_best);
                pass(want_production3_single, want_all, move_best | move_axis, move_best);
                pass(want_production3_rounds, want_all, move_best | move_axis, move_best);
                pass(want_hill_climb, want_all, move_best, move_best);
            }
            for(u32 g = 0; g < n; g += W) {
                Kernel kernel{pixels, ids + g, lanes_at(g), params};
                kernel.restore(state, move_best);
                kernel.store(out, stride);
            }
        }

        template<class Arch>
        void encode_color_blocks_on(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride) {
            State state;
            for(u32 base = 0; base < count; base += chunk) {
                const u32 n = count - base < chunk ? count - base : chunk;
                encode_chunk<Arch>(pixels + static_cast<std::size_t>(base) * 16, n, params, out + static_cast<std::size_t>(base) * stride, stride, state);
            }
        }
    }
}

#undef SLOP_PROFILE
#undef SLOP_KERNEL_FORCE_INLINE
