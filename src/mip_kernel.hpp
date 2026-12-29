#pragma once

// downsample()'s two filter passes on SIMD vectors (the scalar functions and the layout are in src/mip.hpp).
//
// This header is compiled once per instruction set (src/mip_kernel_<isa>.cpp, each with its own compiler flags);
// src/kernel_prelude.hpp has the rules that make that safe. Each lane holds one value and does exactly the scalar
// function's operations on it, in the same order: 0, then + weight * value for each tap. Four vectors run side by side,
// so that the chains of additions overlap; that changes no value's order.

#include "kernel_prelude.hpp"

#include "mip.hpp"

namespace slop::detail::mip {
    namespace {
        template<class Arch>
        SLOP_KERNEL_FORCE_INLINE void vertical_on(const f32* const* rows, const f32* weights, u32 count, f32* out, u32 stride, u32 n_even, u32 n_odd) {
            using F = xsimd::batch<f32, Arch>;
            constexpr u32 W = static_cast<u32>(F::size);
            for(u32 p = 0; p < planes; ++p) {
                const u32 n = (p & 1u) != 0 ? n_odd : n_even;
                const u32 offset = p * stride;
                f32* dst = out + offset;
                u32 i = 0;
                for(; i + (4 * W) <= n; i += 4 * W) {
                    F a0(0.0f);
                    F a1(0.0f);
                    F a2(0.0f);
                    F a3(0.0f);
                    for(u32 k = 0; k < count; ++k) {
                        const F w(weights[k]);
                        const f32* src = rows[k] + offset + i;
                        a0 = a0 + (w * F::load_unaligned(src));
                        a1 = a1 + (w * F::load_unaligned(src + W));
                        a2 = a2 + (w * F::load_unaligned(src + (2 * W)));
                        a3 = a3 + (w * F::load_unaligned(src + (3 * W)));
                    }
                    a0.store_unaligned(dst + i);
                    a1.store_unaligned(dst + i + W);
                    a2.store_unaligned(dst + i + (2 * W));
                    a3.store_unaligned(dst + i + (3 * W));
                }
                for(; i + W <= n; i += W) {
                    F a(0.0f);
                    for(u32 k = 0; k < count; ++k) { a = a + (F(weights[k]) * F::load_unaligned(rows[k] + offset + i)); }
                    a.store_unaligned(dst + i);
                }
                for(; i < n; ++i) {
                    f32 a = 0.0f;
                    for(u32 k = 0; k < count; ++k) { a = a + (weights[k] * rows[k][offset + i]); }
                    dst[i] = a;
                }
            }
        }

        template<class Arch>
        SLOP_KERNEL_FORCE_INLINE void horizontal2_on(const f32* in, u32 stride, const f32* weights, u32 count, f32* out, u32 out_stride, u32 width) {
            using F = xsimd::batch<f32, Arch>;
            constexpr u32 W = static_cast<u32>(F::size);
            for(u32 c = 0; c < 4; ++c) {
                const f32* even = in + (2 * c * stride);
                const f32* odd = even + stride;
                f32* dst = out + (c * out_stride);
                u32 t = 0;
                for(; t + (4 * W) <= width; t += 4 * W) {
                    F a0(0.0f);
                    F a1(0.0f);
                    F a2(0.0f);
                    F a3(0.0f);
                    for(u32 k = 0; k < count; ++k) {
                        const F w(weights[k]);
                        const f32* src = ((k & 1u) != 0 ? odd : even) + (k >> 1) + t;
                        a0 = a0 + (w * F::load_unaligned(src));
                        a1 = a1 + (w * F::load_unaligned(src + W));
                        a2 = a2 + (w * F::load_unaligned(src + (2 * W)));
                        a3 = a3 + (w * F::load_unaligned(src + (3 * W)));
                    }
                    a0.store_unaligned(dst + t);
                    a1.store_unaligned(dst + t + W);
                    a2.store_unaligned(dst + t + (2 * W));
                    a3.store_unaligned(dst + t + (3 * W));
                }
                for(; t + W <= width; t += W) {
                    F a(0.0f);
                    for(u32 k = 0; k < count; ++k) { a = a + (F(weights[k]) * F::load_unaligned(((k & 1u) != 0 ? odd : even) + (k >> 1) + t)); }
                    a.store_unaligned(dst + t);
                }
                for(; t < width; ++t) {
                    f32 a = 0.0f;
                    for(u32 k = 0; k < count; ++k) { a = a + (weights[k] * ((k & 1u) != 0 ? odd : even)[(k >> 1) + t]); }
                    dst[t] = a;
                }
            }
        }
    }
}

// The entry points of one instruction set's file: SLOP_MIP_KERNEL_ENTRIES(avx2, xsimd::avx2).
#define SLOP_MIP_KERNEL_ENTRIES(isa, arch)                                                                                                             \
    namespace slop::detail::mip {                                                                                                                       \
        void mip_vertical_##isa(const f32* const* rows, const f32* weights, u32 count, f32* out, u32 stride, u32 n_even, u32 n_odd) {        \
            vertical_on<arch>(rows, weights, count, out, stride, n_even, n_odd);                                                                        \
        }                                                                                                                                               \
        void mip_horizontal2_##isa(const f32* in, u32 stride, const f32* weights, u32 count, f32* out, u32 out_stride, u32 width) {          \
            horizontal2_on<arch>(in, stride, weights, count, out, out_stride, width);                                                                   \
        }                                                                                                                                               \
    }
