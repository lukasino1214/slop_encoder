#pragma once

// The vector parts of downsample() (src/mip.cpp): the two filter passes, as kernels per instruction set
// (src/mip_kernel.hpp, compiled once per instruction set in src/mip_kernel_<isa>.cpp).
//
// The filtered values sit in planes: for each channel (RGBA), one half-plane of the even input columns and one of the
// odd ones, at stride floats from each other (plane 2 c + parity). Every kernel does each value's float operations in
// the order of the scalar functions here: 0, then + weight * value for each tap in order, no fused multiply-add. So
// every instruction set gives the scalar bytes.

#include "common.hpp"
#include "kernel_isa.hpp"

namespace slop::detail::mip {
    inline constexpr u32 planes = 8;  // 4 channels x even / odd columns

    // The vertical pass: out[p * stride + i] = sum over k of weights[k] * rows[k][p * stride + i], for the 8 planes p,
    // i < n_even in the even planes and i < n_odd in the odd ones.
    void vertical_scalar(const f32* const* rows, const f32* weights, u32 count, f32* out, u32 stride, u32 n_even, u32 n_odd);

    // The horizontal pass when the input is exactly twice the output wide, so that every output pixel has the same
    // weights: output t of channel c reads columns 2 t + k, i.e. half-plane k & 1 at t + k / 2. Writes
    // out[c * out_stride + t] for t < width.
    void horizontal2_scalar(const f32* in, u32 stride, const f32* weights, u32 count, f32* out, u32 out_stride, u32 width);

    // The kernel of an instruction set (AvxVnni runs AVX2's and Avx512Vnni AVX-512's); isa must be available.
    void vertical_with(Isa isa, const f32* const* rows, const f32* weights, u32 count, f32* out, u32 stride, u32 n_even, u32 n_odd);
    void horizontal2_with(Isa isa, const f32* in, u32 stride, const f32* weights, u32 count, f32* out, u32 out_stride, u32 width);

    // The kernels (src/mip_kernel_<isa>.cpp), each compiled for its instruction set.
#define SLOP_MIP_KERNEL(isa)                                                                                                                     \
    void mip_vertical_##isa(const f32* const* rows, const f32* weights, u32 count, f32* out, u32 stride, u32 n_even, u32 n_odd); \
    void mip_horizontal2_##isa(const f32* in, u32 stride, const f32* weights, u32 count, f32* out, u32 out_stride, u32 width);
    SLOP_MIP_KERNEL(sse42)
    SLOP_MIP_KERNEL(avx2)
    SLOP_MIP_KERNEL(avx512)
    SLOP_MIP_KERNEL(default)
#undef SLOP_MIP_KERNEL
}
