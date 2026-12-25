#pragma once

// The tuning and the constants of the BC4/BC5 channel encoder (the tiers are in bc4.hpp), shared by the SIMD kernels
// (src/bc4_kernel.hpp) and the CUDA encoder (src/cuda/bc4_cuda.cu), which give the same bytes. Constants only: the kernels
// may not share functions (src/kernel_prelude.hpp).

#include "common.hpp"

namespace slop::detail::bc4 {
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
    inline constexpr i32 any = 1000;

    // The regions of Balanced, High and Production (stages 0, 1, 2), each per mode: the 8-value mode, then the
    // 6-value mode for blocks with a 0 or max value, then for the other blocks (where it seldom wins, so Balanced
    // tries only their range). Tuned on the real masks and normal maps against the exhaustive optimum: the
    // image-mean PSNR gaps are about 0.026 / 0.017 dB (masks / normals) at Balanced, 0.009 / 0.007 at High and
    // 0.0017 / 0.0011 at Production.
    inline constexpr Region regions[3][3] = {
        {{.inset = 4, .outset = any, .extend = 5, .margin = 1}, {.inset = 6, .outset = any, .extend = 8, .margin = 1, .trim = 1}, {}},
        {{.inset = 4, .outset = any, .extend = 12, .margin = 2}, {.inset = 6, .outset = any, .extend = 12, .margin = 2, .trim = 2},
            {.inset = 2, .outset = 2, .extend = 4, .margin = 1, .trim = 1}},
        {{.inset = 6, .outset = 6, .extend = 24, .margin = 3}, {.inset = 6, .outset = 6, .extend = 24, .margin = 3, .trim = 2},
            {.inset = 6, .outset = any, .extend = 12, .margin = 3, .trim = 2}},
    };

    // Balanced and up: least-squares passes per mode in each stage, and the most steps of a stage's hill climb.
    inline constexpr u32 refine_passes = 2;
    inline constexpr u32 hill_climb_steps = 64;
    // The hill climb's moves of e0 and e1, in the order they are judged.
    inline constexpr i32 hill_climb_moves[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {1, 1}, {-1, 1}, {1, -1}};

    // D3D interpolation weights (out of 65536) of the 8-value and 6-value modes, as bcdec's precise path uses.
    inline constexpr u32 w6[6] = {9363, 18724, 28086, 37450, 46812, 56173};
    inline constexpr u32 w4[4] = {13107, 26215, 39321, 52429};

    // Realtime's inset, (s + 12) / 24 for a span s in 0..255, as a multiply and a shift.
    inline constexpr i32 inset_multiplier = 2731;
    static_assert([] {
        for(i32 n = 0; n <= 267; ++n) {
            if(((n * inset_multiplier) >> 16) != n / 24) { return false; }
        }
        return true;
    }());
}
