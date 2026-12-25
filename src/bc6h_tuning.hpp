#pragma once

// The BC6H encoder's tuning, shared by the scalar encoder (src/bc6h.cpp) and the SIMD kernels (src/bc6h_kernel.hpp),
// which give the same bytes.

#include "common.hpp"

// SLOP_BC6H_TUNABLE lets a tuning harness turn these into variables (define it as `inline`: one variable for the whole
// program, which the scalar encoder and every kernel read).
#ifndef SLOP_BC6H_TUNABLE
    #define SLOP_BC6H_TUNABLE inline constexpr
    #define SLOP_BC6H_TUNING_IS_CONSTANT 1
#endif

namespace slop::detail::bc6h::tuning {
    // Two-region modes run only when the best one-region error is above the gate, per value (48 per block), in squared
    // half-float steps: below it the coarser two-region endpoints and 3-bit indices cannot win.
    SLOP_BC6H_TUNABLE f32 fast_gate = 4.0f;
    SLOP_BC6H_TUNABLE f32 balanced_gate = 1.0f;
    // Fast: the best ranked shapes tried, each in the most precise mode that reaches its ends; least-squares passes on
    // the best shape.
    SLOP_BC6H_TUNABLE u32 fast_shapes = 1;
    SLOP_BC6H_TUNABLE u32 fast_passes = 1;
    // Balanced: likewise; the tweaks (bit t: tweak t, see widened()) of one region, and of the best shapes by error;
    // least squares on the best shapes.
    SLOP_BC6H_TUNABLE u32 balanced_shapes = 4;
    SLOP_BC6H_TUNABLE u32 balanced_tweaks1 = 4;
    SLOP_BC6H_TUNABLE u32 balanced_tweaks = 14;
    SLOP_BC6H_TUNABLE u32 balanced_tweak_shapes = 1;
    SLOP_BC6H_TUNABLE u32 balanced_refine = 1;
    SLOP_BC6H_TUNABLE u32 balanced_passes = 2;
    // High: least squares on the best shapes, then the hill climb on the best one-region candidate and the best shapes.
    SLOP_BC6H_TUNABLE u32 high_refine = 1;
    SLOP_BC6H_TUNABLE u32 high_passes = 2;
    SLOP_BC6H_TUNABLE u32 high_climbs = 2;
    SLOP_BC6H_TUNABLE u32 high_pairs = 1;
    // Production: the best ranked shapes tried (the first ones in every mode, the others in the modes their ends allow),
    // the tweaks of one region and of the best shapes, least squares, then the hill climb with paired moves.
    SLOP_BC6H_TUNABLE u32 production_shapes = 12;
    SLOP_BC6H_TUNABLE u32 production_full_shapes = 6;
    SLOP_BC6H_TUNABLE u32 production_tweaks = 238;
    SLOP_BC6H_TUNABLE u32 production_tweak_shapes = 3;
    SLOP_BC6H_TUNABLE u32 production_refine = 4;
    SLOP_BC6H_TUNABLE u32 production_passes = 2;
    SLOP_BC6H_TUNABLE u32 production_climbs = 2;
    // Least-squares passes on the best candidate of each tweak; the most sweeps of a hill climb.
    SLOP_BC6H_TUNABLE u32 tweak_refine = 1;
    SLOP_BC6H_TUNABLE u32 hill_climb_sweeps = 16;
}
