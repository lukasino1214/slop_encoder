#pragma once

// The BC7 encoder's tuning, shared by the scalar encoder (src/bc7.cpp) and the SIMD kernels (src/bc7_kernel.hpp),
// which give the same bytes.

#include "common.hpp"

// SLOP_BC7_TUNABLE lets a tuning harness turn these into variables (define it as `inline`: one variable for the whole
// program, which the scalar encoder and every kernel read).
#ifndef SLOP_BC7_TUNABLE
    #define SLOP_BC7_TUNABLE inline constexpr
    #define SLOP_BC7_TUNING_IS_CONSTANT 1
#endif

namespace slop::detail::bc7::tuning {
    // The error thresholds below are per pixel (the block's error over 16). Partitions are ranked by their
    // estimates (estimate_partitions), each mode by its own index count.
    //
    // Realtime: mode 6; on opaque blocks modes 4 and 5 (try_rotations' set) and mode 1 on its best partition among
    // the first realtime_rank, each when the error so far is above its gate; on blocks with alpha mode 5 and mode
    // 7; least squares on the best.
    SLOP_BC7_TUNABLE u32 realtime_passes = 1;        // least-squares passes on the best (opaque blocks)
    SLOP_BC7_TUNABLE u32 realtime_alpha_passes = 1;  // so for blocks with alpha
    SLOP_BC7_TUNABLE u32 realtime_rank = 16;         // partitions ranked for mode 1 (and mode 7)
    SLOP_BC7_TUNABLE f32 realtime_gate1 = 6.0f;      // mode 1 only when the error so far is above this
    SLOP_BC7_TUNABLE u32 realtime_45 = 6;            // try_rotations' set on opaque blocks
    SLOP_BC7_TUNABLE f32 realtime_gate45 = 4.0f;     // only when the error so far is above this
    SLOP_BC7_TUNABLE u32 realtime_order = 1;         // 1: modes 4 and 5 before mode 1
    SLOP_BC7_TUNABLE u32 realtime_alpha7 = 1;        // mode 7 on blocks with alpha
    SLOP_BC7_TUNABLE f32 realtime_gate7 = 16.0f;     // only when the error so far is above this
    // Fast: skipped when the error so far is at most fast_gate. Opaque blocks: modes 1 and 3 on their best
    // partitions among the first fast_rank2_parts, mode 0 on its best when the error is above fast_gate0, modes 4
    // and 5; blocks with alpha: modes 6, 7 and 4. Least squares (with p-bit search) on the best modes at the end.
    SLOP_BC7_TUNABLE f32 fast_gate = 1.0f;
    SLOP_BC7_TUNABLE u32 fast_parts2 = 1;           // partitions fitted per two-subset mode
    SLOP_BC7_TUNABLE u32 fast_parts3 = 1;           // so for mode 0
    SLOP_BC7_TUNABLE u32 fast_passes = 1;           // least-squares passes
    SLOP_BC7_TUNABLE u32 fast_search = 0;           // p-bit search in every fit
    SLOP_BC7_TUNABLE u32 fast_rank2_parts = 32;     // partitions ranked for the two-subset modes
    SLOP_BC7_TUNABLE f32 fast_gate0 = 24.0f;        // mode 0 only when the error so far is above this
    SLOP_BC7_TUNABLE u32 fast_refine = 1;           // 0: least squares on every fit; n: on the n best modes at the end
    SLOP_BC7_TUNABLE u32 fast_modes = 0x4B;         // bit m: mode m tried on opaque blocks (modes 0, 1, 3 and 6)
    SLOP_BC7_TUNABLE u32 fast_45 = 1;               // try_rotations' set on opaque blocks
    SLOP_BC7_TUNABLE u32 fast_refine_search = 1;    // p-bit search in those last least-squares passes
    // Balanced: skipped when the error so far is at most balanced_gate. More partitions of modes 1 and 3 (mode 7
    // and every rotation for blocks with alpha), mode 6 with p-bit search, least squares with p-bit search on the
    // best `refine` modes, then the hill climb on the best `climbs`.
    SLOP_BC7_TUNABLE f32 balanced_gate = 0.0f;
    SLOP_BC7_TUNABLE u32 balanced_parts2 = 2;       // partitions fitted per two-subset mode
    SLOP_BC7_TUNABLE u32 balanced_parts0 = 0;       // so for mode 0
    SLOP_BC7_TUNABLE u32 balanced_parts_m2 = 0;     // so for mode 2
    SLOP_BC7_TUNABLE u32 balanced_search = 0;       // p-bit search in every fit
    SLOP_BC7_TUNABLE u32 balanced_refine = 2;       // 0: least squares on every fit; n: on the n best modes
    SLOP_BC7_TUNABLE u32 balanced_passes = 2;
    SLOP_BC7_TUNABLE u32 balanced_45 = 1;           // try_rotations' set on opaque blocks
    SLOP_BC7_TUNABLE u32 balanced_climbs = 1;
    SLOP_BC7_TUNABLE u32 balanced_pairs = 0;        // the climb's paired moves
    SLOP_BC7_TUNABLE u32 balanced_rank_parts = 32;  // partitions ranked for the two-subset modes
    SLOP_BC7_TUNABLE u32 balanced_search6 = 1;      // mode 6 refitted with p-bit search
    SLOP_BC7_TUNABLE u32 balanced_refine_search = 1;
    // High: more partitions of every partitioned mode, every rotation and index selection of modes 4 and 5, least
    // squares with p-bit search on the best modes, then the hill climb on the best of different modes.
    SLOP_BC7_TUNABLE u32 high_parts2 = 4;
    SLOP_BC7_TUNABLE u32 high_parts0 = 1;
    SLOP_BC7_TUNABLE u32 high_parts_m2 = 1;
    SLOP_BC7_TUNABLE u32 high_search = 0;
    SLOP_BC7_TUNABLE u32 high_refine = 2;
    SLOP_BC7_TUNABLE u32 high_passes = 2;
    SLOP_BC7_TUNABLE u32 high_climbs = 3;
    // Production: still more partitions, with p-bit search; least squares on the best modes; the hill climb with
    // paired moves.
    SLOP_BC7_TUNABLE u32 production_parts2 = 8;
    SLOP_BC7_TUNABLE u32 production_parts0 = 4;
    SLOP_BC7_TUNABLE u32 production_parts_m2 = 4;
    SLOP_BC7_TUNABLE u32 production_passes = 2;
    SLOP_BC7_TUNABLE u32 production_search = 1;
    SLOP_BC7_TUNABLE u32 production_refine = 4;
    SLOP_BC7_TUNABLE u32 production_climbs = 4;
    SLOP_BC7_TUNABLE u32 production_pairs = 1;
    // The most sweeps of a hill climb.
    SLOP_BC7_TUNABLE u32 hill_climb_sweeps = 16;
    // Per stage: a partition is not fitted when its estimate is over this many times the best error so far (0:
    // always fitted). The estimate leaves out the endpoints' precision, so it seldom exceeds the fit's error.
    SLOP_BC7_TUNABLE f32 fast_skip = 1.0f;  // Realtime and Fast
    SLOP_BC7_TUNABLE f32 balanced_skip = 1.5f;
    SLOP_BC7_TUNABLE f32 high_skip = 1.5f;
    SLOP_BC7_TUNABLE f32 production_skip = 1.5f;
}
