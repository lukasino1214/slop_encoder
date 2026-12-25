#pragma once
// The channel kernel's byte judge (PairLanes::error: squared distances on bytes where all are below 128, else the
// 16-bit judge) against the 16-bit judge alone, for one instruction set. Included once per instruction set by
// tests/bc4_judge_<isa>.cpp, each compiled like src/bc4_kernel_<isa>.cpp; the kernel's code is internal to each file.
#if defined(__clang__)
    #pragma clang diagnostic ignored "-Wunused-template"  // the kernel's other code, unused here
#endif
#include "bc4_kernel.hpp"

namespace slop::detail::bc4 {
    namespace {
        // Random palettes, and pixels either anywhere (distances up to 255: the 16-bit judge's case) or near a palette
        // entry (below 128: the byte judge's), one block per lane. Returns the lanes whose errors differ.
        template<class Arch>
        auto judge_mismatches(u32 seed, u32 rounds) -> u32 {
            using L = PairLanes<Arch>;
            using I = typename L::I;
            constexpr u32 W = static_cast<u32>(I::size);
            u32 state = seed;
            const auto next = [&state] {
                state = state * 1664525u + 1013904223u;
                return state >> 8;
            };
            u32 mismatches = 0;
            for(u32 round = 0; round < rounds; ++round) {
                alignas(64) i32 e0[W];
                alignas(64) i32 e1[W];
                alignas(64) i32 x[16][W];
                for(u32 l = 0; l < W; ++l) {
                    e0[l] = static_cast<i32>(next() % 256);
                    e1[l] = static_cast<i32>(next() % 256);
                    // Rounds alternate: pixels anywhere, then pixels within 127 of the endpoints' range.
                    const i32 lo = std::min(e0[l], e1[l]);
                    const i32 hi = std::max(e0[l], e1[l]);
                    for(u32 i = 0; i < 16; ++i) {
                        const i32 near = std::clamp(lo + static_cast<i32>(next() % static_cast<u32>(hi - lo + 1)) + static_cast<i32>(next() % 21) - 10, 0, 255);
                        x[i][l] = round % 2 == 0 ? static_cast<i32>(next() % 256) : near;
                    }
                }
                I p[8];
                L::palette(I::load_aligned(e0), I::load_aligned(e1), 255, p);
                I xp[8];
                for(u32 n = 0; n < 8; ++n) { xp[n] = I::load_aligned(x[n]) | (I::load_aligned(x[n + 8]) << 16); }
                I xq[4];
                L::quads(xp, xq);
                alignas(64) i32 bytes[W];
                alignas(64) i32 wide[W];
                L::error(xp, xq, p).store_aligned(bytes);
                L::error16(xp, p).store_aligned(wide);
                for(u32 l = 0; l < W; ++l) { mismatches += bytes[l] != wide[l] ? 1u : 0u; }
            }
            return mismatches;
        }
    }
}
