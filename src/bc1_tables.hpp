#pragma once

// BC1 endpoint arithmetic exactly as the reference decoder (bcdec) does it, and tables built from it at compile time.
// The colour encoder judges every candidate with these formulas, so its error is the decoder's error.

#include "common.hpp"

namespace slop::detail::bc1 {
    // The three channels of a 565 endpoint: R and B have 5 bits, G has 6. Channel 1 is G.
    inline constexpr std::array<i32, 3> field_max = {31, 63, 31};

    // A field value expanded to 8 bits: q * 255 / 31 or q * 255 / 63, rounded. For 5 bits this equals bit replication;
    // for 6 bits it can be 1 above it (14 expands to 57, not 56).
    [[nodiscard]] constexpr auto expand(u32 channel, i32 q) -> i32 { return channel == 1 ? (q * 259 + 33) >> 6 : (q * 527 + 23) >> 6; }

    // The 4-colour interpolant 2/3 a + 1/3 b of fields a and b, from s = 2a + b (or a + 2b for the other one).
    [[nodiscard]] constexpr auto third(u32 channel, i32 s) -> i32 { return channel == 1 ? (s * 2763 + 1039) >> 11 : (s * 351 + 61) >> 7; }

    // The 3-colour midpoint of fields a and b, from s = a + b.
    [[nodiscard]] constexpr auto half(u32 channel, i32 s) -> i32 { return channel == 1 ? (s * 4145 + 1019) >> 11 : (s * 1053 + 125) >> 8; }

    struct Pair {
        u8 q0 = 0;
        u8 q1 = 0;
    };

    // Per channel and 8-bit value:
    //   nearest: the field whose expansion is nearest;
    //   third:   endpoints whose 2/3 : 1/3 interpolant (palette entry 2, read from q0's side) is nearest;
    //   half:    endpoints whose 3-colour midpoint is nearest.
    // Ties go to the smaller field or sum.
    struct ChannelTables {
        std::array<u8, 256> nearest{};
        std::array<Pair, 256> third{};
        std::array<Pair, 256> half{};
    };

    namespace tables_detail {
        [[nodiscard]] constexpr auto distance(i32 a, i32 b) -> i32 { return a > b ? a - b : b - a; }

        // The s in [0, limit] whose value(s) is nearest to v. value() is non-decreasing and rises by about
        // 255 / limit per step with at most 1 of rounding, so the answer lies within a few steps of the linear estimate.
        template<typename Value>
        [[nodiscard]] constexpr auto nearest_argument(i32 v, i32 limit, Value value) -> i32 {
            const i32 estimate = (v * limit + 127) / 255;
            i32 best = 0;
            i32 best_distance = 1 << 30;
            for(i32 s = estimate - 3; s <= estimate + 3; ++s) {
                if(s < 0 || s > limit) { continue; }
                const i32 d = distance(value(s), v);
                if(d < best_distance) {
                    best_distance = d;
                    best = s;
                }
            }
            return best;
        }

        [[nodiscard]] constexpr auto make(u32 channel) -> ChannelTables {
            ChannelTables t;
            const i32 max = field_max[channel];
            for(i32 v = 0; v < 256; ++v) {
                const auto i = static_cast<std::size_t>(v);
                t.nearest[i] = static_cast<u8>(nearest_argument(v, max, [channel](i32 q) { return expand(channel, q); }));

                // 2a + b = s with a and b as close as possible: s = 3m + r gives (m, m), (m, m + 1) or (m + 1, m).
                const i32 s3 = nearest_argument(v, 3 * max, [channel](i32 s) { return third(channel, s); });
                const i32 m = s3 / 3;
                const i32 r = s3 % 3;
                t.third[i] = {static_cast<u8>(m + (r == 2 ? 1 : 0)), static_cast<u8>(m + (r == 1 ? 1 : 0))};

                const i32 s2 = nearest_argument(v, 2 * max, [channel](i32 s) { return half(channel, s); });
                t.half[i] = {static_cast<u8>(s2 / 2), static_cast<u8>(s2 - s2 / 2)};
            }
            return t;
        }
    }

    inline constexpr std::array<ChannelTables, 3> tables = {tables_detail::make(0), tables_detail::make(1), tables_detail::make(2)};

    // tables[channel].nearest[v] in closed form, for v in 0..255 (checked for every v below). The SIMD kernels use it
    // instead of a gather.
    [[nodiscard]] constexpr auto nearest_field(u32 channel, i32 v) -> i32 { return channel == 1 ? (v * 253 + 385) >> 10 : (v * 249 + 921) >> 11; }

    namespace tables_detail {
        [[nodiscard]] constexpr auto nearest_field_is_exact() -> bool {
            for(u32 c = 0; c < 3; ++c) {
                for(i32 v = 0; v < 256; ++v) {
                    if(nearest_field(c, v) != tables[c].nearest[static_cast<std::size_t>(v)]) { return false; }
                }
            }
            return true;
        }
    }
    static_assert(tables_detail::nearest_field_is_exact());

    // The same tables as 32-bit integers, one array per channel and field, for vector gathers. Plain arrays: the SIMD
    // kernels read them through pointers and call no function of a shared type (see bc1_kernel.hpp).
    struct WideTables {
        i32 third0[3][256];
        i32 third1[3][256];
        i32 half0[3][256];
        i32 half1[3][256];
    };

    namespace tables_detail {
        [[nodiscard]] constexpr auto make_wide() -> WideTables {
            WideTables t{};
            for(std::size_t c = 0; c < 3; ++c) {
                for(std::size_t v = 0; v < 256; ++v) {
                    t.third0[c][v] = tables[c].third[v].q0;
                    t.third1[c][v] = tables[c].third[v].q1;
                    t.half0[c][v] = tables[c].half[v].q0;
                    t.half1[c][v] = tables[c].half[v].q1;
                }
            }
            return t;
        }
    }

    inline constexpr WideTables wide_tables = tables_detail::make_wide();
}
