#pragma once

// The BC7 format: its 8 modes, the 64 two-subset and 64 three-subset partitions with their anchor pixels, and the
// solid-colour table. The partitions are transcribed from the D3D11 specification as bcdec lists them (bcdec.h,
// bcdec_bc7), which the format tests check block by block against bcdec.

#include "common.hpp"

namespace slop::detail::bc7 {
    enum class PBits : u8 {
        None,    // modes 2, 4, 5
        Shared,  // mode 1: one p-bit per subset, for both its endpoints
        Unique,  // modes 0, 3, 6, 7: one p-bit per endpoint
    };

    struct Mode {
        u8 subsets = 1;
        u8 partition_bits = 0;
        u8 rotation_bits = 0;
        u8 isel_bits = 0;
        u8 color_bits = 0;  // per colour field, without the p-bit
        u8 alpha_bits = 0;  // 0: alpha decodes to 255
        PBits pbits = PBits::None;
        u8 index_bits = 0;   // primary index set
        u8 index2_bits = 0;  // secondary index set (modes 4 and 5)
    };

    inline constexpr u32 mode_count = 8;
    inline constexpr std::array<Mode, mode_count> modes = {{
        {.subsets = 3, .partition_bits = 4, .color_bits = 4, .pbits = PBits::Unique, .index_bits = 3},
        {.subsets = 2, .partition_bits = 6, .color_bits = 6, .pbits = PBits::Shared, .index_bits = 3},
        {.subsets = 3, .partition_bits = 6, .color_bits = 5, .index_bits = 2},
        {.subsets = 2, .partition_bits = 6, .color_bits = 7, .pbits = PBits::Unique, .index_bits = 2},
        {.rotation_bits = 2, .isel_bits = 1, .color_bits = 5, .alpha_bits = 6, .index_bits = 2, .index2_bits = 3},
        {.rotation_bits = 2, .color_bits = 7, .alpha_bits = 8, .index_bits = 2, .index2_bits = 2},
        {.color_bits = 7, .alpha_bits = 7, .pbits = PBits::Unique, .index_bits = 4},
        {.subsets = 2, .partition_bits = 6, .color_bits = 5, .alpha_bits = 5, .pbits = PBits::Unique, .index_bits = 2},
    }};

    // Interpolation weights of 2-bit indices (out of 64); weights3 and weights4 are in common.hpp.
    inline constexpr std::array<i32, 4> weights2 = {0, 21, 43, 64};

    // Two subsets: bit i set when pixel i (row-major) belongs to subset 1. The first 32 are BC6H's shapes.
    inline constexpr std::array<u16, 64> partitions2 = {
        0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80, 0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
        0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE, 0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
        0xAAAA, 0xF0F0, 0x5A5A, 0x33CC, 0x3C3C, 0x55AA, 0x9696, 0xA55A, 0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
        0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C, 0x9336, 0x9CC6, 0x817E, 0xE718, 0xCCF0, 0x0FCC, 0x7744, 0xEE22,
    };
    // The anchor pixel of subset 1 (subset 0's is pixel 0).
    inline constexpr std::array<u8, 64> anchors2 = {
        15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
        15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
    };

    // Three subsets: the pixels of subset 1, then those of subset 2 (the rest are subset 0).
    inline constexpr std::array<std::array<u16, 64>, 2> partitions3 = {{
        {0x08CC, 0x8CC8, 0xCC80, 0xEC00, 0x3300, 0x00CC, 0xFF00, 0xCCCC, 0x0F00, 0x0FF0, 0x00F0, 0x4444, 0x6666, 0x2222, 0x136C, 0x008C,
            0x36C8, 0x08CE, 0x3330, 0xF000, 0x00EE, 0x8888, 0x22C0, 0x4430, 0x0C22, 0x0344, 0x6996, 0x9960, 0x0330, 0x0066, 0xC22C, 0x8C00,
            0x1300, 0xC400, 0x004C, 0x2222, 0x00F0, 0x2492, 0x2942, 0xC30C, 0xC03C, 0x00AA, 0xAA00, 0x3030, 0xC0C0, 0x9090, 0xA00A, 0xAAA0,
            0x0AAA, 0xE0E0, 0x7070, 0x6660, 0x0EE0, 0x0770, 0x0666, 0x6600, 0x0066, 0x0CC0, 0x0330, 0x6000, 0x8080, 0x1010, 0x000A, 0x08CE},
        {0xF600, 0x7300, 0x3310, 0x00CE, 0xCC00, 0xCC00, 0x00CC, 0x3300, 0xF000, 0xF000, 0xFF00, 0x8888, 0x8888, 0xCCCC, 0xEC80, 0x7310,
            0xC800, 0x3100, 0xCCC0, 0x0CCC, 0xEE00, 0x7700, 0xCC00, 0x3300, 0x00CC, 0xFC88, 0x0660, 0x6600, 0xC88C, 0xF900, 0x0CC0, 0x7310,
            0xEC80, 0x08CE, 0xEC80, 0x4444, 0x0F00, 0x4924, 0x4294, 0x0C30, 0x03C0, 0xFF00, 0x5500, 0xCCCC, 0x0C0C, 0x6666, 0x0FF0, 0x5550,
            0xF000, 0x0E0E, 0x8888, 0x9990, 0xE00E, 0x8888, 0xF000, 0x9900, 0xFF00, 0xC00C, 0xCCCC, 0x9000, 0x0808, 0xEEEE, 0xFFF0, 0x7310},
    }};
    // The anchor pixels of subsets 1 and 2.
    inline constexpr std::array<std::array<u8, 64>, 2> anchors3 = {{
        {3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15,
            8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3},
        {15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8,
            15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8},
    }};

    // The subset masks of a partition: subset 1's pixels and subset 2's (0 when the mode has fewer subsets).
    struct Masks {
        u32 one = 0;
        u32 two = 0;
    };
    [[nodiscard]] constexpr auto masks_of(u32 subsets, u32 partition) -> Masks {
        if(subsets == 2) { return {.one = partitions2[partition], .two = 0}; }
        if(subsets == 3) { return {.one = partitions3[0][partition], .two = partitions3[1][partition]}; }
        return {};
    }
    // The anchor pixel of a subset.
    [[nodiscard]] constexpr auto anchor_of(u32 subsets, u32 partition, u32 subset) -> u32 {
        if(subset == 0) { return 0; }
        return subsets == 2 ? anchors2[partition] : anchors3[subset - 1][partition];
    }

    // A field of n bits (the p-bit included) widened to 8 bits as the decoder does: its top bits repeated below it.
    [[nodiscard]] constexpr auto expand(u32 code, u32 n) -> u32 { return n >= 8 ? code : ((code << (8 - n)) | (code >> (2 * n - 8))); }

    // Solid colours: mode 5 with every colour index 1 decodes ((64 - 21) e0 + 21 e1 + 32) >> 6 from its two 7-bit
    // fields, and some pair gives each byte exactly. The pair with the closest fields, the lower first field on ties.
    struct SolidPair {
        u8 q0 = 0;
        u8 q1 = 0;
    };
    inline constexpr std::array<SolidPair, 256> solid5 = [] {
        std::array<SolidPair, 256> t{};
        std::array<i32, 256> gap{};
        for(i32& g : gap) { g = 1000; }
        for(u32 q0 = 0; q0 < 128; ++q0) {
            for(u32 q1 = 0; q1 < 128; ++q1) {
                const u32 v = (((64 - 21) * expand(q0, 7)) + (21 * expand(q1, 7)) + 32) >> 6;
                const i32 g = q0 > q1 ? static_cast<i32>(q0 - q1) : static_cast<i32>(q1 - q0);
                if(g < gap[v]) {
                    gap[v] = g;
                    t[v] = {static_cast<u8>(q0), static_cast<u8>(q1)};
                }
            }
        }
        return t;
    }();

    // One colour in a subset (bc7e's one-colour packing): two fields, with the endpoints' p-bits fixed, whose palette
    // entry at a fixed index decodes nearest a byte value. Per value: the fields (the closest pair among exact ones, the
    // lower first field on ties) and the squared miss (0 for most formats and values).
    struct OnePair {
        u8 q0 = 0;
        u8 q1 = 0;
        u16 miss = 0;
    };
    using OneTable = std::array<OnePair, 256>;

    // bits: the field's bits; pbit: whether a p-bit follows them, p0 and p1 the two endpoints'; weight: the index's
    // interpolation weight; span: the widest gap between the two fields tried (pairs close together hit every value).
    [[nodiscard]] constexpr auto one_color(u32 bits, bool pbit, u32 p0, u32 p1, i32 weight, u32 span) -> OneTable {
        OneTable t{};
        std::array<u32, 256> gap{};
        for(u32& g : gap) { g = 1000; }
        const u32 top = (1u << bits) - 1;
        const u32 n = bits + (pbit ? 1u : 0u);
        for(u32 q0 = 0; q0 <= top; ++q0) {
            const auto a = static_cast<i32>(expand(pbit ? (q0 << 1) | p0 : q0, n));
            const u32 first = q0 > span ? q0 - span : 0;
            const u32 last = q0 + span < top ? q0 + span : top;
            for(u32 q1 = first; q1 <= last; ++q1) {
                const auto b = static_cast<i32>(expand(pbit ? (q1 << 1) | p1 : q1, n));
                const auto v = static_cast<u32>((((64 - weight) * a) + (weight * b) + 32) >> 6);
                const u32 g = q0 > q1 ? q0 - q1 : q1 - q0;
                if(g < gap[v]) {
                    gap[v] = g;
                    t[v] = {.q0 = static_cast<u8>(q0), .q1 = static_cast<u8>(q1), .miss = 0};
                }
            }
        }
        // A value no pair decodes to: the pair of the nearest value one does (the lower on ties).
        for(u32 v = 0; v < 256; ++v) {
            if(gap[v] != 1000) { continue; }
            for(u32 d = 1; d < 256; ++d) {
                if(v >= d && gap[v - d] != 1000) {
                    t[v] = {.q0 = t[v - d].q0, .q1 = t[v - d].q1, .miss = static_cast<u16>(d * d)};
                    break;
                }
                if(v + d < 256 && gap[v + d] != 1000) {
                    t[v] = {.q0 = t[v + d].q0, .q1 = t[v + d].q1, .miss = static_cast<u16>(d * d)};
                    break;
                }
            }
        }
        return t;
    }

    // Per mode with more than one subset, a table per choice of the endpoints' p-bits (p0 | p1 << 1, or the shared p-bit
    // in mode 1). Modes 0 and 1 use index 2 of their 3-bit indices, modes 2, 3 and 7 index 1 of their 2-bit indices.
    // Each table is a constant of its own, so that each stays a short evaluation for the compilers.
    inline constexpr OneTable one0_00 = one_color(4, true, 0, 0, weights3[2], 15);
    inline constexpr OneTable one0_10 = one_color(4, true, 1, 0, weights3[2], 15);
    inline constexpr OneTable one0_01 = one_color(4, true, 0, 1, weights3[2], 15);
    inline constexpr OneTable one0_11 = one_color(4, true, 1, 1, weights3[2], 15);
    inline constexpr OneTable one1_0 = one_color(6, true, 0, 0, weights3[2], 16);
    inline constexpr OneTable one1_1 = one_color(6, true, 1, 1, weights3[2], 16);
    inline constexpr OneTable one2 = one_color(5, false, 0, 0, weights2[1], 31);
    inline constexpr OneTable one3_00 = one_color(7, true, 0, 0, weights2[1], 8);
    inline constexpr OneTable one3_10 = one_color(7, true, 1, 0, weights2[1], 8);
    inline constexpr OneTable one3_01 = one_color(7, true, 0, 1, weights2[1], 8);
    inline constexpr OneTable one3_11 = one_color(7, true, 1, 1, weights2[1], 8);
    inline constexpr OneTable one7_00 = one_color(5, true, 0, 0, weights2[1], 31);
    inline constexpr OneTable one7_10 = one_color(5, true, 1, 0, weights2[1], 31);
    inline constexpr OneTable one7_01 = one_color(5, true, 0, 1, weights2[1], 31);
    inline constexpr OneTable one7_11 = one_color(5, true, 1, 1, weights2[1], 31);
}
