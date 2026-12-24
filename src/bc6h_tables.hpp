#pragma once

// The BC6H format: its 14 modes, the bit layout of each mode's header, and the 32 two-region shapes. Transcribed from
// the D3D11 specification in the order bcdec reads the bits (bcdec.h, bcdec_bc6h_half), which the format tests check
// block by block against bcdec.

#include "common.hpp"

namespace slop::detail::bc6h {
    // Endpoint fields: endpoint w, x, y, z (region 0's two, then region 1's) times channel r, g, b, as field
    // endpoint * 3 + channel; then the shape number d.
    inline constexpr u8 field_d = 12;

    // A run of a field's bits as they follow each other in the block: `count` bits starting at bit `lsb` of the field,
    // lowest first, or highest first when reversed (modes 13 and 14 store their top base bits that way).
    struct Run {
        u8 field = 0;
        u8 lsb = 0;
        u8 count = 0;
        bool reversed = false;
    };

    struct Mode {
        u8 code = 0;       // the mode bits, lowest first
        u8 code_bits = 0;  // 2 or 5
        u8 regions = 0;    // 1 or 2
        u8 base_bits = 0;  // precision of the endpoints (of the base endpoint w in transformed modes)
        std::array<u8, 3> delta_bits = {};  // per channel; the other endpoints are signed deltas from w in transformed modes
        bool transformed = false;
        u8 run_count = 0;
        std::array<Run, 24> runs = {};
    };

    // The modes in specification order: index 0 is mode 1, index 13 is mode 14.
    inline constexpr u32 mode_count = 14;
    inline constexpr std::array<Mode, mode_count> modes = {{
        // Mode 1: 10-bit base, 5.5.5 deltas.
        {0x00, 2, 2, 10, {5, 5, 5}, true, 20,
            {{{7, 4, 1}, {8, 4, 1}, {11, 4, 1}, {0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 5}, {10, 4, 1}, {7, 0, 4}, {4, 0, 5}, {11, 0, 1}, {10, 0, 4}, {5, 0, 5},
                {11, 1, 1}, {8, 0, 4}, {6, 0, 5}, {11, 2, 1}, {9, 0, 5}, {11, 3, 1}, {field_d, 0, 5}}}},
        // Mode 2: 7-bit base, 6.6.6 deltas.
        {0x01, 2, 2, 7, {6, 6, 6}, true, 24,
            {{{7, 5, 1}, {10, 4, 1}, {10, 5, 1}, {0, 0, 7}, {11, 0, 1}, {11, 1, 1}, {8, 4, 1}, {1, 0, 7}, {8, 5, 1}, {11, 2, 1}, {7, 4, 1}, {2, 0, 7}, {11, 3, 1},
                {11, 5, 1}, {11, 4, 1}, {3, 0, 6}, {7, 0, 4}, {4, 0, 6}, {10, 0, 4}, {5, 0, 6}, {8, 0, 4}, {6, 0, 6}, {9, 0, 6}, {field_d, 0, 5}}}},
        // Mode 3: 11-bit base, 5.4.4 deltas.
        {0x02, 5, 2, 11, {5, 4, 4}, true, 19,
            {{{0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 5}, {0, 10, 1}, {7, 0, 4}, {4, 0, 4}, {1, 10, 1}, {11, 0, 1}, {10, 0, 4}, {5, 0, 4}, {2, 10, 1}, {11, 1, 1},
                {8, 0, 4}, {6, 0, 5}, {11, 2, 1}, {9, 0, 5}, {11, 3, 1}, {field_d, 0, 5}}}},
        // Mode 4: 11-bit base, 4.5.4 deltas.
        {0x06, 5, 2, 11, {4, 5, 4}, true, 21,
            {{{0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 4}, {0, 10, 1}, {10, 4, 1}, {7, 0, 4}, {4, 0, 5}, {1, 10, 1}, {10, 0, 4}, {5, 0, 4}, {2, 10, 1}, {11, 1, 1},
                {8, 0, 4}, {6, 0, 4}, {11, 0, 1}, {11, 2, 1}, {9, 0, 4}, {7, 4, 1}, {11, 3, 1}, {field_d, 0, 5}}}},
        // Mode 5: 11-bit base, 4.4.5 deltas.
        {0x0A, 5, 2, 11, {4, 4, 5}, true, 21,
            {{{0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 4}, {0, 10, 1}, {8, 4, 1}, {7, 0, 4}, {4, 0, 4}, {1, 10, 1}, {11, 0, 1}, {10, 0, 4}, {5, 0, 5}, {2, 10, 1},
                {8, 0, 4}, {6, 0, 4}, {11, 1, 1}, {11, 2, 1}, {9, 0, 4}, {11, 4, 1}, {11, 3, 1}, {field_d, 0, 5}}}},
        // Mode 6: 9-bit base, 5.5.5 deltas.
        {0x0E, 5, 2, 9, {5, 5, 5}, true, 20,
            {{{0, 0, 9}, {8, 4, 1}, {1, 0, 9}, {7, 4, 1}, {2, 0, 9}, {11, 4, 1}, {3, 0, 5}, {10, 4, 1}, {7, 0, 4}, {4, 0, 5}, {11, 0, 1}, {10, 0, 4}, {5, 0, 5},
                {11, 1, 1}, {8, 0, 4}, {6, 0, 5}, {11, 2, 1}, {9, 0, 5}, {11, 3, 1}, {field_d, 0, 5}}}},
        // Mode 7: 8-bit base, 6.5.5 deltas.
        {0x12, 5, 2, 8, {6, 5, 5}, true, 20,
            {{{0, 0, 8}, {10, 4, 1}, {8, 4, 1}, {1, 0, 8}, {11, 2, 1}, {7, 4, 1}, {2, 0, 8}, {11, 3, 1}, {11, 4, 1}, {3, 0, 6}, {7, 0, 4}, {4, 0, 5}, {11, 0, 1},
                {10, 0, 4}, {5, 0, 5}, {11, 1, 1}, {8, 0, 4}, {6, 0, 6}, {9, 0, 6}, {field_d, 0, 5}}}},
        // Mode 8: 8-bit base, 5.6.5 deltas.
        {0x16, 5, 2, 8, {5, 6, 5}, true, 22,
            {{{0, 0, 8}, {11, 0, 1}, {8, 4, 1}, {1, 0, 8}, {7, 5, 1}, {7, 4, 1}, {2, 0, 8}, {10, 5, 1}, {11, 4, 1}, {3, 0, 5}, {10, 4, 1}, {7, 0, 4}, {4, 0, 6},
                {10, 0, 4}, {5, 0, 5}, {11, 1, 1}, {8, 0, 4}, {6, 0, 5}, {11, 2, 1}, {9, 0, 5}, {11, 3, 1}, {field_d, 0, 5}}}},
        // Mode 9: 8-bit base, 5.5.6 deltas.
        {0x1A, 5, 2, 8, {5, 5, 6}, true, 22,
            {{{0, 0, 8}, {11, 1, 1}, {8, 4, 1}, {1, 0, 8}, {8, 5, 1}, {7, 4, 1}, {2, 0, 8}, {11, 5, 1}, {11, 4, 1}, {3, 0, 5}, {10, 4, 1}, {7, 0, 4}, {4, 0, 5},
                {11, 0, 1}, {10, 0, 4}, {5, 0, 6}, {8, 0, 4}, {6, 0, 5}, {11, 2, 1}, {9, 0, 5}, {11, 3, 1}, {field_d, 0, 5}}}},
        // Mode 10: four 6-bit endpoints, no transform.
        {0x1E, 5, 2, 6, {6, 6, 6}, false, 24,
            {{{0, 0, 6}, {10, 4, 1}, {11, 0, 1}, {11, 1, 1}, {8, 4, 1}, {1, 0, 6}, {7, 5, 1}, {8, 5, 1}, {11, 2, 1}, {7, 4, 1}, {2, 0, 6}, {10, 5, 1}, {11, 3, 1},
                {11, 5, 1}, {11, 4, 1}, {3, 0, 6}, {7, 0, 4}, {4, 0, 6}, {10, 0, 4}, {5, 0, 6}, {8, 0, 4}, {6, 0, 6}, {9, 0, 6}, {field_d, 0, 5}}}},
        // Mode 11: two 10-bit endpoints, no transform.
        {0x03, 5, 1, 10, {10, 10, 10}, false, 6, {{{0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 10}, {4, 0, 10}, {5, 0, 10}}}},
        // Mode 12: 11-bit base, 9-bit deltas.
        {0x07, 5, 1, 11, {9, 9, 9}, true, 9, {{{0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 9}, {0, 10, 1}, {4, 0, 9}, {1, 10, 1}, {5, 0, 9}, {2, 10, 1}}}},
        // Mode 13: 12-bit base, 8-bit deltas; base bits 11 and 10 follow each delta, highest first.
        {0x0B, 5, 1, 12, {8, 8, 8}, true, 9,
            {{{0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 8}, {0, 10, 2, true}, {4, 0, 8}, {1, 10, 2, true}, {5, 0, 8}, {2, 10, 2, true}}}},
        // Mode 14: 16-bit base, 4-bit deltas; base bits 15 .. 10 follow each delta, highest first.
        {0x0F, 5, 1, 16, {4, 4, 4}, true, 9,
            {{{0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 4}, {0, 10, 6, true}, {4, 0, 4}, {1, 10, 6, true}, {5, 0, 4}, {2, 10, 6, true}}}},
    }};

    // The two-region shapes: bit i set when pixel i (row-major) belongs to region 1. Region 0's anchor is pixel 0,
    // region 1's is anchor2[shape]; an anchor's index is stored with one bit less (its top bit is 0).
    inline constexpr u32 shape_count = 32;
    inline constexpr std::array<u16, shape_count> shapes = {
        0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80, 0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
        0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE, 0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
    };
    inline constexpr std::array<u8, shape_count> anchor2 = {
        15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
    };
}
