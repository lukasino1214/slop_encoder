#pragma once

// Test data shared by the tests of the BC6H encoder (bc6h_tests.cpp) and of the one on CUDA (cuda_bc6h_tests.cpp): blocks of
// many kinds, the option sets, and the golden hashes both must reproduce.

#include "bc6h.hpp"
#include "bc6h_tables.hpp"
#include "color_blocks.hpp"

#include <algorithm>

namespace slop_test::hdr {
    using Halves = std::array<u16, 48>;

    // A representable half from the encoder's integer domain (what sanitize_half gives).
    inline auto half_of(int v, bool is_signed) -> u16 {
        v = std::clamp(v, is_signed ? -0x7BFF : 0, 0x7BFF);
        if(v < 0) { return static_cast<u16>(0x8000 | -v); }
        return static_cast<u16>(v);
    }

    // Blocks of many kinds: noise over all values or a narrow range, gradients, two colours split by a BC6H shape, a sun
    // pixel on a sky, a flat block, near-flat blocks (mode 14's reach), and for SF16 values about zero.
    inline auto make_blocks(u32 count, u32 seed, bool is_signed) -> std::vector<Halves> {
        std::vector<Halves> blocks;
        Lcg rng{seed};
        const int lo = is_signed ? -0x7BFF : 0;
        for(u32 n = 0; n < count; ++n) {
            Halves h{};
            const u32 kind = rng.next() % 9;
            const std::array<int, 3> base = {rng.range(lo, 0x7BFF), rng.range(lo, 0x7BFF), rng.range(lo, 0x7BFF)};
            const int spread = 1 << rng.range(0, 12);
            const u32 shape = rng.next() % 32;
            for(u32 i = 0; i < 16; ++i) {
                const int x = static_cast<int>(i % 4);
                const int y = static_cast<int>(i / 4);
                for(u32 c = 0; c < 3; ++c) {
                    int v = 0;
                    switch(kind) {
                        case 0: v = rng.range(lo, 0x7BFF); break;
                        case 1: v = base[c] + rng.range(-spread, spread); break;
                        case 2: v = base[c] + ((x + y) * spread / 6) + rng.range(-spread / 16, spread / 16); break;
                        case 3: v = ((bc6h::shapes[shape] >> i) & 1u) != 0 ? base[c] : base[(c + 1) % 3] + rng.range(-spread / 32, spread / 32); break;
                        case 4: v = i == 5 ? 0x7A00 + static_cast<int>(c) * 0x40 : 0x3800 + (x * 24) + static_cast<int>(c) * 64 + rng.range(-4, 4); break;
                        case 5: v = base[c]; break;
                        case 6: v = base[c] + rng.range(-2, 2); break;
                        case 7: v = is_signed ? rng.range(-spread, spread) : rng.range(0, spread); break;
                        default: v = base[c] + (x * spread / 3) - (y * spread / 5); break;
                    }
                    h[(i * 3) + c] = half_of(v, is_signed);
                }
            }
            blocks.push_back(h);
        }
        return blocks;
    }

    inline auto flatten(const std::vector<Halves>& blocks) -> std::vector<u16> {
        std::vector<u16> halves;
        for(const Halves& h : blocks) { halves.insert(halves.end(), h.begin(), h.end()); }
        return halves;
    }

    // From an HDR photo: the one-region candidates of Realtime each had to swap their endpoints for the anchor, which put a
    // delta out of reach; mode 11 (no deltas) is the fallback.
    inline constexpr Halves swap_block = {0x2D2C, 0x2E7C, 0x2690, 0x2DAC, 0x2ED4, 0x2650, 0x2BF8, 0x2CB4, 0x24B0, 0x2D04, 0x2DE4, 0x2730, 0x2E3C, 0x2F3C, 0x25F0, 0x2DB4,
        0x2E4C, 0x2630, 0x2CA4, 0x2D44, 0x2630, 0x2D14, 0x2DDC, 0x2730, 0x2EC4, 0x2F1C, 0x2750, 0x2E24, 0x2E94, 0x2868, 0x2D54, 0x2E1C, 0x2848, 0x2CC4,
        0x2D6C, 0x26D0, 0x2EB4, 0x2EF4, 0x2818, 0x2E8C, 0x2FCC, 0x28A8, 0x2D9C, 0x2E64, 0x28C8, 0x2C4C, 0x2CCC, 0x2610};

    // The error weights of the golden configurations: uniform, perceptual (as src/api.cpp makes them) and integer.
    struct Weighting {
        const char* name;
        std::array<f32, 3> w;
    };
    inline constexpr std::array<Weighting, 3> golden_weightings = {{
        {"uniform", {1.0f, 1.0f, 1.0f}},
        {"perceptual", {0.2126f * 3.0f, 0.7152f * 3.0f, 0.0722f * 3.0f}},
        {"w121", {1.0f, 2.0f, 1.0f}},
    }};

    struct GoldenConfig {
        bool is_signed;
        Quality tier;
        const Weighting* weighting;
        [[nodiscard]] auto name() const -> std::string { return std::string{is_signed ? "SF16 " : "UF16 "} + slop::to_string(tier) + " " + weighting->name; }
        [[nodiscard]] auto params() const -> Bc6hParams { return {.is_signed = is_signed, .tier = tier, .weights = weighting->w}; }
    };

    inline auto golden_configs() -> std::vector<GoldenConfig> {
        std::vector<GoldenConfig> configs;
        for(const bool is_signed : {false, true}) {
            for(const Quality tier : all_qualities) {
                for(const Weighting& w : golden_weightings) { configs.push_back({is_signed, tier, &w}); }
            }
        }
        return configs;
    }

    // The blocks of the golden hashes: 700 per signedness (two full chunks of the kernels and a partial one).
    inline auto golden_halves(bool is_signed) -> std::vector<u16> {
        const std::vector<Halves> blocks = make_blocks(700, is_signed ? 71u : 70u, is_signed);
        std::vector<u16> halves;
        for(const Halves& h : blocks) { halves.insert(halves.end(), h.begin(), h.end()); }
        return halves;
    }

    // The output of version 0.5.0 (the scalar encoder, before the SIMD kernels) on golden_halves, per configuration.
    // Every change to the BC6H encoder must keep these.
    struct Golden {
        const char* config;
        u64 hash;
    };
    inline constexpr Golden golden[] = {
        {"UF16 realtime uniform", 0x04a178669ad57150ull},
        {"UF16 realtime perceptual", 0x3f736249846e463dull},
        {"UF16 realtime w121", 0x30863283c504aedfull},
        {"UF16 fast uniform", 0xa377335e338d4699ull},
        {"UF16 fast perceptual", 0xc77ebd78f1daf0a4ull},
        {"UF16 fast w121", 0xc9d4b12cf5ff5f66ull},
        {"UF16 balanced uniform", 0x1988204fbba170c5ull},
        {"UF16 balanced perceptual", 0xc301f3f6f51d93c4ull},
        {"UF16 balanced w121", 0x3d40d43bf3d09f95ull},
        {"UF16 high uniform", 0x029c815cc72bb5faull},
        {"UF16 high perceptual", 0x3cd72c5fc3ac3e7full},
        {"UF16 high w121", 0x892717402d0069acull},
        {"UF16 production uniform", 0x3d638954af1a2648ull},
        {"UF16 production perceptual", 0xd27286c43810c937ull},
        {"UF16 production w121", 0x1cd1aa5a59eda6faull},
        {"SF16 realtime uniform", 0xab9679677c242985ull},
        {"SF16 realtime perceptual", 0x09fc52db7ae05b4dull},
        {"SF16 realtime w121", 0xdd6940aea8507893ull},
        {"SF16 fast uniform", 0x08be2e2180a039a5ull},
        {"SF16 fast perceptual", 0x5bd3914a91ae559full},
        {"SF16 fast w121", 0x1d6d07e94b031701ull},
        {"SF16 balanced uniform", 0xcbd8db2ba42c4819ull},
        {"SF16 balanced perceptual", 0x0fe4cc2b6dd5fb10ull},
        {"SF16 balanced w121", 0x6591be2551dc27a5ull},
        {"SF16 high uniform", 0xa6f3c33266f7bc0full},
        {"SF16 high perceptual", 0xda12737883b52343ull},
        {"SF16 high w121", 0x119cb99819c3445aull},
        {"SF16 production uniform", 0xc822f1c85018e6e7ull},
        {"SF16 production perceptual", 0x9ad31496b219373aull},
        {"SF16 production w121", 0x63929c1208fbe5a6ull},
    };

    inline auto golden_hash(const std::string& name) -> const Golden* {
        for(const Golden& g : golden) {
            if(name == g.config) { return &g; }
        }
        return nullptr;
    }
}
