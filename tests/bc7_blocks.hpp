#pragma once

// Test data shared by the tests of the BC7 encoder (bc7_tests.cpp) and of the one on CUDA (cuda_bc7_tests.cpp): blocks of many
// kinds, the configurations, and the golden hashes both must reproduce.

#include "bc7.hpp"
#include "bc7_tables.hpp"
#include "color_blocks.hpp"

#include <algorithm>
#include <cstdio>

namespace slop_test::rgba_blocks {
    using slop_test::all_qualities;
    using slop_test::hash_of;
    using slop_test::Lcg;
    using slop_test::rgba;
    namespace bc7 = slop::detail::bc7;

    using Pixels = std::array<u32, 16>;

    // Blocks of many kinds: noise, gradients, two and three flat or noisy regions, alpha ramps and cut-outs, near-solid
    // and solid blocks, opaque and transparent.
    inline auto make_blocks(u32 seed, u32 count) -> std::vector<Pixels> {
        Lcg rng{seed};
        std::vector<Pixels> blocks;
        for(u32 n = 0; n < count; ++n) {
            Pixels px{};
            const u32 kind = n % 9;
            std::array<std::array<int, 4>, 3> base{};
            for(auto& c : base) {
                for(int& v : c) { v = rng.range(0, 255); }
            }
            const bool opaque = rng.range(0, 2) != 0;
            for(u32 i = 0; i < 16; ++i) {
                const int x = static_cast<int>(i & 3u);
                const int y = static_cast<int>(i >> 2);
                std::array<int, 4> v{};
                switch(kind) {
                case 0:  // noise
                    v = {rng.range(0, 255), rng.range(0, 255), rng.range(0, 255), rng.range(0, 255)};
                    break;
                case 1:  // gradient
                    for(u32 c = 0; c < 4; ++c) { v[c] = base[0][c] + ((base[1][c] - base[0][c]) * (x + y)) / 6; }
                    break;
                case 2: {  // two regions with a little noise
                    const auto& b = x + y < 3 ? base[0] : base[1];
                    for(u32 c = 0; c < 4; ++c) { v[c] = b[c] + rng.range(-6, 6); }
                    break;
                }
                case 3: {  // three regions
                    const auto& b = x < 1 ? base[0] : (y < 2 ? base[1] : base[2]);
                    for(u32 c = 0; c < 4; ++c) { v[c] = b[c] + rng.range(-3, 3); }
                    break;
                }
                case 4:  // alpha ramp over a colour gradient
                    for(u32 c = 0; c < 3; ++c) { v[c] = base[0][c] + ((base[1][c] - base[0][c]) * x) / 3; }
                    v[3] = (255 * y) / 3;
                    break;
                case 5:  // cut-out
                    for(u32 c = 0; c < 3; ++c) { v[c] = base[0][c] + rng.range(-20, 20); }
                    v[3] = rng.range(0, 1) != 0 ? 255 : 0;
                    break;
                case 6:  // near-solid
                    for(u32 c = 0; c < 4; ++c) { v[c] = base[0][c] + rng.range(-1, 1); }
                    break;
                case 7:  // solid
                    v = base[0];
                    break;
                default:  // a channel uncorrelated with the others
                    for(u32 c = 0; c < 3; ++c) { v[c] = base[0][c] + ((base[1][c] - base[0][c]) * x) / 3; }
                    v[static_cast<u32>(base[2][0]) % 3] = rng.range(0, 255);
                    v[3] = base[0][3] + rng.range(-30, 30);
                    break;
                }
                if(opaque) { v[3] = 255; }
                px[i] = rgba(v[0], v[1], v[2], v[3]);
            }
            blocks.push_back(px);
        }
        return blocks;
    }

    inline const std::array<f32, 4> uniform = {1, 1, 1, 1};
    inline const std::array<f32, 4> perceptual = {0.2126f * 3.0f, 0.7152f * 3.0f, 0.0722f * 3.0f, 1.0f};
    inline const std::array<f32, 4> no_alpha = {1, 1, 1, 0};
    inline const std::array<f32, 4> heavy_alpha = {0.5f, 1.0f, 0.25f, 3.0f};

    // The weights as EncodeOptions::channel_weights takes them.
    inline auto channel_weights(const std::array<f32, 4>& w) -> slop::array<f32, 4> { return {w[0], w[1], w[2], w[3]}; }

    inline auto flatten(const std::vector<Pixels>& blocks) -> std::vector<u32> {
        std::vector<u32> pixels;
        for(const auto& b : blocks) { pixels.insert(pixels.end(), b.begin(), b.end()); }
        return pixels;
    }

    // The configurations of the golden hashes: every tier with each weighting, and a few mode masks.
    struct Weighting {
        const char* name;
        std::array<f32, 4> w;
    };
    inline const std::array<Weighting, 5> golden_weightings = {{
        {"uniform", uniform},
        {"perceptual", perceptual},
        {"no_alpha", no_alpha},
        {"w1211", {1, 2, 1, 1}},
        {"heavy_alpha", heavy_alpha},
    }};

    struct GoldenConfig {
        Quality tier;
        const Weighting* weighting;
        u8 mask;
        [[nodiscard]] auto name() const -> std::string {
            char m[8];
            std::snprintf(m, sizeof m, "%02x", static_cast<unsigned>(mask));
            return std::string{slop::to_string(tier)} + " " + weighting->name + " m" + m;
        }
        [[nodiscard]] auto params() const -> Bc7Params { return {.tier = tier, .weights = weighting->w, .mode_mask = mask}; }
    };

    inline auto golden_configs() -> std::vector<GoldenConfig> {
        std::vector<GoldenConfig> configs;
        for(const Quality tier : all_qualities) {
            for(const Weighting& w : golden_weightings) { configs.push_back({tier, &w, 0xFF}); }
        }
        for(const u8 mask : {u8{0x40}, u8{0x0F}, u8{0xB0}}) {
            for(const Quality tier : {Quality::Realtime, Quality::Balanced, Quality::Production}) {
                for(const u32 w : {0u, 1u}) { configs.push_back({tier, &golden_weightings[w], mask}); }
            }
        }
        return configs;
    }

    // The blocks of the golden hashes: 700 (five full chunks of the kernels and a partial one).
    inline auto golden_pixels() -> std::vector<u32> { return flatten(make_blocks(0x60D7u, 700)); }

    // The output of version 0.6.0 (the scalar encoder, before the SIMD kernels) on golden_pixels, per configuration.
    // Every change to the BC7 encoder must keep these.
    struct Golden {
        const char* config;
        u64 hash;
    };
    inline constexpr Golden golden[] = {
        {"realtime uniform mff", 0xebb654ffce57affbull},
        {"realtime perceptual mff", 0xa5cbde78a1ee1985ull},
        {"realtime no_alpha mff", 0xfb0ac77e790314b1ull},
        {"realtime w1211 mff", 0x3788c677aec6c1e7ull},
        {"realtime heavy_alpha mff", 0x9a851a37fb016bf5ull},
        {"fast uniform mff", 0x51749413e862f196ull},
        {"fast perceptual mff", 0xb68a9f0da090892aull},
        {"fast no_alpha mff", 0xd928b46e62a9b322ull},
        {"fast w1211 mff", 0xb31c4caed188f121ull},
        {"fast heavy_alpha mff", 0xfaee3eb6d6af29eaull},
        {"balanced uniform mff", 0xcb96de014f27def0ull},
        {"balanced perceptual mff", 0x14d8c1232fdaee92ull},
        {"balanced no_alpha mff", 0x825fdb2a22357ce1ull},
        {"balanced w1211 mff", 0x48fed609b9e646c6ull},
        {"balanced heavy_alpha mff", 0x8c287241862b86e9ull},
        {"high uniform mff", 0x347211a4f1ac5ee7ull},
        {"high perceptual mff", 0x4cb0ebf83bf94e0bull},
        {"high no_alpha mff", 0x730f79d84f2dfbbfull},
        {"high w1211 mff", 0x94269e9147849543ull},
        {"high heavy_alpha mff", 0x60660faea88b6c67ull},
        {"production uniform mff", 0x03f56f47eb85adfcull},
        {"production perceptual mff", 0x28d7e1f7ca2f61ceull},
        {"production no_alpha mff", 0x28905b01c465943cull},
        {"production w1211 mff", 0xd5f805e927b66578ull},
        {"production heavy_alpha mff", 0xee2bddc994713d60ull},
        {"realtime uniform m40", 0x66fbcad90fd96460ull},
        {"realtime perceptual m40", 0xc1417da692c5f847ull},
        {"balanced uniform m40", 0x60c0c82bbf0dafc0ull},
        {"balanced perceptual m40", 0x4f872d55caa8b751ull},
        {"production uniform m40", 0xc0fb275ed61f1a4eull},
        {"production perceptual m40", 0x40eda9156b856b5full},
        {"realtime uniform m0f", 0xe0066ae134dcf272ull},
        {"realtime perceptual m0f", 0xb5f1e9526fd1beafull},
        {"balanced uniform m0f", 0x22b522c77acc6d5cull},
        {"balanced perceptual m0f", 0x241bf83a36bc9ed2ull},
        {"production uniform m0f", 0x00951b2a73e3a95cull},
        {"production perceptual m0f", 0xb5ba6a893fecf3a2ull},
        {"realtime uniform mb0", 0x2c8808352fd5eb57ull},
        {"realtime perceptual mb0", 0xcac4127d0fbe7653ull},
        {"balanced uniform mb0", 0x2e1a14e2307fa1dcull},
        {"balanced perceptual mb0", 0xe05765ab021386f7ull},
        {"production uniform mb0", 0x72f1440fe7c17f01ull},
        {"production perceptual mb0", 0x023d0bd438e4d01dull},
    };

    inline auto golden_hash(const std::string& name) -> const Golden* {
        for(const Golden& g : golden) {
            if(name == g.config) { return &g; }
        }
        return nullptr;
    }
}
