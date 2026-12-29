#pragma once

// Test data shared by the tests of the BC1-BC3 colour kernels (kernel_tests.cpp) and of the CUDA encoders
// (cuda_tests.cpp, cuda_bc23_tests.cpp): blocks of many kinds, the option sets, and the golden hashes both must reproduce.

#include "bc1.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace slop_test {
    using namespace slop::detail;
    using slop::Quality;
    namespace bc1 = slop::detail::bc1;

    inline constexpr std::array all_qualities = {Quality::Realtime, Quality::Fast, Quality::Balanced, Quality::High, Quality::Production};

    struct Lcg {
        u32 state;
        auto next() -> u32 {
            state = state * 1664525u + 1013904223u;
            return state >> 8;
        }
        auto range(int lo, int hi) -> int { return lo + static_cast<int>(next() % static_cast<u32>(hi - lo + 1)); }
    };

    inline auto rgba(int r, int g, int b, int a) -> u32 {
        const auto c = [](int v) { return static_cast<u32>(v < 0 ? 0 : (v > 255 ? 255 : v)); };
        return c(r) | (c(g) << 8) | (c(b) << 16) | (c(a) << 24);
    }

    // Blocks of many kinds, mixed: noise, gradients with noise, a few colours (repeated points), solid, grey ramps,
    // and blocks with some, all or no transparent pixels. 16 u32 per block, R in the low byte.
    inline auto make_blocks(u32 count, u32 seed) -> std::vector<u32> {
        std::vector<u32> pixels(static_cast<std::size_t>(count) * 16);
        Lcg rng{seed};
        for(u32 b = 0; b < count; ++b) {
            u32* p = &pixels[static_cast<std::size_t>(b) * 16];
            const u32 kind = rng.next() % 9;
            const int r0 = rng.range(0, 255);
            const int g0 = rng.range(0, 255);
            const int b0 = rng.range(0, 255);
            const int dr = rng.range(-12, 12);
            const int dg = rng.range(-12, 12);
            const int db = rng.range(-12, 12);
            std::array<u32, 3> palette = {rgba(r0, g0, b0, 255), rgba(rng.range(0, 255), rng.range(0, 255), rng.range(0, 255), 255),
                rgba(rng.range(0, 255), rng.range(0, 255), rng.range(0, 255), 255)};
            for(u32 i = 0; i < 16; ++i) {
                const int x = static_cast<int>(i % 4);
                const int y = static_cast<int>(i / 4);
                const int t = x + y;
                u32 v = 0;
                switch(kind) {
                case 0: v = rgba(rng.range(0, 255), rng.range(0, 255), rng.range(0, 255), rng.range(0, 255)); break;
                case 1: v = rgba(r0 + dr * t + rng.range(-3, 3), g0 + dg * t + rng.range(-3, 3), b0 + db * t + rng.range(-3, 3), 255); break;
                case 2: v = palette[rng.next() % 3]; break;
                case 3: v = palette[0]; break;
                case 4: v = rgba(r0 + 4 * t, r0 + 4 * t, r0 + 4 * t, 255); break;
                case 5: v = rgba(r0 + dr * x, g0 + dg * y, b0, (rng.next() % 3 == 0) ? 0 : 255); break;
                case 6: v = rgba(r0 + rng.range(-2, 2), g0 + rng.range(-2, 2), b0 + rng.range(-2, 2), 255); break;
                case 7: v = rgba(r0, g0, b0, 0); break;  // every pixel transparent
                default: v = rgba(r0 + dr * t, g0 + dg * t, b0 + db * t, rng.range(100, 160)); break;
                }
                p[i] = v;
            }
        }
        return pixels;
    }

    // Error weights: uniform, perceptual (as src/api.cpp makes them), or integer weights, which the kernels may judge
    // with integer arithmetic (small ones) or must not (large ones).
    enum class Weighting : u8 { Uniform, Perceptual, Int121, Int565, Int888 };

    struct Config {
        Quality tier;
        bool four_color_only;
        bool allow_three_color;
        u8 alpha_threshold;
        Weighting weighting;
    };

    inline auto weighting_name(Weighting w) -> std::string {
        switch(w) {
        case Weighting::Uniform: return "uniform";
        case Weighting::Perceptual: return "perceptual";
        case Weighting::Int121: return "w121";
        case Weighting::Int565: return "w565";
        case Weighting::Int888: return "w888";
        }
        return "";
    }

    inline auto describe(const Config& c) -> std::string {
        return std::string{slop::to_string(c.tier)} + (c.four_color_only ? " bc3" : " bc1") + (c.allow_three_color ? "" : " no3") +
            " alpha " + std::to_string(c.alpha_threshold) + " " + weighting_name(c.weighting);
    }

    inline auto all_configs() -> std::vector<Config> {
        std::vector<Config> configs;
        for(const Quality tier : all_qualities) {
            for(const Weighting weighting : {Weighting::Uniform, Weighting::Perceptual}) {
                configs.push_back({tier, true, true, 0, weighting});
                for(const bool allow3 : {true, false}) {
                    for(const u8 threshold : {u8{0}, u8{128}}) { configs.push_back({tier, false, allow3, threshold, weighting}); }
                }
            }
            // Integer weights: BC1 with transparent pixels, and BC3.
            for(const Weighting weighting : {Weighting::Int121, Weighting::Int565, Weighting::Int888}) {
                configs.push_back({tier, true, true, 0, weighting});
                configs.push_back({tier, false, true, 128, weighting});
            }
        }
        return configs;
    }

    inline auto params_of(const Config& c) -> bc1::KernelParams {
        Settings s;
        s.tier = c.tier;
        std::array<f32, 3> w = {1.0f, 1.0f, 1.0f};
        switch(c.weighting) {
        case Weighting::Uniform: break;
        case Weighting::Perceptual: w = {0.2126f * 3.0f, 0.7152f * 3.0f, 0.0722f * 3.0f}; break;
        case Weighting::Int121: w = {1.0f, 2.0f, 1.0f}; break;
        case Weighting::Int565: w = {5.0f, 6.0f, 5.0f}; break;
        case Weighting::Int888: w = {8.0f, 8.0f, 8.0f}; break;
        }
        for(u32 i = 0; i < 3; ++i) { s.weights.w[i] = w[i]; }
        s.bc1_allow_three_color = c.allow_three_color;
        s.bc1_alpha_threshold = c.alpha_threshold;
        return bc1::make_params(s, c.four_color_only);
    }

    // The first block whose bytes differ, or -1.
    inline auto first_difference(const std::vector<u8>& a, const std::vector<u8>& b) -> long {
        for(std::size_t i = 0; i < a.size(); i += 8) {
            if(std::memcmp(&a[i], &b[i], 8) != 0) { return static_cast<long>(i / 8); }
        }
        return -1;
    }

    // FNV-1a, 64 bits.
    inline auto hash_of(const std::vector<u8>& bytes) -> u64 {
        u64 h = 0xcbf29ce484222325ull;
        for(const u8 b : bytes) { h = (h ^ b) * 0x100000001b3ull; }
        return h;
    }

    // The output of version 0.3.0 (before the integer and SWAR rewrites of the kernel) on make_blocks(700, 7), per
    // configuration. Every change to the kernel must keep these.
    struct Golden {
        const char* config;
        u64 hash;
    };
    inline constexpr Golden golden[] = {
        {"realtime bc3 alpha 0 uniform", 0x2c8840089bde4167ull},
        {"realtime bc1 alpha 0 uniform", 0x23e766b6103596f8ull},
        {"realtime bc1 alpha 128 uniform", 0xb50e1410b99fe446ull},
        {"realtime bc1 no3 alpha 0 uniform", 0x2c8840089bde4167ull},
        {"realtime bc1 no3 alpha 128 uniform", 0x30398f5bc2eae1d2ull},
        {"realtime bc3 alpha 0 perceptual", 0xe05c7b8edbb60689ull},
        {"realtime bc1 alpha 0 perceptual", 0x14cc127886b4419aull},
        {"realtime bc1 alpha 128 perceptual", 0xddb28429ce89490cull},
        {"realtime bc1 no3 alpha 0 perceptual", 0xe05c7b8edbb60689ull},
        {"realtime bc1 no3 alpha 128 perceptual", 0xe3df0c43d2351e14ull},
        {"realtime bc3 alpha 0 w121", 0xd575946ee14cd1efull},
        {"realtime bc1 alpha 128 w121", 0x7bbc5dfafe65eef0ull},
        {"realtime bc3 alpha 0 w565", 0x6f305c8cfac8225dull},
        {"realtime bc1 alpha 128 w565", 0x5da005263901e519ull},
        {"realtime bc3 alpha 0 w888", 0x7676fbcf4bec9f78ull},
        {"realtime bc1 alpha 128 w888", 0xca33ebf84c357425ull},
        {"fast bc3 alpha 0 uniform", 0xaf34a589a1d58235ull},
        {"fast bc1 alpha 0 uniform", 0xee2812b3df63e9d2ull},
        {"fast bc1 alpha 128 uniform", 0xb69a05c645ae6f93ull},
        {"fast bc1 no3 alpha 0 uniform", 0xaf34a589a1d58235ull},
        {"fast bc1 no3 alpha 128 uniform", 0xc3c1349001cf5dd7ull},
        {"fast bc3 alpha 0 perceptual", 0x90696348e1169a4eull},
        {"fast bc1 alpha 0 perceptual", 0xf5afd4ed0f390bfdull},
        {"fast bc1 alpha 128 perceptual", 0x674cee4baba86af1ull},
        {"fast bc1 no3 alpha 0 perceptual", 0x90696348e1169a4eull},
        {"fast bc1 no3 alpha 128 perceptual", 0x3f954ea3ef9b6611ull},
        {"fast bc3 alpha 0 w121", 0x46f8847cdbcda1d3ull},
        {"fast bc1 alpha 128 w121", 0xa361a62eb11a3b22ull},
        {"fast bc3 alpha 0 w565", 0xef230d2bfad27267ull},
        {"fast bc1 alpha 128 w565", 0x7b1416c88d602fb5ull},
        {"fast bc3 alpha 0 w888", 0xd90ec306601895d9ull},
        {"fast bc1 alpha 128 w888", 0x72146536d2802bf4ull},
        {"balanced bc3 alpha 0 uniform", 0x572f1337c8e01331ull},
        {"balanced bc1 alpha 0 uniform", 0xa4db7876dbe7c637ull},
        {"balanced bc1 alpha 128 uniform", 0x69263b3bf5ed8d79ull},
        {"balanced bc1 no3 alpha 0 uniform", 0xbfad7b33edb8e2c1ull},
        {"balanced bc1 no3 alpha 128 uniform", 0x0481388b69986359ull},
        {"balanced bc3 alpha 0 perceptual", 0x0efc6787376c73feull},
        {"balanced bc1 alpha 0 perceptual", 0x1e80ec8d3c65eda7ull},
        {"balanced bc1 alpha 128 perceptual", 0xc6716d7fca43baffull},
        {"balanced bc1 no3 alpha 0 perceptual", 0x875221ffd02780bfull},
        {"balanced bc1 no3 alpha 128 perceptual", 0x231a1fd0a037805full},
        {"balanced bc3 alpha 0 w121", 0x91fa985dc5261ebfull},
        {"balanced bc1 alpha 128 w121", 0xc297f4118b94b92full},
        {"balanced bc3 alpha 0 w565", 0x9f920cda1d1feb9full},
        {"balanced bc1 alpha 128 w565", 0xed39494e8b34ff7full},
        {"balanced bc3 alpha 0 w888", 0x4ad7e99ec9c99b08ull},
        {"balanced bc1 alpha 128 w888", 0x2ea4130f24e3362eull},
        {"high bc3 alpha 0 uniform", 0x146ee26464b5d79eull},
        {"high bc1 alpha 0 uniform", 0x556eb4f5b5345a71ull},
        {"high bc1 alpha 128 uniform", 0x9eef8015fcde4944ull},
        {"high bc1 no3 alpha 0 uniform", 0xcb59c924b7a0f4e1ull},
        {"high bc1 no3 alpha 128 uniform", 0x3273af342d809719ull},
        {"high bc3 alpha 0 perceptual", 0xda43e42300271d0eull},
        {"high bc1 alpha 0 perceptual", 0x2cba112c525b1a1aull},
        {"high bc1 alpha 128 perceptual", 0xdcd1b831c9507d61ull},
        {"high bc1 no3 alpha 0 perceptual", 0x3a10e5f9cd5cebebull},
        {"high bc1 no3 alpha 128 perceptual", 0x709840ea4260163cull},
        {"high bc3 alpha 0 w121", 0x599f728abc78590bull},
        {"high bc1 alpha 128 w121", 0x1de49faf5fc1036full},
        {"high bc3 alpha 0 w565", 0x242186528993f2f3ull},
        {"high bc1 alpha 128 w565", 0x247f20455fc57eeaull},
        {"high bc3 alpha 0 w888", 0x80276e2744f728f2ull},
        {"high bc1 alpha 128 w888", 0x9fac0146de437bccull},
        {"production bc3 alpha 0 uniform", 0x11814150bf72b643ull},
        {"production bc1 alpha 0 uniform", 0x307f9c2e45e6a1b0ull},
        {"production bc1 alpha 128 uniform", 0xd646850734f4602aull},
        {"production bc1 no3 alpha 0 uniform", 0xcf6eb4200570a363ull},
        {"production bc1 no3 alpha 128 uniform", 0xb62d4026c6f7c4c8ull},
        {"production bc3 alpha 0 perceptual", 0xff9aab2fd4b88b3eull},
        {"production bc1 alpha 0 perceptual", 0xe2aee8338557bf72ull},
        {"production bc1 alpha 128 perceptual", 0xd46e9181b3b9dce4ull},
        {"production bc1 no3 alpha 0 perceptual", 0xff9aab2fd4b88b3eull},
        {"production bc1 no3 alpha 128 perceptual", 0xceb3f9bdc7ef7ae4ull},
        {"production bc3 alpha 0 w121", 0x4b42e62d9c554bc9ull},
        {"production bc1 alpha 128 w121", 0xf7bcf443905df68aull},
        {"production bc3 alpha 0 w565", 0x6ccbebe9c815f8a9ull},
        {"production bc1 alpha 128 w565", 0x95d73aec5963798aull},
        {"production bc3 alpha 0 w888", 0xfdef1fc690f38d23ull},
        {"production bc1 alpha 128 w888", 0xd646850734f4602aull},
    };
}
