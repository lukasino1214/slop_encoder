// Tests of the BC1-BC3 colour kernels (src/bc1_kernel.hpp) through their internal entry points: every instruction set
// gives the same bytes, a block's bytes depend only on the block, never on the other blocks of the call, their number
// or its position among them, and the bytes are those of version 0.3.0 (golden hashes).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "bc1.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
    using namespace slop::detail;
    using slop::Tier;
    namespace bc1 = slop::detail::bc1;

    constexpr std::array all_isas = {bc1::Isa::Sse42, bc1::Isa::Avx2, bc1::Isa::Avx512, bc1::Isa::Avx512Vnni, bc1::Isa::Default};
    constexpr std::array all_tiers = {Tier::Realtime, Tier::Fast, Tier::Balanced, Tier::High, Tier::Production};

    struct Lcg {
        u32 state;
        auto next() -> u32 {
            state = state * 1664525u + 1013904223u;
            return state >> 8;
        }
        auto range(int lo, int hi) -> int { return lo + static_cast<int>(next() % static_cast<u32>(hi - lo + 1)); }
    };

    auto rgba(int r, int g, int b, int a) -> u32 {
        const auto c = [](int v) { return static_cast<u32>(v < 0 ? 0 : (v > 255 ? 255 : v)); };
        return c(r) | (c(g) << 8) | (c(b) << 16) | (c(a) << 24);
    }

    // Blocks of many kinds, mixed: noise, gradients with noise, a few colours (repeated points), solid, grey ramps,
    // and blocks with some, all or no transparent pixels. 16 u32 per block, R in the low byte.
    auto make_blocks(u32 count, u32 seed) -> std::vector<u32> {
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
        Tier tier;
        bool four_color_only;
        bool allow_three_color;
        u8 alpha_threshold;
        Weighting weighting;
    };

    auto weighting_name(Weighting w) -> std::string {
        switch(w) {
        case Weighting::Uniform: return "uniform";
        case Weighting::Perceptual: return "perceptual";
        case Weighting::Int121: return "w121";
        case Weighting::Int565: return "w565";
        case Weighting::Int888: return "w888";
        }
        return "";
    }

    auto describe(const Config& c) -> std::string {
        return std::string{slop::tier_name(c.tier)} + (c.four_color_only ? " bc3" : " bc1") + (c.allow_three_color ? "" : " no3") +
            " alpha " + std::to_string(c.alpha_threshold) + " " + weighting_name(c.weighting);
    }

    auto all_configs() -> std::vector<Config> {
        std::vector<Config> configs;
        for(const Tier tier : all_tiers) {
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

    auto params_of(const Config& c) -> bc1::KernelParams {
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

    auto encode(bc1::Isa isa, const u32* pixels, u32 count, const bc1::KernelParams& params) -> std::vector<u8> {
        std::vector<u8> out(static_cast<std::size_t>(count) * 8, 0xCD);
        bc1::encode_color_blocks_with(isa, pixels, count, params, out.data(), 8);
        return out;
    }

    // The first block whose bytes differ, or -1.
    auto first_difference(const std::vector<u8>& a, const std::vector<u8>& b) -> long {
        for(std::size_t i = 0; i < a.size(); i += 8) {
            if(std::memcmp(&a[i], &b[i], 8) != 0) { return static_cast<long>(i / 8); }
        }
        return -1;
    }

    // FNV-1a, 64 bits.
    auto hash_of(const std::vector<u8>& bytes) -> u64 {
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
    constexpr Golden golden[] = {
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

    auto available_isas() -> std::vector<bc1::Isa> {
        std::vector<bc1::Isa> isas;
        for(const bc1::Isa isa : all_isas) {
            if(bc1::isa_available(isa)) { isas.push_back(isa); }
        }
        return isas;
    }
}

TEST_CASE("the dispatcher picks an available instruction set") {
    const auto isas = available_isas();
    REQUIRE_FALSE(isas.empty());
    CHECK(bc1::isa_available(bc1::best_isa()));
    MESSAGE("kernels on this CPU: " << isas.size() << ", using " << std::string{bc1::isa_name(bc1::best_isa())});
}

TEST_CASE("every instruction set gives the same bytes") {
    // 700 blocks: two full chunks of the kernel and a partial one.
    const std::vector<u32> pixels = make_blocks(700, 7);
    const u32 count = static_cast<u32>(pixels.size() / 16);
    const auto isas = available_isas();
    for(const Config& config : all_configs()) {
        const bc1::KernelParams params = params_of(config);
        const std::vector<u8> reference = encode(isas.front(), pixels.data(), count, params);
        for(std::size_t k = 1; k < isas.size(); ++k) {
            INFO(describe(config) << ": " << std::string{bc1::isa_name(isas[k])} << " against " << std::string{bc1::isa_name(isas.front())});
            CHECK(first_difference(encode(isas[k], pixels.data(), count, params), reference) == -1);
        }
    }
}

TEST_CASE("the bytes are those of version 0.3.0") {
    const std::vector<u32> pixels = make_blocks(700, 7);
    const u32 count = static_cast<u32>(pixels.size() / 16);
    std::string missing;
    for(const Config& config : all_configs()) {
        const std::string name = describe(config);
        const u64 h = hash_of(encode(bc1::best_isa(), pixels.data(), count, params_of(config)));
        const Golden* found = nullptr;
        for(const Golden& g : golden) {
            if(name == g.config) { found = &g; }
        }
        char line[96];
        std::snprintf(line, sizeof line, "        {\"%s\", 0x%016llxull},\n", name.c_str(), static_cast<unsigned long long>(h));
        if(found == nullptr) {
            missing += line;
            continue;
        }
        INFO(name);
        CHECK(found->hash == h);
    }
    // A configuration without a golden hash: the lines to add (from the 0.3.0 kernel only).
    INFO("missing golden hashes:\n" << missing);
    CHECK(missing.empty());
}

TEST_CASE("a block's bytes depend only on the block") {
    const std::vector<u32> pixels = make_blocks(300, 11);
    const u32 count = static_cast<u32>(pixels.size() / 16);
    for(const bc1::Isa isa : available_isas()) {
        for(const Config& config : all_configs()) {
            INFO(describe(config) << ", " << std::string{bc1::isa_name(isa)});
            const bc1::KernelParams params = params_of(config);
            const std::vector<u8> together = encode(isa, pixels.data(), count, params);
            // Calls of 1 to 17 blocks: every lane position and vector fill, and blocks split across calls.
            for(u32 size = 1; size <= 17; ++size) {
                std::vector<u8> pieces(together.size(), 0xCD);
                for(u32 base = 0; base < count; base += size) {
                    const u32 n = count - base < size ? count - base : size;
                    bc1::encode_color_blocks_with(isa, &pixels[static_cast<std::size_t>(base) * 16], n, params, &pieces[static_cast<std::size_t>(base) * 8], 8);
                }
                INFO("calls of " << size << " blocks");
                CHECK(first_difference(pieces, together) == -1);
            }
            // The blocks in reverse order: other neighbours in every vector and chunk.
            std::vector<u32> reversed(pixels.size());
            for(u32 b = 0; b < count; ++b) { std::memcpy(&reversed[static_cast<std::size_t>(count - 1 - b) * 16], &pixels[static_cast<std::size_t>(b) * 16], 64); }
            const std::vector<u8> backwards = encode(isa, reversed.data(), count, params);
            long differing = -1;
            for(u32 b = 0; b < count && differing < 0; ++b) {
                if(std::memcmp(&backwards[static_cast<std::size_t>(count - 1 - b) * 8], &together[static_cast<std::size_t>(b) * 8], 8) != 0) { differing = static_cast<long>(b); }
            }
            CHECK(differing == -1);
        }
    }
}

TEST_CASE("transparent and solid blocks among others") {
    std::vector<u32> pixels = make_blocks(40, 3);
    const u32 count = static_cast<u32>(pixels.size() / 16);
    // Block 5: every pixel transparent. Block 6: solid opaque. Block 7: solid but half transparent.
    for(u32 i = 0; i < 16; ++i) {
        pixels[5 * 16 + i] = rgba(200, 100, 50, 0);
        pixels[6 * 16 + i] = rgba(17, 140, 230, 255);
        pixels[7 * 16 + i] = rgba(90, 90, 200, i % 2 == 0 ? 255 : 10);
    }
    for(const bc1::Isa isa : available_isas()) {
        for(const Tier tier : all_tiers) {
            INFO(std::string{slop::tier_name(tier)} << ", " << std::string{bc1::isa_name(isa)});
            Config bc1_alpha{tier, false, true, 128, Weighting::Uniform};
            const std::vector<u8> out = encode(isa, pixels.data(), count, params_of(bc1_alpha));
            // No counted pixel: both endpoints 0 and every index 3 (transparent black).
            constexpr std::array<u8, 8> clear = {0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF};
            CHECK(std::memcmp(&out[5 * 8], clear.data(), 8) == 0);
            // The solid blocks: the same bytes as alone.
            for(const u32 b : {6u, 7u}) {
                const std::vector<u8> alone = encode(isa, &pixels[static_cast<std::size_t>(b) * 16], 1, params_of(bc1_alpha));
                CHECK(std::memcmp(&out[static_cast<std::size_t>(b) * 8], alone.data(), 8) == 0);
            }
            // Block 7 keeps its transparent pixels: 3-colour mode (c0 <= c1), index 3 where alpha < 128.
            const u32 c0 = out[7 * 8] | (u32{out[7 * 8 + 1]} << 8);
            const u32 c1 = out[7 * 8 + 2] | (u32{out[7 * 8 + 3]} << 8);
            CHECK(c0 <= c1);
            u32 bits = 0;
            std::memcpy(&bits, &out[7 * 8 + 4], 4);
            for(u32 i = 0; i < 16; i += 2) { CHECK(((bits >> (2 * (i + 1))) & 3u) == 3u); }
            // BC2/BC3 colour: alpha is ignored, so block 5 is a solid colour, not transparent.
            Config bc3{tier, true, true, 0, Weighting::Uniform};
            const std::vector<u8> colour = encode(isa, pixels.data(), count, params_of(bc3));
            CHECK(std::memcmp(&colour[5 * 8], clear.data(), 8) != 0);
        }
    }
}
