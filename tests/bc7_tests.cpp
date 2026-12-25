// Tests of the BC7 encoder's internals (src/bc7.hpp) against bcdec: in all 8 modes the writer and the encoder's decoder
// model agree with bcdec bit for bit, and the error the encoder judged a block by is the error of bcdec's decode of the
// bytes it wrote, at every tier, with any weights and mode mask.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "bc7.hpp"
#include "bc7_tables.hpp"

#include <bcdec.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <string>
#include <vector>

namespace {
    using namespace slop::detail;
    using slop::Tier;
    using f64 = double;

    constexpr std::array all_tiers = {Tier::Realtime, Tier::Fast, Tier::Balanced, Tier::High, Tier::Production};

    struct Lcg {
        u32 state;
        auto next() -> u32 {
            state = state * 1664525u + 1013904223u;
            return state >> 8;
        }
        auto range(int lo, int hi) -> int { return lo + static_cast<int>(next() % static_cast<u32>(hi - lo + 1)); }
    };

    using Pixels = std::array<u32, 16>;

    auto bcdec_decode(const u8* block) -> std::array<u8, 64> {
        std::array<u8, 64> out{};
        bcdec_bc7(block, out.data(), 16);
        return out;
    }

    auto error_of(const Pixels& source, const std::array<u8, 64>& decoded, const std::array<f32, 4>& weights) -> f64 {
        f64 e = 0;
        for(u32 i = 0; i < 16; ++i) {
            for(u32 c = 0; c < 4; ++c) {
                const f64 d = static_cast<f64>(decoded[(i * 4) + c]) - static_cast<f64>((source[i] >> (8 * c)) & 0xFFu);
                e += static_cast<f64>(weights[c]) * d * d;
            }
        }
        return e;
    }

    auto mode_of(const u8* block) -> u32 { return block[0] == 0 ? 8u : static_cast<u32>(std::countr_zero(block[0])); }

    auto rgba(int r, int g, int b, int a) -> u32 {
        const auto c = [](int v) { return static_cast<u32>(std::clamp(v, 0, 255)); };
        return c(r) | (c(g) << 8) | (c(b) << 16) | (c(a) << 24);
    }

    // Blocks of many kinds: noise, gradients, two and three flat or noisy regions, alpha ramps and cut-outs, near-solid
    // and solid blocks, opaque and transparent.
    auto make_blocks(u32 seed, u32 count) -> std::vector<Pixels> {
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

    // Random contents of a mode, every field within its width and the anchor indices one bit short.
    auto random_contents(Lcg& rng, u32 mode) -> bc7::Contents {
        const bc7::Mode& m = bc7::modes[mode];
        bc7::Contents c{};
        c.mode = static_cast<u8>(mode);
        c.partition = static_cast<u8>(m.partition_bits == 0 ? 0 : rng.range(0, (1 << m.partition_bits) - 1));
        c.rotation = static_cast<u8>(m.rotation_bits == 0 ? 0 : rng.range(0, 3));
        c.isel = static_cast<u8>(m.isel_bits == 0 ? 0 : rng.range(0, 1));
        for(u32 e = 0; e < 2u * m.subsets; ++e) {
            for(u32 f = 0; f < 3; ++f) { c.q[e][f] = static_cast<u8>(rng.range(0, (1 << m.color_bits) - 1)); }
            c.q[e][3] = static_cast<u8>(m.alpha_bits == 0 ? 0 : rng.range(0, (1 << m.alpha_bits) - 1));
            c.p[e] = static_cast<u8>(m.pbits == bc7::PBits::None ? 0 : rng.range(0, 1));
        }
        if(m.pbits == bc7::PBits::Shared) {
            for(u32 r = 0; r < m.subsets; ++r) { c.p[(2 * r) + 1] = c.p[2 * r]; }
        }
        // Which index widths the two sets have: modes 4/5 put the colour fields' indices in `index`, the alpha field's in
        // index2 (mode 4 with isel = 1 gives the colour fields the 3-bit set).
        u32 bits = m.index_bits;
        u32 bits2 = m.index2_bits;
        if(mode == 4 && c.isel != 0) { std::swap(bits, bits2); }
        for(u32 i = 0; i < 16; ++i) {
            bool anchor = i == 0;
            for(u32 r = 1; r < m.subsets; ++r) { anchor = anchor || i == bc7::anchor_of(m.subsets, c.partition, r); }
            c.index[i] = static_cast<u8>(rng.range(0, (1 << (bits - (anchor ? 1 : 0))) - 1));
            if(bits2 != 0) { c.index2[i] = static_cast<u8>(rng.range(0, (1 << (bits2 - (i == 0 ? 1 : 0))) - 1)); }
        }
        return c;
    }

    const std::array<f32, 4> uniform = {1, 1, 1, 1};
    const std::array<f32, 4> perceptual = {0.2126f * 3.0f, 0.7152f * 3.0f, 0.0722f * 3.0f, 1.0f};
    const std::array<f32, 4> no_alpha = {1, 1, 1, 0};
    const std::array<f32, 4> heavy_alpha = {0.5f, 1.0f, 0.25f, 3.0f};

    auto close(f64 predicted, f64 actual) -> bool { return std::abs(predicted - actual) <= (actual * 1e-5) + 1e-3; }
}

TEST_CASE("BC7: the writer and the decoder model agree with bcdec in every mode") {
    Lcg rng{0x5EED7u};
    for(u32 mode = 0; mode < 8; ++mode) {
        for(u32 n = 0; n < 2000; ++n) {
            const bc7::Contents c = random_contents(rng, mode);
            std::array<u8, 16> block{};
            bc7::write_block(c, block.data());
            const auto expected = bc7::decode(c);
            const auto actual = bcdec_decode(block.data());
            INFO("mode ", mode, " partition ", static_cast<int>(c.partition), " rotation ", static_cast<int>(c.rotation), " isel ", static_cast<int>(c.isel));
            REQUIRE(mode_of(block.data()) == mode);
            REQUIRE(expected == actual);
        }
    }
}

TEST_CASE("BC7: the solid-colour table interpolates every byte exactly") {
    for(u32 v = 0; v < 256; ++v) {
        const bc7::SolidPair pair = bc7::solid5[v];
        const auto a = static_cast<i32>(bc7::expand(pair.q0, 7));
        const auto b = static_cast<i32>(bc7::expand(pair.q1, 7));
        const i32 decoded = (((64 - 21) * a) + (21 * b) + 32) >> 6;
        CHECK(decoded == static_cast<i32>(v));
    }
}

TEST_CASE("BC7: the one-colour tables decode each byte within their miss, the nearest any pair of fields gets") {
    struct Format {
        const bc7::OneTable* table;
        u32 bits;
        bool pbit;
        u32 p0;
        u32 p1;
        i32 weight;
    };
    const std::array<Format, 15> formats = {{
        {&bc7::one0_00, 4, true, 0, 0, 18},
        {&bc7::one0_10, 4, true, 1, 0, 18},
        {&bc7::one0_01, 4, true, 0, 1, 18},
        {&bc7::one0_11, 4, true, 1, 1, 18},
        {&bc7::one1_0, 6, true, 0, 0, 18},
        {&bc7::one1_1, 6, true, 1, 1, 18},
        {&bc7::one2, 5, false, 0, 0, 21},
        {&bc7::one3_00, 7, true, 0, 0, 21},
        {&bc7::one3_10, 7, true, 1, 0, 21},
        {&bc7::one3_01, 7, true, 0, 1, 21},
        {&bc7::one3_11, 7, true, 1, 1, 21},
        {&bc7::one7_00, 5, true, 0, 0, 21},
        {&bc7::one7_10, 5, true, 1, 0, 21},
        {&bc7::one7_01, 5, true, 0, 1, 21},
        {&bc7::one7_11, 5, true, 1, 1, 21},
    }};
    for(const Format& f : formats) {
        const u32 n = f.bits + (f.pbit ? 1u : 0u);
        const auto decode = [&](u32 q, u32 p, u32 q2, u32 p2) {
            const auto a = static_cast<i32>(bc7::expand(f.pbit ? (q << 1) | p : q, n));
            const auto b = static_cast<i32>(bc7::expand(f.pbit ? (q2 << 1) | p2 : q2, n));
            return (((64 - f.weight) * a) + (f.weight * b) + 32) >> 6;
        };
        // Every value some pair of fields decodes to.
        std::array<bool, 256> reached{};
        for(u32 q0 = 0; q0 < (1u << f.bits); ++q0) {
            for(u32 q1 = 0; q1 < (1u << f.bits); ++q1) { reached[static_cast<u32>(decode(q0, f.p0, q1, f.p1))] = true; }
        }
        for(i32 v = 0; v < 256; ++v) {
            const bc7::OnePair pair = (*f.table)[static_cast<u32>(v)];
            const i32 miss = decode(pair.q0, f.p0, pair.q1, f.p1) - v;
            CHECK(miss * miss == static_cast<i32>(pair.miss));
            i32 nearest = 256;
            for(i32 u = 0; u < 256; ++u) {
                if(reached[static_cast<u32>(u)]) { nearest = std::min(nearest, std::abs(u - v)); }
            }
            CHECK(nearest * nearest == static_cast<i32>(pair.miss));
        }
    }
}

TEST_CASE("BC7: the error the encoder judged is the error of bcdec's decode, at every tier") {
    const std::vector<Pixels> blocks = make_blocks(0xB7C7u, 180);
    for(const auto& weights : {uniform, perceptual, no_alpha, heavy_alpha}) {
        for(const Tier tier : all_tiers) {
            const Bc7Params params{.tier = tier, .weights = weights, .mode_mask = 0xFF};
            for(u32 n = 0; n < blocks.size(); ++n) {
                std::array<u8, 16> block{};
                const f32 predicted = bc7::encode_block(blocks[n].data(), params, block.data());
                const f64 actual = error_of(blocks[n], bcdec_decode(block.data()), weights);
                INFO("tier ", static_cast<int>(tier), " block ", n, " mode ", mode_of(block.data()), " weights ", weights[0], " ", weights[3]);
                if(weights == uniform) {
                    REQUIRE(static_cast<f64>(predicted) == actual);
                } else {
                    REQUIRE(close(static_cast<f64>(predicted), actual));
                }
            }
        }
    }
}

TEST_CASE("BC7: a single-mode mask uses only that mode, and its error is bcdec's") {
    const std::vector<Pixels> blocks = make_blocks(0xA5A5u, 72);
    for(u32 mode = 0; mode < 8; ++mode) {
        for(const Tier tier : {Tier::Realtime, Tier::Balanced, Tier::Production}) {
            const Bc7Params params{.tier = tier, .weights = perceptual, .mode_mask = static_cast<u8>(1u << mode)};
            for(u32 n = 0; n < blocks.size(); ++n) {
                std::array<u8, 16> block{};
                const f32 predicted = bc7::encode_block(blocks[n].data(), params, block.data());
                INFO("mode ", mode, " tier ", static_cast<int>(tier), " block ", n);
                REQUIRE(mode_of(block.data()) == mode);
                REQUIRE(close(static_cast<f64>(predicted), error_of(blocks[n], bcdec_decode(block.data()), perceptual)));
            }
        }
    }
}

TEST_CASE("BC7: a later tier never raises a block's error") {
    const std::vector<Pixels> blocks = make_blocks(0x7E57u, 180);
    for(const auto& weights : {uniform, perceptual}) {
        for(u32 n = 0; n < blocks.size(); ++n) {
            f32 previous = std::numeric_limits<f32>::infinity();
            for(const Tier tier : all_tiers) {
                std::array<u8, 16> block{};
                const f32 e = bc7::encode_block(blocks[n].data(), {.tier = tier, .weights = weights, .mode_mask = 0xFF}, block.data());
                INFO("block ", n, " tier ", static_cast<int>(tier));
                REQUIRE(e <= previous);
                previous = e;
            }
        }
    }
}

TEST_CASE("BC7: every solid colour is lossless at every tier") {
    Lcg rng{0x5011Du};
    for(u32 n = 0; n < 600; ++n) {
        Pixels px{};
        const u32 colour = n < 256 ? (n * 0x01010101u) : (rng.next() | (rng.next() << 24));
        px.fill(colour);
        for(const Tier tier : all_tiers) {
            std::array<u8, 16> block{};
            const f32 e = bc7::encode_block(px.data(), {.tier = tier}, block.data());
            INFO("colour ", colour, " tier ", static_cast<int>(tier));
            REQUIRE(e == 0.0f);
            REQUIRE(error_of(px, bcdec_decode(block.data()), uniform) == 0.0);
        }
    }
}

TEST_CASE("BC7: the batched entry point writes what the single block encoder writes") {
    const std::vector<Pixels> blocks = make_blocks(0xBA7Cu, 64);
    std::vector<u32> pixels;
    for(const auto& b : blocks) { pixels.insert(pixels.end(), b.begin(), b.end()); }
    for(const Tier tier : all_tiers) {
        const Bc7Params params{.tier = tier, .weights = perceptual, .mode_mask = 0xFF};
        std::vector<u8> batch(blocks.size() * 16);
        encode_bc7_blocks(pixels.data(), static_cast<u32>(blocks.size()), params, batch.data());
        for(u32 n = 0; n < blocks.size(); ++n) {
            std::array<u8, 16> single{};
            (void)bc7::encode_block(blocks[n].data(), params, single.data());
            INFO("tier ", static_cast<int>(tier), " block ", n);
            REQUIRE(std::equal(single.begin(), single.end(), batch.begin() + (n * 16)));
        }
    }
}
