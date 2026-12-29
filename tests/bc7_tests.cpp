// Tests of the BC7 encoder's internals (src/bc7.hpp) against bcdec: in all 8 modes the writer and the encoder's decoder
// model agree with bcdec bit for bit, and the error the encoder judged a block by is the error of bcdec's decode of the
// bytes it wrote, at every tier, with any weights and mode mask.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "bc7.hpp"
#include "bc7_blocks.hpp"
#include "bc7_tables.hpp"

#include <bcdec.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
    using namespace slop::detail;
    using namespace slop_test::rgba_blocks;
    using slop::Quality;
    using f64 = double;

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

    auto close(f64 predicted, f64 actual) -> bool { return std::abs(predicted - actual) <= (actual * 1e-5) + 1e-3; }
}

namespace {
    // The encoders: the scalar one, the entry point (which picks the widest kernel), and every kernel this CPU runs.
    struct Encoder {
        std::string name;
        Isa isa;
        enum class Kind : u8 { Scalar, Entry, Kernel } kind;
        void operator()(const u32* pixels, u32 count, const Bc7Params& params, u8* out) const {
            switch(kind) {
            case Kind::Scalar: bc7::encode_blocks_scalar(pixels, count, params, out); break;
            case Kind::Entry: encode_bc7_blocks(pixels, count, params, out); break;
            case Kind::Kernel: bc7::encode_blocks_with(isa, pixels, count, params, out); break;
            }
        }
    };

    auto encoders() -> std::vector<Encoder> {
        std::vector<Encoder> list = {{"scalar", Isa::Default, Encoder::Kind::Scalar}, {"entry", Isa::Default, Encoder::Kind::Entry}};
        for(const Isa isa : all_isas) {
            if(isa_available(isa)) { list.push_back({isa_name(isa), isa, Encoder::Kind::Kernel}); }
        }
        return list;
    }

    auto kernels() -> std::vector<Encoder> {
        std::vector<Encoder> list;
        for(const Encoder& e : encoders()) {
            if(e.kind == Encoder::Kind::Kernel) { list.push_back(e); }
        }
        return list;
    }
}

TEST_CASE("BC7: the bytes are those of version 0.6.0") {
    const std::vector<u32> pixels = golden_pixels();
    const auto count = static_cast<u32>(pixels.size() / 16);
    std::string missing;
    for(const Encoder& encode : encoders()) {
        for(const GoldenConfig& config : golden_configs()) {
            std::vector<u8> out(static_cast<std::size_t>(count) * 16);
            encode(pixels.data(), count, config.params(), out.data());
            const u64 h = hash_of(out);
            const std::string name = config.name();
            char line[96];
            std::snprintf(line, sizeof line, "        {\"%s\", 0x%016llxull},\n", name.c_str(), static_cast<unsigned long long>(h));
            const Golden* found = golden_hash(name);
            if(found == nullptr) {
                if(encode.kind == Encoder::Kind::Scalar) { missing += line; }
                continue;
            }
            CAPTURE(encode.name);
            CAPTURE(name);
            CHECK(found->hash == h);
        }
    }
    // A configuration without a golden hash: the lines to add (from the 0.6.0 encoder only).
    INFO("missing golden hashes:\n" << missing);
    CHECK(missing.empty());
}

TEST_CASE("BC7: every kernel writes the scalar encoder's bytes, block by block") {
    const std::vector<Pixels> blocks = make_blocks(0x7C31u, 900);
    const std::vector<u32> pixels = flatten(blocks);
    const auto count = static_cast<u32>(blocks.size());
    for(const GoldenConfig& config : golden_configs()) {
        const Bc7Params params = config.params();
        std::vector<u8> expected(static_cast<std::size_t>(count) * 16);
        bc7::encode_blocks_scalar(pixels.data(), count, params, expected.data());
        for(const Encoder& encode : kernels()) {
            std::vector<u8> out(static_cast<std::size_t>(count) * 16);
            encode(pixels.data(), count, params, out.data());
            u32 differing = 0;
            u32 first = count;
            for(u32 b = 0; b < count; ++b) {
                if(!std::equal(out.begin() + (b * 16), out.begin() + (b * 16) + 16, expected.begin() + (b * 16))) {
                    first = differing == 0 ? b : first;
                    ++differing;
                }
            }
            if(differing != 0) {
                // The first differing block: its kind (make_blocks' n % 9), modes and the errors of both as bcdec decodes them.
                const u8* want = expected.data() + (first * 16);
                const u8* got = out.data() + (first * 16);
                const f64 want_error = error_of(blocks[first], bcdec_decode(want), params.weights);
                const f64 got_error = error_of(blocks[first], bcdec_decode(got), params.weights);
                char line[240];
                std::snprintf(line, sizeof line, "%s, %s: %u blocks differ; first %u (kind %u): scalar mode %u error %.9g, kernel mode %u error %.9g",
                    encode.name.c_str(), config.name().c_str(), differing, first, first % 9, mode_of(want), want_error, mode_of(got), got_error);
                FAIL_CHECK(line);
            }
        }
    }
}

TEST_CASE("BC7: the exact judge's bounds hold: weights summing to 16 and blocks of 0 and 255, in every kernel") {
    // The kernels' integer judge keeps -2 w x and w p in 16 bits and a block's error below 2^24: these weights sum to
    // 16 (the most it takes), and blocks of 0 and 255 have the largest errors.
    std::vector<Pixels> blocks = make_blocks(0xB0D5u, 90);
    Lcg rng{0x255u};
    for(u32 n = 0; n < 150; ++n) {
        Pixels px{};
        for(u32 i = 0; i < 16; ++i) {
            const u32 x = i & 3u;
            const u32 y = i >> 2;
            std::array<int, 4> v{};
            for(u32 c = 0; c < 4; ++c) {
                switch(n % 3) {
                case 0: v[c] = ((x + y) & 1u) != 0 ? 255 : 0; break;  // a checkerboard, every channel alike
                case 1: v[c] = (((x >> (c & 1u)) + (y >> (c >> 1))) & 1u) != 0 ? 255 : 0; break;  // one per channel
                default: v[c] = rng.range(0, 1) != 0 ? 255 : 0; break;  // each byte 0 or 255
                }
            }
            if(n % 2 == 1 && n % 3 != 2) { v[3] = 255 - v[3]; }
            px[i] = rgba(v[0], v[1], v[2], v[3]);
        }
        blocks.push_back(px);
    }
    const std::vector<u32> pixels = flatten(blocks);
    const auto count = static_cast<u32>(blocks.size());
    for(const std::array<f32, 4>& weights : {std::array<f32, 4>{5, 6, 4, 1}, std::array<f32, 4>{16, 0, 0, 0}, std::array<f32, 4>{0, 0, 0, 16}}) {
        for(const Quality tier : all_qualities) {
            const Bc7Params params{.tier = tier, .weights = weights};
            std::vector<u8> expected(static_cast<std::size_t>(count) * 16);
            bc7::encode_blocks_scalar(pixels.data(), count, params, expected.data());
            for(const Encoder& encode : kernels()) {
                std::vector<u8> out(static_cast<std::size_t>(count) * 16);
                encode(pixels.data(), count, params, out.data());
                u32 differing = 0;
                for(u32 b = 0; b < count; ++b) { differing += std::equal(out.begin() + (b * 16), out.begin() + (b * 16) + 16, expected.begin() + (b * 16)) ? 0u : 1u; }
                CAPTURE(encode.name);
                CAPTURE(slop::to_string(tier));
                CAPTURE(weights[0]);
                CAPTURE(weights[3]);
                CHECK(differing == 0);
            }
        }
    }
}

TEST_CASE("BC7: a block's bytes do not depend on the other blocks of the call") {
    const std::vector<Pixels> blocks = make_blocks(0x51E7u, 150);
    const auto count = static_cast<u32>(blocks.size());
    const std::vector<u32> pixels = flatten(blocks);
    const std::vector<Pixels> reversed(blocks.rbegin(), blocks.rend());
    const std::vector<u32> reversed_pixels = flatten(reversed);
    for(const Quality tier : all_qualities) {
        for(const auto& weights : {uniform, perceptual}) {
            const Bc7Params params{.tier = tier, .weights = weights};
            std::vector<u8> expected(static_cast<std::size_t>(count) * 16);
            bc7::encode_blocks_scalar(pixels.data(), count, params, expected.data());
            for(const Encoder& encode : kernels()) {
                CAPTURE(encode.name);
                const std::string tier_text{slop::to_string(tier)};
                CAPTURE(tier_text);
                // Calls of 1 to 17 blocks.
                std::vector<u8> out(static_cast<std::size_t>(count) * 16);
                u32 calls = 0;
                for(u32 b = 0; b < count;) {
                    const u32 n = std::min(count - b, 1 + (calls++ % 17));
                    encode(pixels.data() + (static_cast<std::size_t>(b) * 16), n, params, out.data() + (static_cast<std::size_t>(b) * 16));
                    b += n;
                }
                CHECK(out == expected);
                // The blocks in reverse order.
                encode(reversed_pixels.data(), count, params, out.data());
                bool same = true;
                for(u32 b = 0; b < count; ++b) { same = same && std::equal(out.begin() + (b * 16), out.begin() + (b * 16) + 16, expected.begin() + ((count - 1 - b) * 16)); }
                CHECK(same);
            }
        }
    }
}

TEST_CASE("BC7: weights out of range are those of usable_weight, in every encoder") {
    CHECK(bc7::usable_weight(0.5f) == 0.5f);
    CHECK(bc7::usable_weight(bc7::max_weight) == bc7::max_weight);
    CHECK(bc7::usable_weight(std::numeric_limits<f32>::max()) == bc7::max_weight);
    CHECK(bc7::usable_weight(std::numeric_limits<f32>::infinity()) == bc7::max_weight);
    CHECK(bc7::usable_weight(-1.0f) == 0.0f);
    CHECK(bc7::usable_weight(std::numeric_limits<f32>::quiet_NaN()) == 0.0f);
    const std::vector<Pixels> blocks = make_blocks(0x0BADu, 90);
    const std::vector<u32> pixels = flatten(blocks);
    const auto count = static_cast<u32>(blocks.size());
    const f32 inf = std::numeric_limits<f32>::infinity();
    const f32 nan = std::numeric_limits<f32>::quiet_NaN();
    const f32 big = std::numeric_limits<f32>::max();
    for(const auto& weights : {std::array<f32, 4>{inf, 1, 1, 1}, std::array<f32, 4>{1, 1, 1, inf}, std::array<f32, 4>{1, big, 1, 1}, std::array<f32, 4>{nan, 2, -1, 1},
            std::array<f32, 4>{bc7::max_weight, 1, bc7::max_weight, bc7::max_weight}}) {
        std::array<f32, 4> usable{};
        for(u32 c = 0; c < 4; ++c) { usable[c] = bc7::usable_weight(weights[c]); }
        for(const Quality tier : all_qualities) {
            const std::string tier_text{slop::to_string(tier)};
            CAPTURE(tier_text);
            CAPTURE(weights[0]);
            CAPTURE(weights[1]);
            CAPTURE(weights[3]);
            const Bc7Params params{.tier = tier, .weights = weights};
            std::vector<u8> expected(static_cast<std::size_t>(count) * 16);
            bc7::encode_blocks_scalar(pixels.data(), count, {.tier = tier, .weights = usable}, expected.data());
            for(const Encoder& encode : encoders()) {
                CAPTURE(encode.name);
                std::vector<u8> out(static_cast<std::size_t>(count) * 16);
                encode(pixels.data(), count, params, out.data());
                CHECK(out == expected);
            }
            // Every error is finite: each block's error is bcdec's.
            for(u32 b = 0; b < count; ++b) {
                std::array<u8, 16> one{};
                const f32 e = bc7::encode_block(blocks[b].data(), params, one.data());
                CHECK(e < inf);
                CHECK(std::equal(one.begin(), one.end(), expected.begin() + (b * 16)));
            }
        }
    }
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
        for(const Quality tier : all_qualities) {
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
        for(const Quality tier : {Quality::Realtime, Quality::Balanced, Quality::Production}) {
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
            for(const Quality tier : all_qualities) {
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
        for(const Quality tier : all_qualities) {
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
    for(const Quality tier : all_qualities) {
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
