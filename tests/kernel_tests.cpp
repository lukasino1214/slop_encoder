// Tests of the BC1-BC3 colour kernels (src/bc1_kernel.hpp) and the BC4/BC5 channel kernels (src/bc4_kernel.hpp)
// through their internal entry points: every instruction set gives the same bytes, a block's bytes depend only on the
// block, never on the other blocks of the call, their number or its position among them, and the bytes are those of
// versions 0.3.0 (colour) and 0.4.0 (channel), locked by golden hashes. And downsample()'s filter kernels (src/mip_kernel.hpp)
// against their scalar functions.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "bc4.hpp"
#include "mip.hpp"
#include "channel_blocks.hpp"
#include "color_blocks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
    using namespace slop_test;  // color_blocks.hpp, channel_blocks.hpp: the blocks, the configurations and their golden hashes

    auto encode(Isa isa, const u32* pixels, u32 count, const bc1::KernelParams& params) -> std::vector<u8> {
        std::vector<u8> out(static_cast<std::size_t>(count) * 8, 0xCD);
        bc1::encode_color_blocks_with(isa, pixels, count, params, out.data(), 8);
        return out;
    }

    auto available_isas() -> std::vector<Isa> {
        std::vector<Isa> isas;
        for(const Isa isa : all_isas) {
            if(isa_available(isa)) { isas.push_back(isa); }
        }
        return isas;
    }
}

TEST_CASE("the dispatcher picks an available instruction set") {
    const auto isas = available_isas();
    REQUIRE_FALSE(isas.empty());
    CHECK(isa_available(best_isa()));
    MESSAGE("kernels on this CPU: " << isas.size() << ", using " << std::string{isa_name(best_isa())});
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
            INFO(describe(config) << ": " << std::string{isa_name(isas[k])} << " against " << std::string{isa_name(isas.front())});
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
        const u64 h = hash_of(encode(best_isa(), pixels.data(), count, params_of(config)));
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
    for(const Isa isa : available_isas()) {
        for(const Config& config : all_configs()) {
            INFO(describe(config) << ", " << std::string{isa_name(isa)});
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
    for(const Isa isa : available_isas()) {
        for(const Quality tier : all_qualities) {
            INFO(std::string{slop::to_string(tier)} << ", " << std::string{isa_name(isa)});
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

// ---- The channel kernels (BC4, BC5, BC3 alpha) ----------------------------------------------------------------------

namespace {
    auto encode(Isa isa, const u32* pixels, u32 count, const ChannelConfig& c) -> std::vector<u8> {
        std::vector<u8> out(static_cast<std::size_t>(count) * 8, 0xCD);
        bc4::encode_channel_blocks_with(isa, pixels, count, c.channel, make_channel_params(c.tier, c.snorm), out.data(), 8);
        return out;
    }
}

TEST_CASE("channel kernels: every instruction set gives the same bytes") {
    // 700 blocks: two full chunks of the kernel and a partial one.
    const std::vector<u32> pixels = make_channel_blocks(700, 7);
    const u32 count = static_cast<u32>(pixels.size() / 16);
    const auto isas = available_isas();
    for(const ChannelConfig& config : all_channel_configs()) {
        const std::vector<u8> reference = encode(isas.front(), pixels.data(), count, config);
        for(std::size_t k = 1; k < isas.size(); ++k) {
            INFO(describe(config) << ": " << std::string{isa_name(isas[k])} << " against " << std::string{isa_name(isas.front())});
            CHECK(first_difference(encode(isas[k], pixels.data(), count, config), reference) == -1);
        }
    }
}

TEST_CASE("channel kernels: the bytes match the golden hashes") {
    const std::vector<u32> pixels = make_channel_blocks(700, 7);
    const u32 count = static_cast<u32>(pixels.size() / 16);
    std::string missing;
    for(const ChannelConfig& config : all_channel_configs()) {
        const std::string name = describe(config);
        const u64 h = hash_of(encode(best_isa(), pixels.data(), count, config));
        const Golden* found = nullptr;
        for(const Golden& g : channel_golden) {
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
    // A configuration without a golden hash: the lines to add (only from bytes known to be 0.4.0's).
    INFO("missing golden hashes:\n" << missing);
    CHECK(missing.empty());
}

TEST_CASE("channel kernels: a block's bytes depend only on the block") {
    const std::vector<u32> pixels = make_channel_blocks(300, 11);
    const u32 count = static_cast<u32>(pixels.size() / 16);
    for(const Isa isa : available_isas()) {
        for(const ChannelConfig& config : all_channel_configs()) {
            INFO(describe(config) << ", " << std::string{isa_name(isa)});
            const std::vector<u8> together = encode(isa, pixels.data(), count, config);
            // Calls of 1 to 17 blocks: every lane position and vector fill, and blocks split across calls.
            for(u32 size = 1; size <= 17; ++size) {
                std::vector<u8> pieces(together.size(), 0xCD);
                for(u32 base = 0; base < count; base += size) {
                    const u32 n = count - base < size ? count - base : size;
                    bc4::encode_channel_blocks_with(isa, &pixels[static_cast<std::size_t>(base) * 16], n, config.channel, make_channel_params(config.tier, config.snorm),
                        &pieces[static_cast<std::size_t>(base) * 8], 8);
                }
                INFO("calls of " << size << " blocks");
                CHECK(first_difference(pieces, together) == -1);
            }
            // The blocks in reverse order: other neighbours in every vector and chunk.
            std::vector<u32> reversed(pixels.size());
            for(u32 b = 0; b < count; ++b) { std::memcpy(&reversed[static_cast<std::size_t>(count - 1 - b) * 16], &pixels[static_cast<std::size_t>(b) * 16], 64); }
            const std::vector<u8> backwards = encode(isa, reversed.data(), count, config);
            long differing = -1;
            for(u32 b = 0; b < count && differing < 0; ++b) {
                if(std::memcmp(&backwards[static_cast<std::size_t>(count - 1 - b) * 8], &together[static_cast<std::size_t>(b) * 8], 8) != 0) { differing = static_cast<long>(b); }
            }
            CHECK(differing == -1);
        }
    }
}

TEST_CASE("channel kernels: interleaved output and solid blocks") {
    std::vector<u32> pixels = make_channel_blocks(40, 3);
    const u32 count = static_cast<u32>(pixels.size() / 16);
    // Block 5: R solid 77, A solid 255.
    for(u32 i = 0; i < 16; ++i) { pixels[5 * 16 + i] = 77u | (0xFFu << 24); }
    for(const Isa isa : available_isas()) {
        for(const Quality tier : all_qualities) {
            INFO(std::string{slop::to_string(tier)} << ", " << std::string{isa_name(isa)});
            // BC5's layout: R in bytes 0..7, G in bytes 8..15 of each 16, written by two calls with stride 16.
            std::vector<u8> bc5(static_cast<std::size_t>(count) * 16, 0xCD);
            const ChannelParams params = make_channel_params(tier, false);
            bc4::encode_channel_blocks_with(isa, pixels.data(), count, 0, params, bc5.data(), 16);
            bc4::encode_channel_blocks_with(isa, pixels.data(), count, 1, params, bc5.data() + 8, 16);
            const std::vector<u8> red = encode(isa, pixels.data(), count, {tier, false, 0});
            const std::vector<u8> green = encode(isa, pixels.data(), count, {tier, false, 1});
            for(u32 b = 0; b < count; ++b) {
                CHECK(std::memcmp(&bc5[static_cast<std::size_t>(b) * 16], &red[static_cast<std::size_t>(b) * 8], 8) == 0);
                CHECK(std::memcmp(&bc5[static_cast<std::size_t>(b) * 16 + 8], &green[static_cast<std::size_t>(b) * 8], 8) == 0);
            }
            // A solid block: e0 = e1 = the value (the 6-value mode), every index 0.
            constexpr std::array<u8, 8> solid = {77, 77, 0, 0, 0, 0, 0, 0};
            CHECK(std::memcmp(&red[5 * 8], solid.data(), 8) == 0);
            // SNORM: the byte 77 is the value 77, kept as 77 + 127 and stored as an endpoint minus 127, so the same bytes.
            const std::vector<u8> signed_red = encode(isa, pixels.data(), count, {tier, true, 0});
            CHECK(std::memcmp(&signed_red[5 * 8], solid.data(), 8) == 0);
        }
    }
}

namespace {
    // A BC4 block's squared error over channel 0 of the pixels (UNORM), on the palette the encoder uses (bc4_kernel.hpp).
    auto bc4_error(const u8* block, const u32* pixel16) -> u32 {
        constexpr u32 w6[6] = {9363, 18724, 28086, 37450, 46812, 56173};
        constexpr u32 w4[4] = {13107, 26215, 39321, 52429};
        const u32 e0 = block[0];
        const u32 e1 = block[1];
        u32 p[8] = {e0, e1, 0, 0, 0, 0, 0, 255};
        if(e0 > e1) {
            for(u32 k = 0; k < 6; ++k) { p[k + 2] = (w6[5 - k] * e0 + w6[k] * e1 + 32768) >> 16; }
        } else {
            for(u32 k = 0; k < 4; ++k) { p[k + 2] = (w4[3 - k] * e0 + w4[k] * e1 + 32768) >> 16; }
        }
        u64 indices = 0;
        for(u32 k = 0; k < 6; ++k) { indices |= static_cast<u64>(block[2 + k]) << (8 * k); }
        u32 error = 0;
        for(u32 i = 0; i < 16; ++i) {
            const int d = static_cast<int>(pixel16[i] & 0xFF) - static_cast<int>(p[(indices >> (3 * i)) & 7]);
            error += static_cast<u32>(d * d);
        }
        return error;
    }
}

TEST_CASE("channel kernels: no tier ends with a larger error than Realtime's or Fast's") {
    // Every tier starts from Realtime's pairs, and from Balanced on from Fast's, and takes only a strictly lower
    // error, so a judge that gets an error wrong shows up as a block that ends worse. The blocks: a cluster with a
    // few 0 and 255 values among it, where both modes compete and narrow 8-value pairs leave pixels far from every
    // entry.
    constexpr u32 count = 600;
    std::vector<u32> pixels(static_cast<std::size_t>(count) * 16);
    Lcg rng{23};
    for(u32 b = 0; b < count; ++b) {
        const int center = rng.range(10, 245);
        const int spread = rng.range(1, 8);
        const u32 zeros = rng.next() % 4;
        const u32 tops = rng.next() % 4;
        for(u32 i = 0; i < 16; ++i) {
            const int v = i < zeros ? 0 : (i < zeros + tops ? 255 : center + rng.range(-spread, spread));
            pixels[b * 16 + (i * 7) % 16] = rgba(v, 0, 0, 255);
        }
    }
    for(const Isa isa : available_isas()) {
        INFO(std::string{isa_name(isa)});
        std::vector<std::vector<u8>> out;
        for(const Quality tier : all_qualities) { out.push_back(encode(isa, pixels.data(), count, {tier, false, 0})); }
        u32 worse = 0;
        for(u32 b = 0; b < count; ++b) {
            const u32* block = &pixels[static_cast<std::size_t>(b) * 16];
            const u32 realtime = bc4_error(&out[0][static_cast<std::size_t>(b) * 8], block);
            const u32 fast = bc4_error(&out[1][static_cast<std::size_t>(b) * 8], block);
            worse += fast > realtime ? 1 : 0;
            for(std::size_t t = 2; t < out.size(); ++t) { worse += bc4_error(&out[t][static_cast<std::size_t>(b) * 8], block) > fast ? 1 : 0; }
        }
        CHECK(worse == 0);
    }
}

#if defined(SLOP_JUDGE_TESTS)
namespace slop::detail::bc4 {
    // tests/bc4_judge_<isa>.cpp
    auto judge_mismatches_sse42(u32 seed, u32 rounds) -> u32;
    auto judge_mismatches_avx2(u32 seed, u32 rounds) -> u32;
    auto judge_mismatches_avxvnni(u32 seed, u32 rounds) -> u32;
    auto judge_mismatches_avx512(u32 seed, u32 rounds) -> u32;
    auto judge_mismatches_avx512vnni(u32 seed, u32 rounds) -> u32;
}

TEST_CASE("channel kernels: the byte judge gives the 16-bit judge's errors") {
    using Judge = u32 (*)(u32, u32);
    const std::pair<Isa, Judge> judges[] = {{Isa::Sse42, bc4::judge_mismatches_sse42}, {Isa::Avx2, bc4::judge_mismatches_avx2}, {Isa::AvxVnni, bc4::judge_mismatches_avxvnni},
                                            {Isa::Avx512, bc4::judge_mismatches_avx512}, {Isa::Avx512Vnni, bc4::judge_mismatches_avx512vnni}};
    for(const auto& [isa, judge] : judges) {
        if(!isa_available(isa)) { continue; }
        INFO(std::string{isa_name(isa)});
        CHECK(judge(29, 4000) == 0);
    }
}
#endif

TEST_CASE("channel kernels: BC5's pair entry gives the bytes of two single-channel calls") {
    // 300 blocks: whole chunks' worth of vectors and a partial vector at the end on every width; stride 16 (whole
    // vector stores) and 24 (one block at a time, the bytes between untouched).
    const std::vector<u32> pixels = make_channel_blocks(300, 13);
    const u32 count = static_cast<u32>(pixels.size() / 16);
    for(const Isa isa : available_isas()) {
        for(const Quality tier : all_qualities) {
            for(const bool snorm : {false, true}) {
                for(const std::size_t stride : {std::size_t{16}, std::size_t{24}}) {
                    INFO(std::string{slop::to_string(tier)} << (snorm ? " snorm, " : " unorm, ") << std::string{isa_name(isa)} << ", stride " << stride);
                    const ChannelParams params = make_channel_params(tier, snorm);
                    std::vector<u8> two(static_cast<std::size_t>(count) * stride, 0xCD);
                    bc4::encode_channel_blocks_with(isa, pixels.data(), count, 0, params, two.data(), stride);
                    bc4::encode_channel_blocks_with(isa, pixels.data(), count, 1, params, two.data() + 8, stride);
                    std::vector<u8> pair(static_cast<std::size_t>(count) * stride, 0xCD);
                    bc4::encode_channel_pair_blocks_with(isa, pixels.data(), count, params, pair.data(), stride);
                    CHECK(pair == two);
                }
            }
        }
    }
}

TEST_CASE("BC2 alpha: the kernels give the scalar encoder's bytes") {
    // Every alpha value (16 blocks of 16 consecutive values, the other channels noise), then mixed blocks.
    std::vector<u32> pixels = make_channel_blocks(200, 17);
    for(u32 a = 0; a < 256; ++a) { pixels[a] = (pixels[a] & 0x00FFFFFFu) | (a << 24); }
    const u32 count = static_cast<u32>(pixels.size() / 16);
    std::vector<u8> expected(static_cast<std::size_t>(count) * 16, 0xCD);
    for(u32 b = 0; b < count; ++b) { encode_bc2_alpha(&pixels[static_cast<std::size_t>(b) * 16], &expected[static_cast<std::size_t>(b) * 16]); }
    for(const Isa isa : available_isas()) {
        INFO(std::string{isa_name(isa)});
        std::vector<u8> out(static_cast<std::size_t>(count) * 16, 0xCD);
        bc4::encode_bc2_alpha_blocks_with(isa, pixels.data(), count, out.data(), 16);
        CHECK(out == expected);
    }
}

namespace {
    // Random floats in -4..4, with zeros of both signs, infinities and NaNs now and then.
    auto mip_values(std::size_t n, u32 seed) -> std::vector<float> {
        std::vector<float> v(n);
        u32 state = seed;
        for(float& x : v) {
            state = state * 1664525u + 1013904223u;
            const u32 r = state >> 8;
            x = static_cast<float>(r & 0xFFFFu) / 8192.0f - 4.0f;
            if(r % 101 == 0) { x = 0.0f; }
            if(r % 103 == 0) { x = -0.0f; }
            if(r % 211 == 0) { x = (r & 0x10000u) != 0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity(); }
            if(r % 307 == 0) { x = std::numeric_limits<float>::quiet_NaN(); }
        }
        return v;
    }

    // The same bits, or both NaN (which NaN an addition keeps depends on the order of its operands: src/mip.cpp writes
    // every NaN as one).
    auto same_floats(const std::vector<float>& a, const std::vector<float>& b) -> bool {
        if(a.size() != b.size()) { return false; }
        for(std::size_t i = 0; i < a.size(); ++i) {
            if(std::isnan(a[i]) && std::isnan(b[i])) { continue; }
            if(std::memcmp(&a[i], &b[i], sizeof(float)) != 0) { return false; }
        }
        return true;
    }
}

TEST_CASE("mip kernels: every instruction set gives the scalar values") {
    constexpr u32 stride = 211;  // odd: the vector loops end on a tail
    const auto isas = available_isas();
    for(const u32 count : {1u, 2u, 3u, 7u, 12u, 19u}) {
        for(const auto [n_even, n_odd] : {std::pair{0u, 0u}, {1u, 0u}, {5u, 5u}, {33u, 32u}, {150u, 149u}, {211u, 210u}}) {
            CAPTURE(count);
            CAPTURE(n_even);
            const std::vector<float> weights = mip_values(count, 3 + count);
            std::vector<std::vector<float>> rows;
            std::vector<const float*> row_pointers;
            for(u32 k = 0; k < count; ++k) { rows.push_back(mip_values(std::size_t{mip::planes} * stride, 100 + k)); }
            for(const auto& r : rows) { row_pointers.push_back(r.data()); }
            std::vector<float> reference(std::size_t{mip::planes} * stride, 7.0f);
            mip::vertical_scalar(row_pointers.data(), weights.data(), count, reference.data(), stride, n_even, n_odd);
            for(const Isa isa : isas) {
                INFO("vertical, " << std::string{isa_name(isa)});
                std::vector<float> out(reference.size(), 7.0f);
                mip::vertical_with(isa, row_pointers.data(), weights.data(), count, out.data(), stride, n_even, n_odd);
                CHECK(same_floats(out, reference));
            }

            // The horizontal pass reads up to (count - 1) / 2 + width - 1 of each half-plane.
            const u32 width = n_odd + 1 > (count - 1) / 2 ? n_odd + 1 - (count - 1) / 2 : 0;
            const u32 out_stride = 160;
            const u32 used = std::min(width, out_stride);
            std::vector<float> h_reference(std::size_t{4} * out_stride, 7.0f);
            mip::horizontal2_scalar(rows[0].data(), stride, weights.data(), count, h_reference.data(), out_stride, used);
            for(const Isa isa : isas) {
                INFO("horizontal, " << std::string{isa_name(isa)} << ", width " << used);
                std::vector<float> out(h_reference.size(), 7.0f);
                mip::horizontal2_with(isa, rows[0].data(), stride, weights.data(), count, out.data(), out_stride, used);
                CHECK(same_floats(out, h_reference));
            }
        }
    }
}
