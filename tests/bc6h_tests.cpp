// Tests of the BC6H encoder's internals (src/bc6h.hpp) against bcdec: in all 14 modes, UF16 and SF16, the writer and
// the encoder's decoder model agree with bcdec bit for bit, and the error the encoder judged a block by is the error of
// bcdec's decode of the bytes it wrote, at every tier.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "bc6h.hpp"
#include "bc6h_tables.hpp"

#include <bcdec.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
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

    using Halves = std::array<u16, 48>;

    auto bcdec_decode(const u8* block, bool is_signed) -> Halves {
        Halves out{};
        bcdec_bc6h_half(block, out.data(), 12, is_signed ? 1 : 0);
        return out;
    }

    // A half as the encoder's integer: its bits for UF16, the sign-magnitude value as a signed integer for SF16.
    auto to_int(u16 h, bool is_signed) -> f64 {
        if(is_signed && (h & 0x8000u) != 0) { return -static_cast<f64>(h & 0x7FFFu); }
        return static_cast<f64>(h);
    }

    auto error_of(const Halves& source, const Halves& decoded, bool is_signed, const std::array<f32, 3>& weights) -> f64 {
        f64 e = 0;
        for(u32 i = 0; i < 48; ++i) {
            const f64 d = to_int(decoded[i], is_signed) - to_int(source[i], is_signed);
            e += static_cast<f64>(weights[i % 3]) * d * d;
        }
        return e;
    }

    // A representable half from the encoder's integer domain (what sanitize_half gives).
    auto half_of(int v, bool is_signed) -> u16 {
        v = std::clamp(v, is_signed ? -0x7BFF : 0, 0x7BFF);
        if(v < 0) { return static_cast<u16>(0x8000 | -v); }
        return static_cast<u16>(v);
    }

    // Blocks of many kinds: noise over all values or a narrow range, gradients, two colours split by a BC6H shape, a sun
    // pixel on a sky, a flat block, near-flat blocks (mode 14's reach), and for SF16 values about zero.
    auto make_blocks(u32 count, u32 seed, bool is_signed) -> std::vector<Halves> {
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

    // Random fields of a mode, every endpoint within the fields' limits and (transformed) the deltas' reach of w.
    auto random_fields(Lcg& rng, const bc6h::Mode& m, bool is_signed) -> bc6h::Fields {
        const auto [lo, hi] = bc6h::field_limits(m.base_bits, is_signed);
        bc6h::Fields q{};
        for(u32 ch = 0; ch < 3; ++ch) {
            // Endpoints near the limits now and then: the decoder's special values sit there.
            const auto pick = [&] {
                switch(rng.next() % 6) {
                    case 0: return lo;
                    case 1: return hi;
                    case 2: return is_signed ? 0 : lo + 1;
                    default: return rng.range(lo, hi);
                }
            };
            q[0][ch] = pick();
            for(u32 e = 1; e < 2u * m.regions; ++e) {
                if(m.transformed) {
                    const int limit = 1 << (m.delta_bits[ch] - 1);
                    q[e][ch] = std::clamp(q[0][ch] + rng.range(-limit, limit - 1), lo, hi);
                } else {
                    q[e][ch] = pick();
                }
            }
        }
        return q;
    }

    auto describe(const Halves& h) -> std::string {
        std::string s;
        for(const u16 v : h) { s += std::to_string(v) + " "; }
        return s;
    }
}

TEST_CASE("the writer and the decoder model agree with bcdec in every mode") {
    Lcg rng{7};
    for(const bool is_signed : {false, true}) {
        CAPTURE(is_signed);
        for(u32 mode = 0; mode < bc6h::mode_count; ++mode) {
            CAPTURE(mode + 1);
            const bc6h::Mode& m = bc6h::modes[mode];
            u32 mismatches = 0;
            for(u32 trial = 0; trial < 2000; ++trial) {
                const u32 shape = m.regions == 2 ? rng.next() % 32 : 0;
                const bc6h::Fields q = random_fields(rng, m, is_signed);
                std::array<u8, 16> index{};
                const u32 top = m.regions == 2 ? 7 : 15;
                for(u32 i = 0; i < 16; ++i) {
                    const bool anchor = i == 0 || (m.regions == 2 && i == bc6h::anchor2[shape]);
                    index[i] = static_cast<u8>(rng.range(0, static_cast<int>(anchor ? top / 2 : top)));
                }
                alignas(16) std::array<u8, 16> block{};
                bc6h::write_block(mode, shape, q, index, block.data());
                const Halves expected = bc6h::decode(mode, shape, q, index, is_signed);
                const Halves actual = bcdec_decode(block.data(), is_signed);
                if(expected != actual) {
                    ++mismatches;
                    if(mismatches <= 2) { MESSAGE("shape ", shape, " model: ", describe(expected), " bcdec: ", describe(actual)); }
                }
            }
            CHECK(mismatches == 0);
        }
    }
}

TEST_CASE("the encoder's error is the error of bcdec's decode of its bytes, at every tier") {
    constexpr std::array<std::array<f32, 3>, 2> weightings = {{{1, 1, 1}, {0.2126f, 0.7152f, 0.0722f}}};
    for(const bool is_signed : {false, true}) {
        CAPTURE(is_signed);
        const std::vector<Halves> blocks = make_blocks(600, is_signed ? 31u : 30u, is_signed);
        for(const auto& weights : weightings) {
            CAPTURE(weights[0]);
            for(const Tier tier : all_tiers) {
                CAPTURE(static_cast<int>(tier));
                const Bc6hParams params{.is_signed = is_signed, .tier = tier, .weights = weights};
                u32 wrong = 0;
                for(const Halves& h : blocks) {
                    alignas(16) std::array<u8, 16> block{};
                    const f32 predicted = bc6h::encode_block(h.data(), params, block.data());
                    const f64 actual = error_of(h, bcdec_decode(block.data(), is_signed), is_signed, weights);
                    // The encoder sums exact integers in f32: correctly rounded per addition.
                    const bool same = std::isfinite(predicted) && std::abs(static_cast<f64>(predicted) - actual) <= (actual * 1e-5) + 1e-3;
                    if(!same) {
                        ++wrong;
                        if(wrong <= 2) { MESSAGE("predicted ", predicted, " decoded ", actual, " block ", describe(h)); }
                    }
                }
                CHECK(wrong == 0);
            }
        }
    }
}

TEST_CASE("encode_bc6h_blocks writes what encode_block writes, block by block") {
    for(const bool is_signed : {false, true}) {
        const std::vector<Halves> blocks = make_blocks(64, 41u, is_signed);
        for(const Tier tier : all_tiers) {
            const Bc6hParams params{.is_signed = is_signed, .tier = tier};
            std::vector<u16> halves;
            for(const Halves& h : blocks) { halves.insert(halves.end(), h.begin(), h.end()); }
            std::vector<u8> batch(blocks.size() * 16);
            encode_bc6h_blocks(halves.data(), static_cast<u32>(blocks.size()), params, batch.data());
            for(std::size_t b = 0; b < blocks.size(); ++b) {
                alignas(16) std::array<u8, 16> one{};
                (void)bc6h::encode_block(blocks[b].data(), params, one.data());
                CHECK(std::equal(one.begin(), one.end(), batch.begin() + static_cast<std::ptrdiff_t>(b * 16)));
            }
        }
    }
}

TEST_CASE("a block whose every Realtime candidate loses its deltas to the anchor swap") {
    // From an HDR photo: the one-region candidates of Realtime each had to swap their endpoints for the anchor, which
    // put a delta out of reach; mode 11 (no deltas) is the fallback.
    constexpr Halves h = {0x2D2C, 0x2E7C, 0x2690, 0x2DAC, 0x2ED4, 0x2650, 0x2BF8, 0x2CB4, 0x24B0, 0x2D04, 0x2DE4, 0x2730, 0x2E3C, 0x2F3C, 0x25F0, 0x2DB4,
        0x2E4C, 0x2630, 0x2CA4, 0x2D44, 0x2630, 0x2D14, 0x2DDC, 0x2730, 0x2EC4, 0x2F1C, 0x2750, 0x2E24, 0x2E94, 0x2868, 0x2D54, 0x2E1C, 0x2848, 0x2CC4,
        0x2D6C, 0x26D0, 0x2EB4, 0x2EF4, 0x2818, 0x2E8C, 0x2FCC, 0x28A8, 0x2D9C, 0x2E64, 0x28C8, 0x2C4C, 0x2CCC, 0x2610};
    for(const Tier tier : all_tiers) {
        CAPTURE(static_cast<int>(tier));
        const Bc6hParams params{.is_signed = false, .tier = tier};
        alignas(16) std::array<u8, 16> block{};
        const f32 predicted = bc6h::encode_block(h.data(), params, block.data());
        const f64 actual = error_of(h, bcdec_decode(block.data(), false), false, params.weights);
        CHECK(std::isfinite(predicted));
        CHECK(std::abs(static_cast<f64>(predicted) - actual) <= actual * 1e-5);
        // Mode 11 gives about 6e5 (Realtime) and the two-region modes about 2e5; the bad candidate once written gave 6e9.
        CHECK(actual < 1.0e6);
    }
}

TEST_CASE("flat blocks are exact at every tier") {
    for(const bool is_signed : {false, true}) {
        std::vector<int> values = {0, 1, 2, 0x3FF, 0x400, 0x3C00, 0x7BFE, 0x7BFF};
        for(int v = 0; v <= 0x7BFF; v += 97) { values.push_back(v); }
        if(is_signed) {
            const std::size_t n = values.size();
            for(std::size_t i = 0; i < n; ++i) { values.push_back(-values[i]); }
        }
        for(const Tier tier : all_tiers) {
            const Bc6hParams params{.is_signed = is_signed, .tier = tier};
            u32 lossy = 0;
            for(const int v : values) {
                Halves h{};
                for(u32 i = 0; i < 48; ++i) { h[i] = half_of(i % 3 == 0 ? v : (i % 3 == 1 ? v / 2 : 0x7BFF - std::abs(v)), is_signed); }
                alignas(16) std::array<u8, 16> block{};
                (void)bc6h::encode_block(h.data(), params, block.data());
                lossy += bcdec_decode(block.data(), is_signed) == h ? 0u : 1u;
            }
            CHECK(lossy == 0);
        }
    }
}

namespace {
    // FNV-1a, 64 bits.
    auto fnv1a(const std::vector<u8>& bytes, u64 h = 0xcbf29ce484222325ull) -> u64 {
        for(const u8 b : bytes) { h = (h ^ b) * 0x100000001b3ull; }
        return h;
    }

    // The error weights of the golden configurations: uniform, perceptual (as src/api.cpp makes them) and integer.
    struct Weighting {
        const char* name;
        std::array<f32, 3> w;
    };
    constexpr std::array<Weighting, 3> golden_weightings = {{
        {"uniform", {1.0f, 1.0f, 1.0f}},
        {"perceptual", {0.2126f * 3.0f, 0.7152f * 3.0f, 0.0722f * 3.0f}},
        {"w121", {1.0f, 2.0f, 1.0f}},
    }};

    struct GoldenConfig {
        bool is_signed;
        Tier tier;
        const Weighting* weighting;
        [[nodiscard]] auto name() const -> std::string { return std::string{is_signed ? "SF16 " : "UF16 "} + slop::tier_name(tier) + " " + weighting->name; }
        [[nodiscard]] auto params() const -> Bc6hParams { return {.is_signed = is_signed, .tier = tier, .weights = weighting->w}; }
    };

    auto golden_configs() -> std::vector<GoldenConfig> {
        std::vector<GoldenConfig> configs;
        for(const bool is_signed : {false, true}) {
            for(const Tier tier : all_tiers) {
                for(const Weighting& w : golden_weightings) { configs.push_back({is_signed, tier, &w}); }
            }
        }
        return configs;
    }

    // The blocks of the golden hashes: 700 per signedness (two full chunks of the kernels and a partial one).
    auto golden_halves(bool is_signed) -> std::vector<u16> {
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
    constexpr Golden golden[] = {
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

    auto golden_hash(const std::string& name) -> const Golden* {
        for(const Golden& g : golden) {
            if(name == g.config) { return &g; }
        }
        return nullptr;
    }
}

namespace {
    // The encoders: the scalar one and every kernel this CPU runs.
    struct Encoder {
        std::string name;
        Isa isa;
        bool scalar;
        void operator()(const u16* halves, u32 count, const Bc6hParams& params, u8* out) const {
            if(scalar) {
                bc6h::encode_blocks_scalar(halves, count, params, out);
            } else {
                bc6h::encode_blocks_with(isa, halves, count, params, out);
            }
        }
    };

    auto encoders() -> std::vector<Encoder> {
        std::vector<Encoder> list = {{"scalar", Isa::Default, true}};
        for(const Isa isa : all_isas) {
            if(isa_available(isa)) { list.push_back({isa_name(isa), isa, false}); }
        }
        return list;
    }

    auto kernels() -> std::vector<Encoder> {
        std::vector<Encoder> list = encoders();
        list.erase(list.begin());
        return list;
    }

    auto flatten(const std::vector<Halves>& blocks) -> std::vector<u16> {
        std::vector<u16> halves;
        for(const Halves& h : blocks) { halves.insert(halves.end(), h.begin(), h.end()); }
        return halves;
    }

    // The mode bits of a block (2 or 5 bits, as the block stores them).
    auto mode_code(const u8* block) -> unsigned { return (block[0] & 3u) < 2 ? block[0] & 3u : block[0] & 31u; }
}

TEST_CASE("BC6H: the bytes are those of version 0.5.0") {
    std::string missing;
    for(const Encoder& encode : encoders()) {
        for(const bool is_signed : {false, true}) {
            const std::vector<u16> halves = golden_halves(is_signed);
            const auto count = static_cast<u32>(halves.size() / 48);
            for(const GoldenConfig& config : golden_configs()) {
                if(config.is_signed != is_signed) { continue; }
                std::vector<u8> out(static_cast<std::size_t>(count) * 16);
                encode(halves.data(), count, config.params(), out.data());
                const u64 h = fnv1a(out);
                const std::string name = config.name();
                char line[96];
                std::snprintf(line, sizeof line, "        {\"%s\", 0x%016llxull},\n", name.c_str(), static_cast<unsigned long long>(h));
                const Golden* found = golden_hash(name);
                if(found == nullptr) {
                    if(encode.scalar) { missing += line; }
                    continue;
                }
                CAPTURE(encode.name);
                CAPTURE(name);
                CHECK(found->hash == h);
            }
        }
    }
    // A configuration without a golden hash: the lines to add (from the 0.5.0 encoder only).
    INFO("missing golden hashes:\n" << missing);
    CHECK(missing.empty());
}

TEST_CASE("BC6H: every kernel writes the scalar encoder's bytes, block by block") {
    for(const bool is_signed : {false, true}) {
        const std::vector<Halves> blocks = make_blocks(700, is_signed ? 171u : 170u, is_signed);
        const std::vector<u16> halves = flatten(blocks);
        const auto count = static_cast<u32>(blocks.size());
        for(const GoldenConfig& config : golden_configs()) {
            if(config.is_signed != is_signed) { continue; }
            std::vector<u8> expected(static_cast<std::size_t>(count) * 16);
            bc6h::encode_blocks_scalar(halves.data(), count, config.params(), expected.data());
            for(const Encoder& encode : kernels()) {
                std::vector<u8> out(static_cast<std::size_t>(count) * 16);
                encode(halves.data(), count, config.params(), out.data());
                u32 differing = 0;
                u32 first = count;
                for(u32 b = 0; b < count; ++b) {
                    if(!std::equal(out.begin() + (b * 16), out.begin() + (b * 16) + 16, expected.begin() + (b * 16))) {
                        first = differing == 0 ? b : first;
                        ++differing;
                    }
                }
                if(differing != 0) {
                    // The first differing block: its modes and the errors of both blocks as bcdec decodes them.
                    const u8* want = expected.data() + (first * 16);
                    const u8* got = out.data() + (first * 16);
                    const Bc6hParams params = config.params();
                    const f64 want_error = error_of(blocks[first], bcdec_decode(want, is_signed), is_signed, params.weights);
                    const f64 got_error = error_of(blocks[first], bcdec_decode(got, is_signed), is_signed, params.weights);
                    char line[200];
                    std::snprintf(line, sizeof line, "%s, %s: %u blocks differ; first %u: scalar mode code 0x%02x error %.9g, kernel mode code 0x%02x error %.9g",
                        encode.name.c_str(), config.name().c_str(), differing, first, mode_code(want), want_error, mode_code(got), got_error);
                    FAIL_CHECK(line);
                }
            }
        }
    }
}

TEST_CASE("BC6H: a block's bytes do not depend on the other blocks of the call") {
    for(const bool is_signed : {false, true}) {
        const std::vector<Halves> blocks = make_blocks(100, is_signed ? 271u : 270u, is_signed);
        const auto count = static_cast<u32>(blocks.size());
        const std::vector<u16> halves = flatten(blocks);
        std::vector<Halves> reversed(blocks.rbegin(), blocks.rend());
        const std::vector<u16> reversed_halves = flatten(reversed);
        for(const Tier tier : all_tiers) {
            const Bc6hParams params{.is_signed = is_signed, .tier = tier, .weights = {0.6f, 2.1f, 0.3f}};
            std::vector<u8> expected(static_cast<std::size_t>(count) * 16);
            bc6h::encode_blocks_scalar(halves.data(), count, params, expected.data());
            for(const Encoder& encode : kernels()) {
                CAPTURE(encode.name);
                CAPTURE(static_cast<int>(tier));
                CAPTURE(is_signed);
                // Calls of 1 to 17 blocks.
                std::vector<u8> out(static_cast<std::size_t>(count) * 16);
                u32 calls = 0;
                for(u32 b = 0; b < count;) {
                    const u32 n = std::min(count - b, 1 + (calls++ % 17));
                    encode(halves.data() + (static_cast<std::size_t>(b) * 48), n, params, out.data() + (static_cast<std::size_t>(b) * 16));
                    b += n;
                }
                CHECK(out == expected);
                // The blocks in reverse order.
                encode(reversed_halves.data(), count, params, out.data());
                bool same = true;
                for(u32 b = 0; b < count; ++b) { same = same && std::equal(out.begin() + (b * 16), out.begin() + (b * 16) + 16, expected.begin() + ((count - 1 - b) * 16)); }
                CHECK(same);
            }
        }
    }
}

TEST_CASE("BC6H: the special blocks through every kernel") {
    // Flat blocks (exact), and the block whose every Realtime candidate loses its deltas.
    std::vector<Halves> blocks[2];
    for(const bool is_signed : {false, true}) {
        std::vector<int> values = {0, 1, 2, 0x3FF, 0x400, 0x3C00, 0x7BFE, 0x7BFF};
        for(int v = 0; v <= 0x7BFF; v += 397) { values.push_back(v); }
        if(is_signed) {
            const std::size_t n = values.size();
            for(std::size_t i = 0; i < n; ++i) { values.push_back(-values[i]); }
        }
        for(const int v : values) {
            Halves h{};
            for(u32 i = 0; i < 48; ++i) { h[i] = half_of(i % 3 == 0 ? v : (i % 3 == 1 ? v / 2 : 0x7BFF - std::abs(v)), is_signed); }
            blocks[is_signed ? 1 : 0].push_back(h);
        }
    }
    blocks[0].push_back({0x2D2C, 0x2E7C, 0x2690, 0x2DAC, 0x2ED4, 0x2650, 0x2BF8, 0x2CB4, 0x24B0, 0x2D04, 0x2DE4, 0x2730, 0x2E3C, 0x2F3C, 0x25F0, 0x2DB4,
        0x2E4C, 0x2630, 0x2CA4, 0x2D44, 0x2630, 0x2D14, 0x2DDC, 0x2730, 0x2EC4, 0x2F1C, 0x2750, 0x2E24, 0x2E94, 0x2868, 0x2D54, 0x2E1C, 0x2848, 0x2CC4,
        0x2D6C, 0x26D0, 0x2EB4, 0x2EF4, 0x2818, 0x2E8C, 0x2FCC, 0x28A8, 0x2D9C, 0x2E64, 0x28C8, 0x2C4C, 0x2CCC, 0x2610});
    for(const bool is_signed : {false, true}) {
        const std::vector<Halves>& list = blocks[is_signed ? 1 : 0];
        const std::vector<u16> halves = flatten(list);
        const auto count = static_cast<u32>(list.size());
        for(const Tier tier : all_tiers) {
            const Bc6hParams params{.is_signed = is_signed, .tier = tier};
            std::vector<u8> expected(static_cast<std::size_t>(count) * 16);
            bc6h::encode_blocks_scalar(halves.data(), count, params, expected.data());
            for(const Encoder& encode : kernels()) {
                CAPTURE(encode.name);
                CAPTURE(static_cast<int>(tier));
                CAPTURE(is_signed);
                std::vector<u8> out(static_cast<std::size_t>(count) * 16);
                encode(halves.data(), count, params, out.data());
                CHECK(out == expected);
            }
        }
    }
}
