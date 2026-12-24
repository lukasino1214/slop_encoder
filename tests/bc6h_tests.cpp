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
