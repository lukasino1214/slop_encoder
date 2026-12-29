// Tests of the BC6H encoder's internals (src/bc6h.hpp) against bcdec: in all 14 modes, UF16 and SF16, the writer and
// the encoder's decoder model agree with bcdec bit for bit, and the error the encoder judged a block by is the error of
// bcdec's decode of the bytes it wrote, at every tier.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "bc6h.hpp"
#include "bc6h_tables.hpp"
#include "hdr_blocks.hpp"

#include <bcdec.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {
    using namespace slop_test;
    using namespace slop_test::hdr;
    using f64 = double;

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
            for(const Quality tier : all_qualities) {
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
        for(const Quality tier : all_qualities) {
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
    constexpr Halves h = swap_block;
    for(const Quality tier : all_qualities) {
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
        for(const Quality tier : all_qualities) {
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
                const u64 h = hash_of(out);
                const std::string name = config.name();
                char line[96];
                std::snprintf(line, sizeof line, "        {\"%s\", 0x%016llxull},\n", name.c_str(), static_cast<unsigned long long>(h));
                const hdr::Golden* found = golden_hash(name);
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
        for(const Quality tier : all_qualities) {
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
    blocks[0].push_back(swap_block);
    for(const bool is_signed : {false, true}) {
        const std::vector<Halves>& list = blocks[is_signed ? 1 : 0];
        const std::vector<u16> halves = flatten(list);
        const auto count = static_cast<u32>(list.size());
        for(const Quality tier : all_qualities) {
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
