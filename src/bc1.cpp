#include "bc1.hpp"

namespace slop::detail {
    namespace {
        struct Color {
            i32 r = 0;
            i32 g = 0;
            i32 b = 0;
        };

        // 5- and 6-bit endpoint fields to 8 bits, exactly as bit replication ((v << 3) | (v >> 2)) does it.
        [[nodiscard]] auto expand5(u32 v) -> i32 { return static_cast<i32>((v * 527 + 23) >> 6); }
        [[nodiscard]] auto expand6(u32 v) -> i32 { return static_cast<i32>((v * 259 + 33) >> 6); }

        // The field value whose expansion is nearest to an 8-bit value.
        [[nodiscard]] auto quantize(i32 value, bool six_bits) -> u32 {
            const i32 max_field = six_bits ? 63 : 31;
            const i32 estimate = clamp_to((value * max_field + 127) / 255, 0, max_field);
            u32 best = static_cast<u32>(estimate);
            i32 best_error = std::numeric_limits<i32>::max();
            for(i32 q = std::max(0, estimate - 1); q <= std::min(max_field, estimate + 1); ++q) {
                const i32 expanded = six_bits ? expand6(static_cast<u32>(q)) : expand5(static_cast<u32>(q));
                const i32 error = std::abs(expanded - value);
                if(error < best_error) {
                    best_error = error;
                    best = static_cast<u32>(q);
                }
            }
            return best;
        }

        [[nodiscard]] auto pack565(const Color& c) -> u16 {
            return static_cast<u16>((quantize(c.r, false) << 11) | (quantize(c.g, true) << 5) | quantize(c.b, false));
        }

        // The four colours a decoder derives from two endpoints. Interpolation follows the reference decoder used
        // to judge quality (bcdec), whose fixed-point rounding matches common hardware.
        [[nodiscard]] auto palette(u16 c0, u16 c1, bool four_colors) -> std::array<Color, 4> {
            const u32 r0 = (c0 >> 11) & 0x1Fu;
            const u32 g0 = (c0 >> 5) & 0x3Fu;
            const u32 b0 = c0 & 0x1Fu;
            const u32 r1 = (c1 >> 11) & 0x1Fu;
            const u32 g1 = (c1 >> 5) & 0x3Fu;
            const u32 b1 = c1 & 0x1Fu;
            std::array<Color, 4> p{};
            p[0] = {expand5(r0), expand6(g0), expand5(b0)};
            p[1] = {expand5(r1), expand6(g1), expand5(b1)};
            if(four_colors) {
                p[2] = {static_cast<i32>(((2 * r0 + r1) * 351 + 61) >> 7), static_cast<i32>(((2 * g0 + g1) * 2763 + 1039) >> 11),
                    static_cast<i32>(((2 * b0 + b1) * 351 + 61) >> 7)};
                p[3] = {static_cast<i32>(((r0 + 2 * r1) * 351 + 61) >> 7), static_cast<i32>(((g0 + 2 * g1) * 2763 + 1039) >> 11),
                    static_cast<i32>(((b0 + 2 * b1) * 351 + 61) >> 7)};
            } else {
                p[2] = {static_cast<i32>(((r0 + r1) * 1053 + 125) >> 8), static_cast<i32>(((g0 + g1) * 4145 + 1019) >> 11),
                    static_cast<i32>(((b0 + b1) * 1053 + 125) >> 8)};
                p[3] = {0, 0, 0};  // transparent black
            }
            return p;
        }

        [[nodiscard]] auto pixel_error(const u8* px, const Color& c, const Weights& w) -> f32 {
            return w.w[0] * square(static_cast<f32>(px[0] - c.r)) + w.w[1] * square(static_cast<f32>(px[1] - c.g)) + w.w[2] * square(static_cast<f32>(px[2] - c.b));
        }

        struct Candidate {
            u16 c0 = 0;
            u16 c1 = 0;
            u32 indices = 0;
            f32 error = std::numeric_limits<f32>::infinity();
        };

        // Picks the nearest of the first `colors` palette entries for every opaque pixel; transparent pixels get
        // index 3.
        auto fit(const BlockRgba8& pixels, u16 c0, u16 c1, bool four_colors, u32 colors, const std::array<bool, 16>& transparent, const Weights& w) -> Candidate {
            const auto p = palette(c0, c1, four_colors);
            Candidate result{.c0 = c0, .c1 = c1};
            result.error = 0;
            for(u32 i = 0; i < 16; ++i) {
                u32 index = 3;
                if(!transparent[i]) {
                    f32 best = std::numeric_limits<f32>::infinity();
                    for(u32 k = 0; k < colors; ++k) {
                        const f32 e = pixel_error(pixels.data() + i * 4, p[k], w);
                        if(e < best) {
                            best = e;
                            index = k;
                        }
                    }
                    result.error += best;
                }
                result.indices |= index << (2 * i);
            }
            return result;
        }

        // 4-colour mode needs c0 > c1 in BC1; equal endpoints decode in 3-colour mode, where only indices 0-2 are safe.
        auto fit_four(const BlockRgba8& pixels, Color hi, Color lo, bool four_color_only, const std::array<bool, 16>& transparent, const Weights& w) -> Candidate {
            u16 c0 = pack565(hi);
            u16 c1 = pack565(lo);
            if(c0 < c1) { std::swap(c0, c1); }
            if(c0 == c1 && !four_color_only) { return fit(pixels, c0, c1, false, 1, transparent, w); }
            return fit(pixels, c0, c1, true, 4, transparent, w);
        }

        // 3-colour mode needs c0 <= c1.
        auto fit_three(const BlockRgba8& pixels, Color a, Color b, const std::array<bool, 16>& transparent, const Weights& w) -> Candidate {
            u16 c0 = pack565(a);
            u16 c1 = pack565(b);
            if(c0 > c1) { std::swap(c0, c1); }
            return fit(pixels, c0, c1, false, 3, transparent, w);
        }
    }

    void encode_color_block(const BlockRgba8& pixels, const Settings& settings, bool four_color_only, u8* out8) {
        std::array<bool, 16> transparent{};
        bool any_transparent = false;
        bool all_transparent = true;
        for(u32 i = 0; i < 16; ++i) {
            transparent[i] = !four_color_only && settings.bc1_alpha_threshold > 0 && pixels[i * 4 + 3] < settings.bc1_alpha_threshold;
            any_transparent = any_transparent || transparent[i];
            all_transparent = all_transparent && transparent[i];
        }
        if(all_transparent) {
            store_u16le(out8, 0);
            store_u16le(out8 + 2, 0);
            store_u32le(out8 + 4, 0xFFFFFFFFu);
            return;
        }

        // Bounding box of the opaque pixels, and their mean.
        std::array<i32, 3> lo = {255, 255, 255};
        std::array<i32, 3> hi = {0, 0, 0};
        std::array<f32, 3> mean = {0, 0, 0};
        u32 count = 0;
        for(u32 i = 0; i < 16; ++i) {
            if(transparent[i]) { continue; }
            for(u32 c = 0; c < 3; ++c) {
                const i32 v = pixels[i * 4 + c];
                lo[c] = std::min(lo[c], v);
                hi[c] = std::max(hi[c], v);
                mean[c] += static_cast<f32>(v);
            }
            ++count;
        }
        for(f32& m : mean) { m /= static_cast<f32>(count); }

        // Fast and above: put each endpoint on the diagonal the colours actually run along. The box's corners (lo, hi)
        // assume every channel rises together; a channel that falls while the widest channel rises is swapped.
        if(settings.tier >= Tier::Fast) {
            u32 reference = 0;
            for(u32 c = 1; c < 3; ++c) {
                if(hi[c] - lo[c] > hi[reference] - lo[reference]) { reference = c; }
            }
            for(u32 c = 0; c < 3; ++c) {
                if(c == reference) { continue; }
                f32 covariance = 0;
                for(u32 i = 0; i < 16; ++i) {
                    if(transparent[i]) { continue; }
                    covariance += (static_cast<f32>(pixels[i * 4 + c]) - mean[c]) * (static_cast<f32>(pixels[i * 4 + reference]) - mean[reference]);
                }
                if(covariance < 0) { std::swap(lo[c], hi[c]); }
            }
        }

        const Color box_hi{hi[0], hi[1], hi[2]};
        const Color box_lo{lo[0], lo[1], lo[2]};
        Candidate best;
        if(!any_transparent) {
            Color a = box_hi;
            Color b = box_lo;
            if(settings.tier >= Tier::Fast) {
                // Inset by 1/16 of the range (van Waveren, "Real-Time DXT Compression"): the interpolated colours
                // then cover the box better than its extreme corners do.
                const auto inset = [](i32& h, i32& l) {
                    const i32 d = (h - l) / 16;
                    h -= d;
                    l += d;
                };
                inset(a.r, b.r);
                inset(a.g, b.g);
                inset(a.b, b.b);
            }
            best = fit_four(pixels, a, b, four_color_only, transparent, settings.weights);
        }
        const bool try_three = !four_color_only && (any_transparent || (settings.tier >= Tier::Fast && settings.bc1_allow_three_color));
        if(try_three) {
            const Candidate three = fit_three(pixels, box_hi, box_lo, transparent, settings.weights);
            if(three.error < best.error) { best = three; }
        }
        store_u16le(out8, best.c0);
        store_u16le(out8 + 2, best.c1);
        store_u32le(out8 + 4, best.indices);
    }
}
