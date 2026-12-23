#include <metrics/deltae.hpp>

#include <numbers>

namespace slopbench {
    namespace {
        constexpr f64 deg = std::numbers::pi / 180.0;

        auto linear_lut() -> const std::array<f64, 256>& {
            static const std::array<f64, 256> lut = [] {
                std::array<f64, 256> t = {};
                for(u32 i = 0; i < 256; ++i) {
                    const f64 c = i / 255.0;
                    t[i] = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
                }
                return t;
            }();
            return lut;
        }

        auto lab_f(f64 t) -> f64 {
            constexpr f64 delta = 6.0 / 29.0;
            return t > delta * delta * delta ? std::cbrt(t) : t / (3.0 * delta * delta) + 4.0 / 29.0;
        }

        // Histogram for percentiles without storing every value.
        struct Histogram {
            static constexpr f64 bin = 0.01;
            static constexpr usize bins = 20000;  // 0 .. 200 (CIEDE2000 stays far below)
            std::vector<u64> counts = std::vector<u64>(bins + 1);
            u64 total = 0;
            f64 largest = 0;

            void add(f64 v) {
                const usize i = v >= bins * bin ? bins : s_cast<usize>(v / bin);
                ++counts[i];
                ++total;
                largest = std::max(largest, v);
            }

            [[nodiscard]] auto percentile(f64 p) const -> f64 {
                const u64 target = std::max<u64>(1, s_cast<u64>(std::ceil(p * s_cast<f64>(total))));
                u64 seen = 0;
                for(usize i = 0; i <= bins; ++i) {
                    seen += counts[i];
                    // The bin's centre, but never above the largest value seen (all zeros give 0).
                    if(seen >= target) { return std::min(largest, (s_cast<f64>(i) + 0.5) * bin); }
                }
                return largest;
            }
        };
    }

    auto srgb_to_lab(u8 r, u8 g, u8 b) -> Lab {
        const auto& lut = linear_lut();
        const f64 R = lut[r];
        const f64 G = lut[g];
        const f64 B = lut[b];
        // Linear sRGB -> XYZ (D65), then normalised by the D65 white point.
        const f64 x = (0.4124564 * R + 0.3575761 * G + 0.1804375 * B) / 0.95047;
        const f64 y = 0.2126729 * R + 0.7151522 * G + 0.0721750 * B;
        const f64 z = (0.0193339 * R + 0.1191920 * G + 0.9503041 * B) / 1.08883;
        const f64 fx = lab_f(x);
        const f64 fy = lab_f(y);
        const f64 fz = lab_f(z);
        return {116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)};
    }

    auto ciede2000(const Lab& lab1, const Lab& lab2) -> f64 {
        const auto [L1, a1, b1] = lab1;
        const auto [L2, a2, b2] = lab2;
        constexpr f64 pow25_7 = 6103515625.0;  // 25^7

        const f64 C1 = std::hypot(a1, b1);
        const f64 C2 = std::hypot(a2, b2);
        const f64 Cbar = 0.5 * (C1 + C2);
        const f64 Cbar7 = std::pow(Cbar, 7.0);
        const f64 G = 0.5 * (1.0 - std::sqrt(Cbar7 / (Cbar7 + pow25_7)));
        const f64 a1p = (1.0 + G) * a1;
        const f64 a2p = (1.0 + G) * a2;
        const f64 C1p = std::hypot(a1p, b1);
        const f64 C2p = std::hypot(a2p, b2);
        const auto hue = [](f64 b, f64 ap) {
            if(b == 0.0 && ap == 0.0) { return 0.0; }
            const f64 h = std::atan2(b, ap) / deg;
            return h < 0.0 ? h + 360.0 : h;
        };
        const f64 h1p = hue(b1, a1p);
        const f64 h2p = hue(b2, a2p);

        const f64 dLp = L2 - L1;
        const f64 dCp = C2p - C1p;
        f64 dhp = 0.0;
        if(C1p * C2p != 0.0) {
            dhp = h2p - h1p;
            if(dhp > 180.0) {
                dhp -= 360.0;
            } else if(dhp < -180.0) {
                dhp += 360.0;
            }
        }
        const f64 dHp = 2.0 * std::sqrt(C1p * C2p) * std::sin(0.5 * dhp * deg);

        const f64 Lbarp = 0.5 * (L1 + L2);
        const f64 Cbarp = 0.5 * (C1p + C2p);
        f64 hbarp = h1p + h2p;
        if(C1p * C2p != 0.0) {
            if(std::abs(h1p - h2p) <= 180.0) {
                hbarp = 0.5 * (h1p + h2p);
            } else if(h1p + h2p < 360.0) {
                hbarp = 0.5 * (h1p + h2p + 360.0);
            } else {
                hbarp = 0.5 * (h1p + h2p - 360.0);
            }
        }
        const f64 T = 1.0 - 0.17 * std::cos((hbarp - 30.0) * deg) + 0.24 * std::cos(2.0 * hbarp * deg) + 0.32 * std::cos((3.0 * hbarp + 6.0) * deg) -
                      0.20 * std::cos((4.0 * hbarp - 63.0) * deg);
        const f64 dtheta = 30.0 * std::exp(-((hbarp - 275.0) / 25.0) * ((hbarp - 275.0) / 25.0));
        const f64 Cbarp7 = std::pow(Cbarp, 7.0);
        const f64 RC = 2.0 * std::sqrt(Cbarp7 / (Cbarp7 + pow25_7));
        const f64 l50 = (Lbarp - 50.0) * (Lbarp - 50.0);
        const f64 SL = 1.0 + 0.015 * l50 / std::sqrt(20.0 + l50);
        const f64 SC = 1.0 + 0.045 * Cbarp;
        const f64 SH = 1.0 + 0.015 * Cbarp * T;
        const f64 RT = -std::sin(2.0 * dtheta * deg) * RC;
        const f64 tL = dLp / SL;
        const f64 tC = dCp / SC;
        const f64 tH = dHp / SH;
        return std::sqrt(std::max(0.0, tL * tL + tC * tC + tH * tH + RT * tC * tH));
    }

    auto delta_e_2000(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height) -> DeltaE {
        Histogram histogram;
        f64 sum = 0;
        for(u32 y = 0; y < height; ++y) {
            const u8* a = reference.at(0, y);
            const u8* b = test.at(0, y);
            for(u32 x = 0; x < width; ++x, a += 4, b += 4) {
                f64 d = 0.0;
                if(a[0] != b[0] || a[1] != b[1] || a[2] != b[2]) { d = ciede2000(srgb_to_lab(a[0], a[1], a[2]), srgb_to_lab(b[0], b[1], b[2])); }
                sum += d;
                histogram.add(d);
            }
        }
        DeltaE result;
        result.mean = sum / (s_cast<f64>(width) * s_cast<f64>(height));
        result.p99 = histogram.percentile(0.99);
        return result;
    }
}
