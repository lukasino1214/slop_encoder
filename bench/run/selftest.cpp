#include <run/selftest.hpp>

#include <bc/bcdec_reference.hpp>
#include <bc/dds.hpp>
#include <bc/decode.hpp>
#include <encoders/registry.hpp>
#include <image/image.hpp>
#include <metrics/blocks.hpp>
#include <metrics/deltae.hpp>
#include <metrics/flip.hpp>
#include <metrics/hdr.hpp>
#include <metrics/normal.hpp>
#include <metrics/psnr.hpp>
#include <metrics/ssim.hpp>
#include <platform/platform.hpp>

#include <atomic>
#include <thread>

namespace slopbench {
    namespace {
        struct Checker {
            u32 passed = 0;
            u32 failed = 0;

            void check(bool ok, std::string_view what, std::string_view detail = {}) {
                if(ok) {
                    ++passed;
                    fmt::println("  ok    {}{}{}", what, detail.empty() ? "" : "  ", detail);
                } else {
                    ++failed;
                    fmt::println("  FAIL  {}{}{}", what, detail.empty() ? "" : "  ", detail);
                }
            }
        };

        // Little-endian bit writer for hand-built blocks.
        struct BitWriter {
            std::array<u8, 16> bytes = {};
            u32 position = 0;

            void put(u32 value, u32 bits) {
                for(u32 i = 0; i < bits; ++i, ++position) {
                    if(((value >> i) & 1u) != 0) { bytes[position / 8] |= s_cast<u8>(1u << (position % 8)); }
                }
            }
        };

        // Deterministic test image: smooth gradients plus mild noise, with an alpha ramp.
        auto synthetic_image(u32 width, u32 height) -> ImageRgba8 {
            ImageRgba8 image{width, height};
            u32 state = 12345;
            const auto noise = [&state]() {
                state = state * 1664525u + 1013904223u;
                return s_cast<i32>((state >> 24) % 9) - 4;
            };
            for(u32 y = 0; y < height; ++y) {
                for(u32 x = 0; x < width; ++x) {
                    u8* p = image.at(x, y);
                    p[0] = s_cast<u8>(std::clamp(s_cast<i32>(x * 255 / std::max(1u, width - 1)) + noise(), 0, 255));
                    p[1] = s_cast<u8>(std::clamp(s_cast<i32>(y * 255 / std::max(1u, height - 1)) + noise(), 0, 255));
                    p[2] = s_cast<u8>(std::clamp(128 + noise() * 4, 0, 255));
                    p[3] = s_cast<u8>((x + y) * 255 / std::max(1u, width + height - 2));
                }
            }
            return image;
        }

        // Flat normal map tilted a little per pixel; stored as unorm8 XYZ.
        auto synthetic_normals(u32 width, u32 height) -> ImageRgba8 {
            ImageRgba8 image{width, height};
            for(u32 y = 0; y < height; ++y) {
                for(u32 x = 0; x < width; ++x) {
                    const f64 nx = 0.4 * std::sin(x * 0.3);
                    const f64 ny = 0.4 * std::cos(y * 0.2);
                    const f64 nz = std::sqrt(1.0 - nx * nx - ny * ny);
                    u8* p = image.at(x, y);
                    p[0] = s_cast<u8>(std::lround((nx * 0.5 + 0.5) * 255.0));
                    p[1] = s_cast<u8>(std::lround((ny * 0.5 + 0.5) * 255.0));
                    p[2] = s_cast<u8>(std::lround((nz * 0.5 + 0.5) * 255.0));
                    p[3] = 255;
                }
            }
            return image;
        }

        void check_metrics(Checker& c) {
            fmt::println("metrics");
            c.check(std::isinf(psnr_from_mse(0.0)), "PSNR of zero error is infinite");

            ImageRgba8 a = synthetic_image(32, 32);
            const LdrError same = compare_ldr(a, a, 32, 32, Channels::RGBA, true);
            c.check(std::isinf(same.psnr) && std::isinf(same.channel_psnr[3]), "identical images: PSNR = inf");
            c.check(std::abs(ssim(a, a, 32, 32, Channels::RGB) - 1.0) < 1e-9, "identical images: SSIM = 1");

            ImageRgba8 b = a;
            for(usize i = 0; i < b.data.size(); i += 4) {
                for(usize ch = 0; ch < 3; ++ch) { b.data[i + ch] = s_cast<u8>(std::min(255, a.data[i + ch] + 4)); }
            }
            // Keep the check exact: only pixels with room for +4 change by 4, so compare against a clean ramp.
            ImageRgba8 flat{16, 16};
            ImageRgba8 offset{16, 16};
            for(usize i = 0; i < flat.data.size(); i += 4) {
                for(usize ch = 0; ch < 3; ++ch) {
                    flat.data[i + ch] = 100;
                    offset.data[i + ch] = 104;
                }
                flat.data[i + 3] = 255;
                offset.data[i + 3] = 255;
            }
            const LdrError shifted = compare_ldr(flat, offset, 16, 16, Channels::RGB, false);
            const f64 expected = 10.0 * std::log10(255.0 * 255.0 / 16.0);
            c.check(std::abs(shifted.psnr - expected) < 1e-9 && std::abs(shifted.rmse - 4.0) < 1e-12, "constant offset of 4: PSNR = 36.09 dB, RMSE = 4",
                fmt::format("got {:.4f} dB", shifted.psnr));
            c.check(std::isnan(shifted.channel_psnr[3]), "alpha not measured for an RGB format");

            const LdrError r_only = compare_ldr(flat, offset, 16, 16, Channels::R, false);
            c.check(std::isnan(r_only.channel_psnr[1]) && std::abs(r_only.psnr - expected) < 1e-9, "BC4 measures R only");
            c.check(ssim(a, b, 32, 32, Channels::RGB) < 1.0, "SSIM drops for a changed image");

            const ImageRgba8 normals = synthetic_normals(16, 16);
            const AngularError angle = angular_error(normals, normals, 16, 16, BcFormat::BC1);
            c.check(angle.max < 1e-6, "identical normals: angular error = 0");
            ImageRgba8 tilted = normals;
            for(usize i = 0; i < tilted.data.size(); i += 4) {
                // Flat Z-up reference vs a normal tilted by 45 degrees in X: (0.707, 0, 0.707).
                tilted.data[i] = s_cast<u8>(std::lround((std::sqrt(0.5) * 0.5 + 0.5) * 255.0));
                tilted.data[i + 1] = 128;
                tilted.data[i + 2] = s_cast<u8>(std::lround((std::sqrt(0.5) * 0.5 + 0.5) * 255.0));
            }
            ImageRgba8 up = normals;
            for(usize i = 0; i < up.data.size(); i += 4) {
                up.data[i] = 128;
                up.data[i + 1] = 128;
                up.data[i + 2] = 255;
            }
            const AngularError tilt = angular_error(up, tilted, 16, 16, BcFormat::BC1);
            c.check(std::abs(tilt.mean - 45.0) < 0.5, "45 degree tilt measures about 45 degrees", fmt::format("got {:.3f}", tilt.mean));

            ImageRgbaF32 hdr{8, 8};
            for(usize i = 0; i < hdr.data.size(); ++i) { hdr.data[i] = s_cast<f32>(i % 7) * 0.75f; }
            const HdrError hdr_same = compare_hdr(hdr, hdr, 8, 8);
            c.check(std::isinf(hdr_same.mpsnr) && hdr_same.rmse == 0.0, "identical HDR images: mPSNR = inf");

            const std::array<f32, 6> halves = {0.0f, 1.0f, 0.5f, 65504.0f, 6.103515625e-05f, 5.9604644775390625e-08f};
            bool exact = true;
            for(const f32 v : halves) { exact = exact && half_to_float(float_to_half(v)) == v; }
            c.check(exact, "half floats round-trip exactly (normal, max, smallest normal, smallest subnormal)");
            c.check(float_to_half(1.0f + 1.0f / 4096.0f) == 0x3c00 && float_to_half(70000.0f) == 0x7c00, "half rounding: ties to even, overflow to inf");
        }

        void check_new_metrics(Checker& c) {
            fmt::println("MS-SSIM, worst blocks, FLIP, CIEDE2000");
            const ImageRgba8 a = synthetic_image(96, 80);
            const MultiScaleSsim same = ssim_multiscale(a, a, 96, 80, Channels::RGB);
            c.check(std::abs(same.msssim - 1.0) < 1e-9 && std::abs(same.ssim - 1.0) < 1e-9, "identical images: MS-SSIM = 1",
                fmt::format("{} scales", same.scales));
            c.check(same.scales == 3, "96x80 fits 3 scales (coarsest 24x20 >= 11)", fmt::format("got {}", same.scales));
            ImageRgba8 b = a;
            for(usize i = 0; i < b.data.size(); i += 4) {
                for(usize ch = 0; ch < 3; ++ch) { b.data[i + ch] = s_cast<u8>(std::min(255, a.data[i + ch] + ((i / 4) % 3 == 0 ? 12 : 0))); }
            }
            const MultiScaleSsim changed = ssim_multiscale(a, b, 96, 80, Channels::RGB);
            c.check(changed.msssim < 1.0 && changed.msssim > 0.0, "MS-SSIM drops for a changed image", fmt::format("{:.6f}", changed.msssim));
            c.check(changed.ssim == ssim(a, b, 96, 80, Channels::RGB), "ssim_multiscale's SSIM equals ssim()");
            const ImageRgba8 big = synthetic_image(400, 360);
            c.check(ssim_multiscale(big, big, 400, 360, Channels::RG).scales == 5, "400x360 uses all 5 scales");

            // Worst blocks: one 4x4 block offset by 16, the rest by 1.
            ImageRgba8 flat{16, 12};
            ImageRgba8 bumped{16, 12};
            for(u32 y = 0; y < 12; ++y) {
                for(u32 x = 0; x < 16; ++x) {
                    const bool bad = x >= 4 && x < 8 && y >= 8;
                    for(u32 ch = 0; ch < 3; ++ch) {
                        flat.at(x, y)[ch] = 100;
                        bumped.at(x, y)[ch] = s_cast<u8>(bad ? 116 : 101);
                    }
                    flat.at(x, y)[3] = 255;
                    bumped.at(x, y)[3] = 255;
                }
            }
            const BlockError worst = block_error_ldr(flat, bumped, 16, 12, Channels::RGB, 30.0);
            const f64 bad_psnr = 10.0 * std::log10(255.0 * 255.0 / 256.0);
            c.check(std::abs(worst.psnr_min - bad_psnr) < 1e-9 && std::abs(worst.psnr_p1 - bad_psnr) < 1e-9, "worst block: offset 16 -> 24.05 dB (min and p1)",
                fmt::format("min {:.4f}, p1 {:.4f}", worst.psnr_min, worst.psnr_p1));
            c.check(std::abs(worst.bad_share - 1.0 / 12.0) < 1e-12, "1 of 12 blocks below 30 dB", fmt::format("{:.4f}", worst.bad_share));
            const BlockError edge = block_error_ldr(flat, bumped, 6, 9, Channels::RGB, 30.0);
            c.check(std::abs(edge.bad_share - 1.0 / 6.0) < 1e-12, "6x9 crop: 2x3 blocks, the partial edge block still counts", fmt::format("{:.4f}", edge.bad_share));
            const BlockError none = block_error_ldr(flat, flat, 16, 12, Channels::RGB, 30.0);
            c.check(std::isinf(none.psnr_min) && none.bad_share == 0.0, "identical images: every block lossless");
            ImageRgbaF32 hdr{8, 8};
            for(usize i = 0; i < hdr.data.size(); ++i) { hdr.data[i] = 0.1f + s_cast<f32>(i % 5) * 0.5f; }
            const BlockError hdr_same = block_error_hdr(hdr, hdr, 8, 8, 30.0);
            c.check(std::isinf(hdr_same.psnr_min) && hdr_same.bad_share == 0.0, "identical HDR images: every block lossless");

            // FLIP: zero for identical images, grows with the difference, error map has the image size.
            ImageRgba8 map;
            const FlipError flip_same = flip_ldr(big, big, 400, 360, 0.0f, &map);
            c.check(flip_same.mean == 0.0 && flip_same.p99 == 0.0, "identical images: FLIP = 0", fmt::format("mean {}", flip_same.mean));
            c.check(map.width == 400 && map.height == 360, "FLIP error map has the image size");
            ImageRgba8 noisy = big;
            ImageRgba8 noisier = big;
            u32 state = 99;
            for(usize i = 0; i < noisy.data.size(); i += 4) {
                for(usize ch = 0; ch < 3; ++ch) {
                    state = state * 1664525u + 1013904223u;
                    const i32 n = s_cast<i32>((state >> 24) % 9) - 4;
                    noisy.data[i + ch] = s_cast<u8>(std::clamp(big.data[i + ch] + n, 0, 255));
                    noisier.data[i + ch] = s_cast<u8>(std::clamp(big.data[i + ch] + n * 6, 0, 255));
                }
            }
            const FlipError flip_small = flip_ldr(big, noisy, 400, 360, 0.0f);
            const FlipError flip_large = flip_ldr(big, noisier, 400, 360, 0.0f);
            c.check(flip_small.mean > 0.0 && flip_large.mean > flip_small.mean && flip_large.p99 >= flip_large.mean, "FLIP grows with the error",
                fmt::format("{:.5f} -> {:.5f}", flip_small.mean, flip_large.mean));
            // Tiling must not change the result: a 600x40 strip spans two tiles across x.
            const ImageRgba8 strip = synthetic_image(600, 40);
            ImageRgba8 strip_noisy = strip;
            for(usize i = 0; i < strip_noisy.data.size(); i += 4) { strip_noisy.data[i] = s_cast<u8>(255 - strip.data[i] / 2); }
            const FlipError tiled = flip_ldr(strip, strip_noisy, 600, 40, 0.0f);
            const FlipError half_left = flip_ldr(strip, strip_noisy, 300, 40, 0.0f);
            c.check(std::isfinite(tiled.mean) && tiled.mean > 0.0 && std::isfinite(half_left.mean), "FLIP evaluates across tile seams",
                fmt::format("{:.5f}", tiled.mean));
            ImageRgbaF32 sky{64, 64};
            for(u32 y = 0; y < 64; ++y) {
                for(u32 x = 0; x < 64; ++x) {
                    f32* p = sky.at(x, y);
                    p[0] = 0.05f + s_cast<f32>(x) * 0.01f;
                    p[1] = 0.1f + s_cast<f32>(y) * 0.02f;
                    p[2] = (x == 32 && y == 32) ? 400.0f : 0.5f;
                    p[3] = 1.0f;
                }
            }
            const FlipError hdr_flip = flip_hdr(sky, sky, 64, 64, 0.0f);
            ImageRgbaF32 sky_off = sky;
            for(usize i = 0; i < sky_off.data.size(); i += 4) { sky_off.data[i + 1] *= 1.3f; }
            const FlipError hdr_flip_off = flip_hdr(sky, sky_off, 64, 64, 0.0f);
            c.check(hdr_flip.mean == 0.0 && hdr_flip_off.mean > 0.0, "HDR-FLIP: 0 for identical images, > 0 for a colour shift",
                fmt::format("{:.5f}", hdr_flip_off.mean));

            // CIEDE2000 against Sharma, Wu and Dalal (2005), table 1.
            struct Pair {
                Lab a;
                Lab b;
                f64 de;
            };
            constexpr std::array pairs = {
                Pair{{50.0, 2.6772, -79.7751}, {50.0, 0.0, -82.7485}, 2.0425},
                Pair{{50.0, 3.1571, -77.2803}, {50.0, 0.0, -82.7485}, 2.8615},
                Pair{{50.0, 2.8361, -74.0200}, {50.0, 0.0, -82.7485}, 3.4412},
                Pair{{50.0, 0.0, 0.0}, {50.0, -1.0, 2.0}, 2.3669},
                Pair{{50.0, 2.5, 0.0}, {73.0, 25.0, -18.0}, 27.1492},
                Pair{{50.0, 2.5, 0.0}, {61.0, -5.0, 29.0}, 22.8977},
                Pair{{60.2574, -34.0099, 36.2677}, {60.4626, -34.1751, 39.4387}, 1.2644},
                Pair{{2.0776, 0.0795, -1.1350}, {0.9033, -0.0636, -0.5514}, 0.9082},
            };
            f64 worst_diff = 0;
            for(const Pair& pair : pairs) {
                worst_diff = std::max(worst_diff, std::abs(ciede2000(pair.a, pair.b) - pair.de));
                worst_diff = std::max(worst_diff, std::abs(ciede2000(pair.b, pair.a) - pair.de));
            }
            c.check(worst_diff < 1e-4, "CIEDE2000 matches Sharma et al. 2005 (8 pairs, both orders)", fmt::format("worst difference {:.2e}", worst_diff));
            const Lab white = srgb_to_lab(255, 255, 255);
            const Lab black = srgb_to_lab(0, 0, 0);
            c.check(std::abs(white[0] - 100.0) < 1e-3 && std::abs(white[1]) < 1e-3 && std::abs(white[2]) < 1e-3 && std::abs(black[0]) < 1e-9,
                "sRGB white -> L*a*b* (100, 0, 0), black -> L* 0", fmt::format("white ({:.4f}, {:.4f}, {:.4f})", white[0], white[1], white[2]));
            const DeltaE de_same = delta_e_2000(a, a, 96, 80);
            const DeltaE de_changed = delta_e_2000(a, b, 96, 80);
            c.check(de_same.mean == 0.0 && de_same.p99 == 0.0, "identical images: CIEDE2000 = 0");
            c.check(de_changed.mean > 0.0 && de_changed.p99 >= de_changed.mean, "CIEDE2000 grows for a changed image",
                fmt::format("mean {:.4f}, p99 {:.4f}", de_changed.mean, de_changed.p99));
        }

        void check_padding(Checker& c) {
            fmt::println("padding and block counts");
            const ImageRgba8 odd = synthetic_image(13, 7);
            const ImageRgba8 padded = pad_to_4(odd);
            c.check(padded.width == 16 && padded.height == 8, "13x7 pads to 16x8");
            c.check(std::memcmp(padded.at(15, 7), odd.at(12, 6), 4) == 0 && std::memcmp(padded.at(14, 2), odd.at(12, 2), 4) == 0, "padding repeats the edge");
            c.check(compressed_size(BcFormat::BC1, 13, 7) == 8 * 8 && compressed_size(BcFormat::BC7, 13, 7) == 8 * 16, "13x7 needs 4x2 blocks");
        }

        void check_slop(Checker& c) {
            fmt::println("slop encoder -> bcdec round trip");
            Encoder* slop = find_encoder("slop");
            if(slop == nullptr) {
                c.check(false, "slop encoder is registered");
                return;
            }
            const u32 w = 61;  // not a multiple of 4: exercises padding and cropping in the metrics
            const u32 h = 45;
            const ImageRgba8 image = synthetic_image(w, h);
            const ImageRgba8 padded = pad_to_4(image);

            struct Case {
                BcFormat format;
                f64 min_psnr;
                f64 min_alpha_psnr;
            };
            // Thresholds sit a few dB below what the simple first-step encoders reach on this image.
            constexpr std::array cases = {
                Case{BcFormat::BC1, 30.0, 0.0},
                Case{BcFormat::BC2, 30.0, 30.0},
                Case{BcFormat::BC3, 30.0, 38.0},
                Case{BcFormat::BC4, 38.0, 0.0},
                Case{BcFormat::BC5, 38.0, 0.0},
                Case{BcFormat::BC7, 32.0, 32.0},
            };
            for(const auto& tc : cases) {
                for(const std::string_view preset : slop->presets(tc.format)) {
                    const EncodeInput input{
                        .format = tc.format,
                        .surface = SurfaceRgba8{.pixels = padded.data.data(), .width = padded.width, .height = padded.height, .row_pitch = padded.row_pitch_bytes()},
                        .srgb = false,
                        .has_alpha = has_alpha(padded),  // as a run sets it (its alpha is measured below)
                    };
                    std::vector<u8> blocks(compressed_size(tc.format, padded.width, padded.height));
                    auto encoded = slop->encode(input, preset, blocks);
                    const FormatInfo& info = format_info(tc.format);
                    if(!encoded) {
                        c.check(false, fmt::format("{} {} encodes", info.name, preset), encoded.error());
                        continue;
                    }
                    std::vector<u8> again(blocks.size());
                    (void)slop->encode(input, preset, again);
                    const ImageRgba8 decoded = decode_ldr(tc.format, blocks, padded.width, padded.height);
                    const LdrError error = compare_ldr(padded, decoded, w, h, info.channels, true);
                    bool ok = error.psnr >= tc.min_psnr && blocks == again;
                    std::string detail = fmt::format("PSNR {:.2f} dB", error.psnr);
                    if(tc.min_alpha_psnr > 0.0) {
                        ok = ok && error.channel_psnr[3] >= tc.min_alpha_psnr;
                        detail += fmt::format(", alpha {:.2f} dB", error.channel_psnr[3]);
                    }
                    c.check(ok, fmt::format("{} slop:{} >= {:.0f} dB, deterministic", info.name, preset, tc.min_psnr), detail);
                }
            }

            // Each slower tier must not be worse than the faster one before it. Neither the BC1-BC3 colour encoder nor the
            // BC4/BC5 channel encoder ever raises a block's error from one tier to the next.
            for(const BcFormat format : {BcFormat::BC1, BcFormat::BC3, BcFormat::BC4, BcFormat::BC5}) {
                const FormatInfo& info = format_info(format);
                const EncodeInput input{
                    .format = format,
                    .surface = SurfaceRgba8{.pixels = padded.data.data(), .width = padded.width, .height = padded.height, .row_pitch = padded.row_pitch_bytes()},
                    .srgb = false,
                };
                const std::span<const std::string_view> presets = slop->presets(format);
                std::vector<f64> psnr;
                for(const std::string_view preset : presets) {
                    std::vector<u8> blocks(compressed_size(format, padded.width, padded.height));
                    (void)slop->encode(input, preset, blocks);
                    psnr.push_back(compare_ldr(padded, decode_ldr(format, blocks, padded.width, padded.height), w, h, info.channels, true).psnr);
                }
                for(usize i = 1; i < presets.size(); ++i) {
                    c.check(psnr[i] >= psnr[i - 1] - 0.05, fmt::format("{} slop:{} is not worse than {}", info.name, presets[i], presets[i - 1]),
                        fmt::format("{:.2f} -> {:.2f} dB", psnr[i - 1], psnr[i]));
                }
            }

            // A solid colour that 565 represents exactly must come back exactly.
            ImageRgba8 solid{8, 8};
            for(usize i = 0; i < solid.data.size(); i += 4) {
                solid.data[i] = 0xff;
                solid.data[i + 1] = 0x82;  // 6-bit 32 -> (32 << 2) | (32 >> 4) = 130
                solid.data[i + 2] = 0x00;
                solid.data[i + 3] = 255;
            }
            const EncodeInput solid_input{
                .format = BcFormat::BC1,
                .surface = SurfaceRgba8{.pixels = solid.data.data(), .width = 8, .height = 8, .row_pitch = solid.row_pitch_bytes()},
                .srgb = false,
            };
            for(const std::string_view preset : {"realtime", "fast"}) {
                std::vector<u8> solid_blocks(compressed_size(BcFormat::BC1, 8, 8));
                (void)slop->encode(solid_input, preset, solid_blocks);
                const LdrError solid_error = compare_ldr(solid, decode_ldr(BcFormat::BC1, solid_blocks, 8, 8), 8, 8, Channels::RGB, false);
                c.check(std::isinf(solid_error.psnr), fmt::format("BC1 slop:{} solid 565 colour is lossless", preset));
            }

            // Normal map through BC5: Z rebuilt from XY.
            const ImageRgba8 normals = synthetic_normals(32, 32);
            const EncodeInput normal_input{
                .format = BcFormat::BC5,
                .surface = SurfaceRgba8{.pixels = normals.data.data(), .width = 32, .height = 32, .row_pitch = normals.row_pitch_bytes()},
                .srgb = false,
            };
            std::vector<u8> normal_blocks(compressed_size(BcFormat::BC5, 32, 32));
            (void)slop->encode(normal_input, "realtime", normal_blocks);
            const AngularError angle = angular_error(normals, decode_ldr(BcFormat::BC5, normal_blocks, 32, 32), 32, 32, BcFormat::BC5);
            c.check(angle.mean < 1.5, "BC5 normal map: mean angular error < 1.5 degrees", fmt::format("{:.3f} mean, {:.3f} max", angle.mean, angle.max));

            bool all = true;
            for(const BcFormat format : all_formats) { all = all && slop->supports(format); }
            c.check(all, "slop claims every format");
        }

        // Smooth HDR test image: exponential ramps spanning about 8 stops, plus a little noise, stored as halves.
        auto synthetic_hdr(u32 width, u32 height) -> ImageRgbaF32 {
            ImageRgbaF32 image{width, height};
            u32 state = 777;
            for(u32 y = 0; y < height; ++y) {
                for(u32 x = 0; x < width; ++x) {
                    state = state * 1664525u + 1013904223u;
                    const f32 noise = 1.0f + (s_cast<f32>((state >> 24) % 9) - 4.0f) * 0.004f;
                    f32* p = image.at(x, y);
                    p[0] = std::exp2((s_cast<f32>(x) / s_cast<f32>(width) * 8.0f) - 3.0f) * noise;
                    p[1] = std::exp2((s_cast<f32>(y) / s_cast<f32>(height) * 6.0f) - 2.0f) * noise;
                    p[2] = 0.25f + (0.5f * std::sin(s_cast<f32>(x + y) * 0.1f) + 0.5f) * noise;
                    p[3] = 1.0f;
                }
            }
            return image;
        }

        // Two-level BC6H blocks that alternate along each row: one kind is bright in rows 2-3, the next is bright only
        // in row 1. With the anchor pixel's index low, rows 2-3 need high indices in one block and low ones in its
        // neighbour, so a writer that leaks one block's index bits into the next (CVTT's did: an uninitialised word
        // kept the previous block's pixels 8-15) turns dark pixels 8x too bright. Any correct encoder is near-exact.
        auto index_stress_hdr() -> ImageRgbaF32 {
            ImageRgbaF32 image{32, 16};
            for(u32 y = 0; y < image.height; ++y) {
                for(u32 x = 0; x < image.width; ++x) {
                    const bool first_kind = ((x / 4) + (y / 4)) % 2 == 0;
                    const u32 row = y % 4;
                    const bool bright = first_kind ? row >= 2 : row == 1;
                    const f32 level = (bright ? 8.0f : 1.0f) * (1.0f + (0.02f * s_cast<f32>(x % 4)));
                    f32* p = image.at(x, y);
                    p[0] = level;
                    p[1] = level * 0.75f;
                    p[2] = level * 0.5f;
                    p[3] = 1.0f;
                }
            }
            return image;
        }

        // Largest |log2(decoded / source)| over the RGB channels of the top-left width x height pixels.
        auto worst_log2_ratio(const ImageRgbaF32& source, const ImageRgbaF32& decoded, u32 width, u32 height) -> f64 {
            f64 worst = 0;
            for(u32 y = 0; y < height; ++y) {
                for(u32 x = 0; x < width; ++x) {
                    for(u32 ch = 0; ch < 3; ++ch) {
                        const f64 d = std::max(f64{decoded.at(x, y)[ch]}, 1e-6);
                        worst = std::max(worst, std::abs(std::log2(d) - std::log2(f64{source.at(x, y)[ch]})));
                    }
                }
            }
            return worst;
        }

        // Every registered encoder, every format it supports, at its fastest preset: it must encode the synthetic
        // image deterministically, reach a loose quality floor through the reference decoder, and stay on one thread.
        void check_all_encoders(Checker& c) {
            fmt::println("every encoder: fastest preset -> bcdec round trip, determinism, one thread");
            // Pinned like `slopbench run` (default --core 2), so the thread check sees what a benchmark run sees.
            if(const auto problems = platform::pin_benchmark_thread(2 % platform::logical_core_count()); !problems.empty()) {
                fmt::println("  note: {}", problems);
            }
            const u32 w = 61;
            const u32 h = 45;
            const ImageRgba8 ldr = pad_to_4(synthetic_image(w, h));
            ImageRgbaF32 hdr = pad_to_4(synthetic_hdr(w, h));
            const ImageRgbaF16 hdr_half = to_half(hdr);
            for(usize i = 0; i < hdr.data.size(); ++i) { hdr.data[i] = half_to_float(hdr_half.data[i]); }
            // Larger copies for the thread check, so it measures more than timer noise.
            const ImageRgba8 big_ldr = synthetic_image(128, 128);
            const ImageRgbaF16 big_hdr = to_half(synthetic_hdr(128, 128));
            ImageRgbaF32 stress = index_stress_hdr();
            const ImageRgbaF16 stress_half = to_half(stress);
            for(usize i = 0; i < stress.data.size(); ++i) { stress.data[i] = half_to_float(stress_half.data[i]); }

            const auto make = [](BcFormat format, const ImageRgba8& l, const ImageRgbaF16& f, bool perceptual) {
                EncodeInput input{.format = format, .surface = SurfaceRgba8{}, .srgb = perceptual, .has_alpha = true, .perceptual = perceptual};
                if(format == BcFormat::BC6H) {
                    input.surface = SurfaceRgbaF16{.pixels = f.data.data(), .width = f.width, .height = f.height, .row_pitch = f.row_pitch_bytes()};
                } else {
                    input.surface = SurfaceRgba8{.pixels = l.data.data(), .width = l.width, .height = l.height, .row_pitch = l.row_pitch_bytes()};
                }
                return input;
            };

            for(Encoder* encoder : all_encoders()) {
                for(const BcFormat format : all_formats) {
                    if(!encoder->supports(format)) { continue; }
                    const auto presets = encoder->presets(format);
                    const FormatInfo& info = format_info(format);
                    if(presets.empty()) {
                        c.check(false, fmt::format("{} {} has presets", encoder->name(), info.name));
                        continue;
                    }
                    const std::string_view preset = presets.front();
                    // Floors sit well below what any real encoder reaches on these images.
                    f64 floor = 30.0;
                    switch(format) {
                    case BcFormat::BC1: floor = 30.0; break;
                    case BcFormat::BC2: floor = 30.0; break;
                    case BcFormat::BC3: floor = 30.0; break;
                    case BcFormat::BC4: floor = 38.0; break;
                    case BcFormat::BC5: floor = 38.0; break;
                    case BcFormat::BC6H: floor = 25.0; break;
                    case BcFormat::BC7: floor = 32.0; break;
                    }

                    std::vector<bool> weightings = {false};
                    if(encoder->supports_perceptual(format)) { weightings.push_back(true); }
                    for(const bool perceptual : weightings) {
                        const std::string label = fmt::format("{} {}:{}{}", info.name, encoder->name(), preset, perceptual ? "+p" : "");
                        encoder->prepare(format, preset);
                        const EncodeInput input = make(format, ldr, hdr_half, perceptual);
                        std::vector<u8> blocks(compressed_size(format, ldr.width, ldr.height), 0xcd);
                        auto encoded = encoder->encode(input, preset, blocks);
                        if(!encoded) {
                            c.check(false, label + " encodes", encoded.error());
                            continue;
                        }
                        std::vector<u8> again(blocks.size(), 0x5a);
                        (void)encoder->encode(input, preset, again);

                        f64 quality = 0;
                        std::string detail;
                        bool ok = blocks == again;
                        if(info.hdr) {
                            const ImageRgbaF32 decoded = decode_bc6h(blocks, ldr.width, ldr.height);
                            quality = compare_hdr(hdr, decoded, w, h).mpsnr;
                            // mPSNR alone missed CVTT's index-packing bug, so no pixel may be off by 2x either, on
                            // the smooth image (all values >= 0.125) or on the index stress image.
                            std::vector<u8> stress_blocks(compressed_size(format, stress.width, stress.height));
                            const auto stress_encoded = encoder->encode(make(format, ldr, stress_half, false), preset, stress_blocks);
                            const f64 worst = worst_log2_ratio(hdr, decoded, w, h);
                            const f64 worst_stress = stress_encoded ? worst_log2_ratio(stress, decode_bc6h(stress_blocks, stress.width, stress.height), stress.width, stress.height) : 99.0;
                            ok = ok && worst <= 1.0 && worst_stress <= 1.0;
                            detail = fmt::format("mPSNR {:.2f} dB, worst pixel {:.2f}x, index stress {:.2f}x", quality, std::exp2(worst), std::exp2(worst_stress));
                        } else {
                            const LdrError error = compare_ldr(ldr, decode_ldr(format, blocks, ldr.width, ldr.height), w, h, info.channels, true);
                            quality = error.psnr;
                            detail = fmt::format("PSNR {:.2f} dB", quality);
                            if(info.channels == Channels::RGBA) {
                                ok = ok && error.channel_psnr[3] >= floor;
                                detail += fmt::format(", alpha {:.2f} dB", error.channel_psnr[3]);
                            }
                        }
                        // Perceptual weighting trades RGB PSNR for luma, so it gets a lower floor.
                        ok = ok && quality >= floor - (perceptual ? 4.0 : 0.0);
                        if(blocks != again) { detail += ", NOT deterministic"; }

                        // Thread guard: repeat the encode on a 128x128 image for at least 30 ms.
                        const EncodeInput big = make(format, big_ldr, big_hdr, perceptual);
                        std::vector<u8> big_blocks(compressed_size(format, 128, 128));
                        (void)encoder->encode(big, preset, big_blocks);
                        const auto before = platform::cpu_counters();
                        const auto start = std::chrono::steady_clock::now();
                        u32 runs = 0;
                        while(runs < 1000 && (runs == 0 || std::chrono::steady_clock::now() - start < std::chrono::milliseconds{30})) {
                            (void)encoder->encode(big, preset, big_blocks);
                            ++runs;
                        }
                        const auto after = platform::cpu_counters();
                        const f64 other = platform::extra_cpu_share(before, after);
                        if(other > 0.05) { detail += fmt::format(", {:.0f}% CPU on other threads", other * 100.0); }
                        ok = ok && other <= 0.05;
                        c.check(ok, fmt::format("{} >= {:.0f} dB, deterministic, one thread", label, floor - (perceptual ? 4.0 : 0.0)), detail);
                    }
                }
            }
        }

        void check_known_blocks(Checker& c) {
            fmt::println("reference decoder on hand-built blocks");
            // BC7 mode 6, one subset, 7.7.7.7 endpoints + unique P bit, 4-bit indices. Both endpoints equal, so every
            // index decodes to (c7 << 1 | p).
            BitWriter bc7;
            bc7.put(1u << 6, 7);  // mode 6
            const std::array<u32, 4> c7 = {42, 85, 127, 127};  // -> 85, 171, 255, 255 with p = 1
            for(const u32 v : c7) {
                bc7.put(v, 7);
                bc7.put(v, 7);
            }
            bc7.put(1, 1);  // p0
            bc7.put(1, 1);  // p1
            // Indices stay 0.
            const ImageRgba8 decoded7 = decode_ldr(BcFormat::BC7, bc7.bytes, 4, 4);
            bool all7 = true;
            for(u32 i = 0; i < 16; ++i) {
                const u8* p = decoded7.data.data() + i * 4;
                all7 = all7 && p[0] == 85 && p[1] == 171 && p[2] == 255 && p[3] == 255;
            }
            c.check(all7, "BC7 mode 6 solid block decodes to (85, 171, 255, 255)",
                fmt::format("got ({}, {}, {}, {})", decoded7.data[0], decoded7.data[1], decoded7.data[2], decoded7.data[3]));

            // BC6H mode 11 (one region, 10-bit endpoints, no transform), unsigned. Endpoint value 512 unquantises to
            // ((512 << 16) + 0x8000) >> 10 and is then scaled by 31/64 to half-float bits (D3D11 spec).
            BitWriter bc6;
            bc6.put(0x03, 5);
            const std::array<u32, 3> endpoint = {512, 256, 768};
            for(u32 e = 0; e < 2; ++e) {
                for(const u32 v : endpoint) { bc6.put(v, 10); }
            }
            const ImageRgbaF32 decoded6 = decode_bc6h(bc6.bytes, 4, 4);
            std::array<f32, 3> expected = {};
            for(u32 ch = 0; ch < 3; ++ch) {
                const u32 unquantized = ((endpoint[ch] << 16) + 0x8000u) >> 10;
                expected[ch] = half_to_float(s_cast<u16>((unquantized * 31u) >> 6));
            }
            bool all6 = true;
            for(u32 i = 0; i < 16; ++i) {
                const f32* p = decoded6.data.data() + i * 4;
                all6 = all6 && p[0] == expected[0] && p[1] == expected[1] && p[2] == expected[2];
            }
            c.check(all6, "BC6H mode 11 solid block decodes to the spec's unquantised values",
                fmt::format("expected ({}, {}, {}), got ({}, {}, {})", expected[0], expected[1], expected[2], decoded6.data[0], decoded6.data[1], decoded6.data[2]));
        }

        // The multithreading guard compares the process's CPU time with the benchmark thread's. A helper thread that
        // burns CPU while the main thread works must show up; the main thread alone must not.
        void check_thread_guard(Checker& c) {
            fmt::println("single-thread guard");
            const auto spin = [](std::chrono::milliseconds duration) {
                volatile u64 sink = 0;
                const auto end = std::chrono::steady_clock::now() + duration;
                while(std::chrono::steady_clock::now() < end) { sink = sink + 1; }
            };
            const auto other_share = [](const platform::CpuCounters& before, const platform::CpuCounters& after) {
                return platform::extra_cpu_share(before, after);
            };

            auto before = platform::cpu_counters();
            spin(std::chrono::milliseconds{60});
            auto after = platform::cpu_counters();
            const f64 alone = other_share(before, after);
            c.check(alone < 0.05, "one busy thread: no extra CPU", fmt::format("{:.1f}% extra", alone * 100.0));

            // The helper gets its own core and is already spinning when the measurement starts. Left unpinned, it starts
            // on the pinned, high-priority benchmark thread's core and can starve there for the whole window.
            const u32 cores = platform::logical_core_count();
            if(cores < 2) {
                c.check(true, "a second busy thread is detected", "skipped: one logical core");
                return;
            }
            const u32 main_core = 2 % cores;
            (void)platform::pin_benchmark_thread(main_core);
            std::atomic<bool> running{false};
            std::atomic<bool> stop{false};
            std::thread helper{[&running, &stop, core = (main_core + cores / 2) % cores] {
                (void)platform::pin_benchmark_thread(core);
                running.store(true);
                volatile u64 sink = 0;
                while(!stop.load(std::memory_order_relaxed)) { sink = sink + 1; }
            }};
            while(!running.load()) { std::this_thread::yield(); }
            before = platform::cpu_counters();
            spin(std::chrono::milliseconds{100});
            after = platform::cpu_counters();
            stop.store(true);
            helper.join();
            const f64 together = other_share(before, after);
            c.check(together > 0.5, "a second busy thread is detected", fmt::format("{:.0f}% extra", together * 100.0));
        }

        // slopbench decodes with slop::decode (bc/decode.hpp): it must give bcdec's pixels for the encoder's blocks of
        // every format (BC3's alpha against bcdec's precise path, the D3D rounding slop::decode uses).
        void check_decoder(Checker& c) {
            fmt::println("slop::decode == bcdec on the round-trip blocks");
            const ImageRgba8 ldr = pad_to_4(synthetic_image(61, 45));
            const ImageRgbaF32 hdr = pad_to_4(synthetic_hdr(61, 45));
            for(const BcFormat format : all_formats) {
                const FormatInfo& info = format_info(format);
                const bool is_hdr = format == BcFormat::BC6H;
                const slop::ImageView view = is_hdr ? slop::ImageView{.pixels = hdr.data.data(), .width = hdr.width, .height = hdr.height, .type = slop::PixelType::RGBA32_FLOAT}
                                                    : slop::ImageView{.pixels = ldr.data.data(), .width = ldr.width, .height = ldr.height};
                for(const slop::Quality quality : {slop::Quality::Realtime, slop::Quality::Balanced}) {
                    std::vector<u8> blocks(compressed_size(format, view.width, view.height));
                    const slop::Status status = slop::encode(slop_format_of(format), view, blocks, {.quality = quality});
                    const std::string label = fmt::format("{} slop:{}", info.name, slop::to_string(quality));
                    if(status != slop::Status::Ok) {
                        c.check(false, label + " encodes", slop::to_string(status));
                        continue;
                    }
                    bool same = false;
                    if(is_hdr) {
                        std::vector<f32> reference(s_cast<usize>(view.width) * view.height * 4);
                        bcdec_decode_bc6h(blocks, view.width, view.height, reference.data());
                        same = std::memcmp(decode_bc6h(blocks, view.width, view.height).data.data(), reference.data(), reference.size() * sizeof(f32)) == 0;
                    } else {
                        std::vector<u8> reference(s_cast<usize>(view.width) * view.height * 4);
                        bcdec_decode_ldr(format, blocks, view.width, view.height, reference.data(), true);
                        if(format == BcFormat::BC1) {
                            for(usize i = 3; i < reference.size(); i += 4) { reference[i] = 255; }  // as decode_ldr gives it
                        }
                        same = decode_ldr(format, blocks, view.width, view.height).data == reference;
                    }
                    c.check(same, label + ": slop::decode gives bcdec's pixels");
                }
            }
        }

        void check_dds(Checker& c) {
            fmt::println("DDS writer");
            const auto path = std::filesystem::temp_directory_path() / "slopbench-selftest.dds";
            std::vector<u8> blocks(compressed_size(BcFormat::BC7, 8, 4), 0xab);
            const auto written = write_dds(path, BcFormat::BC7, true, 8, 4, blocks);
            std::error_code error;
            const auto size = std::filesystem::file_size(path, error);
            c.check(written.has_value() && !error && size == 4 + 124 + 20 + blocks.size(), "DDS file = magic + header + DX10 header + blocks",
                fmt::format("{} bytes", error ? 0 : size));
            std::filesystem::remove(path, error);
        }
    }

    auto run_selftest() -> u32 {
        Checker c;
        check_metrics(c);
        check_new_metrics(c);
        check_padding(c);
        check_slop(c);
        check_all_encoders(c);
        check_known_blocks(c);
        check_decoder(c);
        check_thread_guard(c);
        check_dds(c);
        fmt::println("\n{} passed, {} failed", c.passed, c.failed);
        return c.failed;
    }
}
