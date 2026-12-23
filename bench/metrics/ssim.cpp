#include <metrics/ssim.hpp>

namespace slopbench {
    namespace {
        constexpr i32 radius = 5;
        constexpr i32 taps = 2 * radius + 1;

        auto gaussian_kernel() -> std::array<f32, taps> {
            std::array<f32, taps> k = {};
            f64 sum = 0.0;
            for(i32 i = 0; i < taps; ++i) {
                const f64 x = i - radius;
                const f64 v = std::exp(-(x * x) / (2.0 * 1.5 * 1.5));
                k[s_cast<usize>(i)] = s_cast<f32>(v);
                sum += v;
            }
            for(auto& v : k) { v = s_cast<f32>(s_cast<f64>(v) / sum); }
            return k;
        }

        enum class Plane : u8 { R, G, Luma };

        auto plane_value(const u8* p, Plane plane) -> f32 {
            switch(plane) {
            case Plane::R: return p[0];
            case Plane::G: return p[1];
            case Plane::Luma: return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
            }
            return 0.0f;
        }

        // A plane at some scale: rows come either from an RGBA8 image (full resolution) or from a float buffer
        // (downsampled scales).
        struct PlaneSource {
            const ImageRgba8* image = nullptr;
            Plane plane = Plane::Luma;
            const std::vector<f32>* floats = nullptr;
            u32 width = 0;

            void row(u32 y, std::vector<f32>& out) const {
                if(image != nullptr) {
                    const u8* p = image->at(0, y);
                    for(u32 x = 0; x < width; ++x, p += 4) { out[x] = plane_value(p, plane); }
                } else {
                    std::memcpy(out.data(), floats->data() + s_cast<usize>(y) * width, s_cast<usize>(width) * sizeof(f32));
                }
            }
        };

        struct SsimMeans {
            f64 ssim = 0;
            f64 cs = 0;  // mean contrast-structure term (2 cov + c2) / (var_x + var_y + c2)
        };

        // Sliding-window SSIM with a ring buffer of horizontally blurred rows, so memory stays O(width) even for
        // 8K textures.
        auto ssim_means(const PlaneSource& reference, const PlaneSource& test, u32 width, u32 height) -> SsimMeans {
            const auto kernel = gaussian_kernel();
            constexpr f64 c1 = (0.01 * 255.0) * (0.01 * 255.0);
            constexpr f64 c2 = (0.03 * 255.0) * (0.03 * 255.0);

            // Per buffered source row: blurred x, y, x^2, y^2, xy.
            struct Row {
                i64 source = -1;
                std::array<std::vector<f32>, 5> data;
            };
            std::array<Row, taps> ring;
            for(auto& row : ring) {
                for(auto& d : row.data) { d.resize(width); }
            }
            std::vector<f32> xs(width);
            std::vector<f32> ys(width);

            const auto blurred_row = [&](u32 sy) -> const Row& {
                Row& row = ring[sy % taps];
                if(row.source == s_cast<i64>(sy)) { return row; }
                row.source = s_cast<i64>(sy);
                reference.row(sy, xs);
                test.row(sy, ys);
                for(u32 x = 0; x < width; ++x) {
                    f32 mx = 0;
                    f32 my = 0;
                    f32 xx = 0;
                    f32 yy = 0;
                    f32 xy = 0;
                    for(i32 k = -radius; k <= radius; ++k) {
                        const i64 sx = std::clamp<i64>(s_cast<i64>(x) + k, 0, s_cast<i64>(width) - 1);
                        const f32 w = kernel[s_cast<usize>(k + radius)];
                        const f32 a = xs[s_cast<usize>(sx)];
                        const f32 b = ys[s_cast<usize>(sx)];
                        mx += w * a;
                        my += w * b;
                        xx += w * a * a;
                        yy += w * b * b;
                        xy += w * a * b;
                    }
                    row.data[0][x] = mx;
                    row.data[1][x] = my;
                    row.data[2][x] = xx;
                    row.data[3][x] = yy;
                    row.data[4][x] = xy;
                }
                return row;
            };

            f64 total = 0.0;
            f64 total_cs = 0.0;
            std::array<const Row*, taps> rows = {};
            for(u32 y = 0; y < height; ++y) {
                for(i32 k = -radius; k <= radius; ++k) {
                    const auto sy = s_cast<u32>(std::clamp<i64>(s_cast<i64>(y) + k, 0, s_cast<i64>(height) - 1));
                    rows[s_cast<usize>(k + radius)] = &blurred_row(sy);
                }
                for(u32 x = 0; x < width; ++x) {
                    f64 mx = 0;
                    f64 my = 0;
                    f64 xx = 0;
                    f64 yy = 0;
                    f64 xy = 0;
                    for(usize k = 0; k < taps; ++k) {
                        const auto w = s_cast<f64>(kernel[k]);
                        mx += w * s_cast<f64>(rows[k]->data[0][x]);
                        my += w * s_cast<f64>(rows[k]->data[1][x]);
                        xx += w * s_cast<f64>(rows[k]->data[2][x]);
                        yy += w * s_cast<f64>(rows[k]->data[3][x]);
                        xy += w * s_cast<f64>(rows[k]->data[4][x]);
                    }
                    const f64 vx = std::max(0.0, xx - mx * mx);
                    const f64 vy = std::max(0.0, yy - my * my);
                    const f64 cxy = xy - mx * my;
                    total += ((2.0 * mx * my + c1) * (2.0 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2));
                    total_cs += (2.0 * cxy + c2) / (vx + vy + c2);
                }
            }
            const f64 n = s_cast<f64>(width) * s_cast<f64>(height);
            return {.ssim = total / n, .cs = total_cs / n};
        }

        auto ssim_plane(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Plane plane) -> f64 {
            return ssim_means({.image = &reference, .plane = plane, .width = width}, {.image = &test, .plane = plane, .width = width}, width, height).ssim;
        }

        // 2x2 box downsample (odd last row / column dropped).
        auto downsample_image(const ImageRgba8& image, u32 width, u32 height, Plane plane) -> std::vector<f32> {
            const u32 w = width / 2;
            const u32 h = height / 2;
            std::vector<f32> out(s_cast<usize>(w) * h);
            for(u32 y = 0; y < h; ++y) {
                const u8* r0 = image.at(0, 2 * y);
                const u8* r1 = image.at(0, 2 * y + 1);
                for(u32 x = 0; x < w; ++x) {
                    out[s_cast<usize>(y) * w + x] =
                        0.25f * (plane_value(r0 + 8 * x, plane) + plane_value(r0 + 8 * x + 4, plane) + plane_value(r1 + 8 * x, plane) + plane_value(r1 + 8 * x + 4, plane));
                }
            }
            return out;
        }

        auto downsample_floats(const std::vector<f32>& in, u32 width, u32 height) -> std::vector<f32> {
            const u32 w = width / 2;
            const u32 h = height / 2;
            std::vector<f32> out(s_cast<usize>(w) * h);
            for(u32 y = 0; y < h; ++y) {
                const f32* r0 = in.data() + s_cast<usize>(2 * y) * width;
                const f32* r1 = r0 + width;
                for(u32 x = 0; x < w; ++x) { out[s_cast<usize>(y) * w + x] = 0.25f * (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]); }
            }
            return out;
        }

        // Scales that fit: the coarsest must still be at least as large as the window.
        auto scale_count(u32 width, u32 height) -> u32 {
            u32 scales = 1;
            u32 w = width;
            u32 h = height;
            while(scales < msssim_weights.size() && w / 2 >= s_cast<u32>(taps) && h / 2 >= s_cast<u32>(taps)) {
                w /= 2;
                h /= 2;
                ++scales;
            }
            return scales;
        }

        auto multiscale_plane(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Plane plane) -> MultiScaleSsim {
            const u32 scales = scale_count(width, height);
            f64 weight_sum = 0;
            for(u32 s = 0; s < scales; ++s) { weight_sum += msssim_weights[s]; }

            MultiScaleSsim result{.scales = scales};
            SsimMeans means = ssim_means({.image = &reference, .plane = plane, .width = width}, {.image = &test, .plane = plane, .width = width}, width, height);
            result.ssim = means.ssim;
            f64 log_msssim = 0;
            bool zero = false;
            const auto accumulate = [&](const SsimMeans& m, u32 scale) {
                const f64 term = scale + 1 == scales ? m.ssim : m.cs;
                const f64 w = msssim_weights[scale] / weight_sum;
                if(term <= 0.0) {
                    zero = true;
                } else {
                    log_msssim += w * std::log(term);
                }
            };
            accumulate(means, 0);
            if(scales > 1) {
                u32 w = width / 2;
                u32 h = height / 2;
                std::vector<f32> ref = downsample_image(reference, width, height, plane);
                std::vector<f32> tst = downsample_image(test, width, height, plane);
                for(u32 scale = 1; scale < scales; ++scale) {
                    means = ssim_means({.floats = &ref, .width = w}, {.floats = &tst, .width = w}, w, h);
                    accumulate(means, scale);
                    if(scale + 1 < scales) {
                        ref = downsample_floats(ref, w, h);
                        tst = downsample_floats(tst, w, h);
                        w /= 2;
                        h /= 2;
                    }
                }
            }
            result.msssim = zero ? 0.0 : std::exp(log_msssim);
            return result;
        }
    }

    auto ssim(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Channels channels) -> f64 {
        switch(channels) {
        case Channels::R: return ssim_plane(reference, test, width, height, Plane::R);
        case Channels::RG: return 0.5 * (ssim_plane(reference, test, width, height, Plane::R) + ssim_plane(reference, test, width, height, Plane::G));
        case Channels::RGB:
        case Channels::RGBA: return ssim_plane(reference, test, width, height, Plane::Luma);
        }
        return std::numeric_limits<f64>::quiet_NaN();
    }

    auto ssim_multiscale(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Channels channels) -> MultiScaleSsim {
        switch(channels) {
        case Channels::R: return multiscale_plane(reference, test, width, height, Plane::R);
        case Channels::RG: {
            const MultiScaleSsim r = multiscale_plane(reference, test, width, height, Plane::R);
            const MultiScaleSsim g = multiscale_plane(reference, test, width, height, Plane::G);
            return {.ssim = 0.5 * (r.ssim + g.ssim), .msssim = 0.5 * (r.msssim + g.msssim), .scales = r.scales};
        }
        case Channels::RGB:
        case Channels::RGBA: return multiscale_plane(reference, test, width, height, Plane::Luma);
        }
        return {};
    }
}
