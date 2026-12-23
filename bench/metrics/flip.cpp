#include <metrics/flip.hpp>

// FLIP.h is a single-header library; it is included here only (it defines static colour maps). It is built without
// OpenMP, so its "#pragma omp" loops run on the calling thread and parallel workers stay single-threaded.
#include <FLIP.h>

namespace slopbench {
    namespace {
        constexpr u32 tile_size = 512;

        auto effective_ppd(f32 ppd) -> f32 { return ppd > 0.0f ? ppd : FLIP::calculatePPD(0.7f, 3840.0f, 0.7f); }

        // Pixels a FLIP value depends on in each direction: the larger of the spatial and the feature filter radius.
        auto filter_margin(f32 ppd) -> u32 {
            const i32 spatial = FLIP::calculateSpatialFilterRadius(ppd);
            const i32 feature = s_cast<i32>(std::ceil(3.0f * 0.5f * FLIP::FLIPConstants.gw * ppd));
            return s_cast<u32>(std::max(spatial, feature)) + 2;
        }

        struct Histogram {
            static constexpr usize bins = 10000;  // FLIP is in [0, 1]
            std::vector<u64> counts = std::vector<u64>(bins + 1);
            u64 total = 0;
            f64 sum = 0;
            f64 largest = 0;

            void add(f32 v) {
                const f32 c = std::clamp(v, 0.0f, 1.0f);
                ++counts[s_cast<usize>(c * s_cast<f32>(bins))];
                ++total;
                sum += s_cast<f64>(v);
                largest = std::max(largest, s_cast<f64>(c));
            }

            [[nodiscard]] auto result() const -> FlipError {
                FlipError e;
                if(total == 0) { return e; }
                e.mean = sum / s_cast<f64>(total);
                const u64 target = std::max<u64>(1, s_cast<u64>(std::ceil(0.99 * s_cast<f64>(total))));
                u64 seen = 0;
                for(usize i = 0; i <= bins; ++i) {
                    seen += counts[i];
                    if(seen >= target) {
                        // The bin's centre, but never above the largest value seen (all zeros give 0).
                        e.p99 = std::min(largest, (s_cast<f64>(i) + 0.5) / s_cast<f64>(bins));
                        break;
                    }
                }
                return e;
            }
        };

        // Runs FLIP tile by tile. load(x, y) gives the linear RGB of a pixel.
        template<typename Load>
        auto flip_tiled(u32 width, u32 height, bool hdr, FLIP::Parameters parameters, Load&& load, ImageRgba8* error_map) -> FlipError {
            const u32 margin = filter_margin(parameters.PPD);
            if(error_map != nullptr) { *error_map = ImageRgba8{width, height}; }
            Histogram histogram;
            for(u32 ty = 0; ty < height; ty += tile_size) {
                for(u32 tx = 0; tx < width; tx += tile_size) {
                    const u32 x0 = tx > margin ? tx - margin : 0;
                    const u32 y0 = ty > margin ? ty - margin : 0;
                    const u32 x1 = std::min(width, tx + tile_size + margin);
                    const u32 y1 = std::min(height, ty + tile_size + margin);
                    const auto w = s_cast<i32>(x1 - x0);
                    const auto h = s_cast<i32>(y1 - y0);
                    FLIP::image<FLIP::color3> ref(w, h);
                    FLIP::image<FLIP::color3> tst(w, h);
                    for(u32 y = y0; y < y1; ++y) {
                        for(u32 x = x0; x < x1; ++x) {
                            const auto [ra, ga, ba] = load(false, x, y);
                            const auto [rb, gb, bb] = load(true, x, y);
                            ref.set(s_cast<i32>(x - x0), s_cast<i32>(y - y0), FLIP::color3(ra, ga, ba));
                            tst.set(s_cast<i32>(x - x0), s_cast<i32>(y - y0), FLIP::color3(rb, gb, bb));
                        }
                    }
                    FLIP::image<float> errors(w, h, 0.0f);
                    FLIP::evaluate(ref, tst, hdr, parameters, errors);
                    const u32 core_x1 = std::min(width, tx + tile_size);
                    const u32 core_y1 = std::min(height, ty + tile_size);
                    for(u32 y = ty; y < core_y1; ++y) {
                        for(u32 x = tx; x < core_x1; ++x) {
                            const f32 e = errors.get(s_cast<i32>(x - x0), s_cast<i32>(y - y0));
                            histogram.add(e);
                            if(error_map != nullptr) {
                                const FLIP::color3 c = FLIP::MapMagma[std::clamp(s_cast<i32>(e * 255.0f + 0.5f), 0, 255)];
                                u8* p = error_map->at(x, y);
                                p[0] = s_cast<u8>(std::clamp(c.r * 255.0f + 0.5f, 0.0f, 255.0f));
                                p[1] = s_cast<u8>(std::clamp(c.g * 255.0f + 0.5f, 0.0f, 255.0f));
                                p[2] = s_cast<u8>(std::clamp(c.b * 255.0f + 0.5f, 0.0f, 255.0f));
                                p[3] = 255;
                            }
                        }
                    }
                }
            }
            return histogram.result();
        }
    }

    auto flip_ldr(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, f32 ppd, ImageRgba8* error_map) -> FlipError {
        std::array<f32, 256> linear = {};
        for(u32 i = 0; i < 256; ++i) { linear[i] = FLIP::color3::sRGBToLinearRGB(s_cast<f32>(i) / 255.0f); }
        FLIP::Parameters parameters;
        parameters.PPD = effective_ppd(ppd);
        const auto load = [&](bool is_test, u32 x, u32 y) {
            const u8* p = (is_test ? test : reference).at(x, y);
            return std::array<f32, 3>{linear[p[0]], linear[p[1]], linear[p[2]]};
        };
        return flip_tiled(width, height, false, parameters, load, error_map);
    }

    auto flip_hdr(const ImageRgbaF32& reference, const ImageRgbaF32& test, u32 width, u32 height, f32 ppd, ImageRgba8* error_map) -> FlipError {
        FLIP::Parameters parameters;
        parameters.PPD = effective_ppd(ppd);
        // The exposure range of the whole reference, so that every tile uses the same exposures.
        {
            FLIP::image<FLIP::color3> whole(s_cast<i32>(width), s_cast<i32>(height));
            for(u32 y = 0; y < height; ++y) {
                const f32* p = reference.at(0, y);
                for(u32 x = 0; x < width; ++x, p += 4) { whole.set(s_cast<i32>(x), s_cast<i32>(y), FLIP::color3(p[0], p[1], p[2])); }
            }
            f32 start = 0;
            f32 stop = 0;
            whole.computeExposures(parameters.tonemapper, start, stop);
            if(!(start <= stop) || !std::isfinite(start) || !std::isfinite(stop)) { return {}; }  // e.g. an all-black image
            parameters.startExposure = start;
            parameters.stopExposure = stop;
            parameters.numExposures = s_cast<i32>(std::max(2.0f, std::ceil(stop - start)));
        }
        const auto load = [&](bool is_test, u32 x, u32 y) {
            const f32* p = (is_test ? test : reference).at(x, y);
            return std::array<f32, 3>{p[0], p[1], p[2]};
        };
        return flip_tiled(width, height, true, parameters, load, error_map);
    }
}
