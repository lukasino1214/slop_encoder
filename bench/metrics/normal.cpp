#include <metrics/normal.hpp>

#include <numbers>

namespace slopbench {
    namespace {
        struct Vec3 {
            f64 x = 0;
            f64 y = 0;
            f64 z = 1;
        };

        auto unorm_to_snorm(u8 v) -> f64 { return v / 255.0 * 2.0 - 1.0; }

        // XYZ as stored, or for two-channel formats XY with Z = sqrt(1 - x^2 - y^2), the way a shader reads BC5.
        auto read_normal(const u8* p, bool rebuild_z) -> Vec3 {
            Vec3 n{unorm_to_snorm(p[0]), unorm_to_snorm(p[1]), 0};
            n.z = rebuild_z ? std::sqrt(std::max(0.0, 1.0 - n.x * n.x - n.y * n.y)) : unorm_to_snorm(p[2]);
            return n;
        }

        auto normalized(Vec3 v) -> Vec3 {
            const f64 length = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
            if(length < 1e-8) { return {0, 0, 1}; }
            return {v.x / length, v.y / length, v.z / length};
        }
    }

    auto angular_error(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, BcFormat format) -> AngularError {
        const bool rebuild_z = format_info(format).channels == Channels::RG;
        constexpr u32 bins = 18000;  // 0.01 degree histogram for the 99th percentile
        std::vector<u64> histogram(bins + 1, 0);

        f64 sum = 0;
        f64 sum_sq = 0;
        f64 max = 0;
        for(u32 y = 0; y < height; ++y) {
            const u8* a = reference.at(0, y);
            const u8* b = test.at(0, y);
            for(u32 x = 0; x < width; ++x, a += 4, b += 4) {
                const Vec3 n_ref = normalized(read_normal(a, rebuild_z));
                const Vec3 n_test = normalized(read_normal(b, rebuild_z));

                // atan2(|a x b|, a . b) stays accurate near 0 degrees, where acos(dot) loses most of its precision.
                const f64 cx = n_ref.y * n_test.z - n_ref.z * n_test.y;
                const f64 cy = n_ref.z * n_test.x - n_ref.x * n_test.z;
                const f64 cz = n_ref.x * n_test.y - n_ref.y * n_test.x;
                const f64 dot = n_ref.x * n_test.x + n_ref.y * n_test.y + n_ref.z * n_test.z;
                const f64 degrees = std::atan2(std::sqrt(cx * cx + cy * cy + cz * cz), dot) * 180.0 / std::numbers::pi;
                sum += degrees;
                sum_sq += degrees * degrees;
                max = std::max(max, degrees);
                histogram[std::min<usize>(bins, s_cast<usize>(degrees * 100.0))] += 1;
            }
        }

        const f64 count = s_cast<f64>(width) * s_cast<f64>(height);
        AngularError result{.mean = sum / count, .rms = std::sqrt(sum_sq / count), .p99 = 0, .max = max};
        const auto target = s_cast<u64>(std::ceil(count * 0.99));
        u64 seen = 0;
        for(u32 i = 0; i <= bins; ++i) {
            seen += histogram[i];
            if(seen >= target) {
                result.p99 = (i + 1) / 100.0;
                break;
            }
        }
        result.p99 = std::min(result.p99, max);
        return result;
    }
}
