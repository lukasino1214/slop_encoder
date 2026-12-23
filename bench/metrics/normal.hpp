#pragma once

#include <bc/format.hpp>
#include <image/image.hpp>

namespace slopbench {
    struct AngularError {
        f64 mean = 0;  // degrees
        f64 rms = 0;
        f64 p99 = 0;
        f64 max = 0;
    };

    // Angular error between tangent-space normals (unorm8 -> [-1, 1]), both read the way the format is sampled:
    // for two-channel formats (BC5) Z is rebuilt as sqrt(1 - x^2 - y^2) for the reference and the decoded normal
    // alike, so only the compression error is measured (not a stored Z that disagrees with XY); for the other
    // formats the stored XYZ is used. Both vectors are normalised before the angle is taken.
    auto angular_error(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, BcFormat format) -> AngularError;
}
