#pragma once

#include <bc/format.hpp>
#include <image/image.hpp>

namespace slopbench {
    // Mean SSIM (Wang et al. 2004: 11x11 Gaussian window, sigma 1.5, K1 = 0.01, K2 = 0.03, L = 255) over the
    // top-left width x height region. Borders are handled by clamping to the edge, so every pixel contributes.
    //   R    -> SSIM of R
    //   RG   -> mean of SSIM(R) and SSIM(G)
    //   RGB/RGBA -> SSIM of luma (Rec. 709 weights on the stored, sRGB-encoded values)
    auto ssim(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Channels channels) -> f64;

    // Weights of the five MS-SSIM scales (Wang, Simoncelli, Bovik 2003), finest first.
    inline constexpr std::array<f64, 5> msssim_weights = {0.0448, 0.2856, 0.3001, 0.2363, 0.1333};

    struct MultiScaleSsim {
        f64 ssim = 0;    // the same value ssim() returns (the finest scale)
        f64 msssim = 0;  // multi-scale SSIM
        u32 scales = 0;  // scales used: 5, or fewer when the image is too small for the 11x11 window at the coarsest
    };

    // SSIM and MS-SSIM in one pass over the full-size image (same planes per channel layout as ssim()). Each coarser
    // scale is a 2x2 box downsample of the previous one. MS-SSIM = prod_{j<M} cs_j^w_j * ssim_M^w_M, where cs is the
    // contrast-structure term (negative values clamped to 0), and the weights are renormalised when fewer than five
    // scales fit.
    auto ssim_multiscale(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Channels channels) -> MultiScaleSsim;
}
