#pragma once

// slop_encoder: making mipmaps on the CPU. downsample() makes the next level of an image (4096 x 4096 to 2048 x 2048, and
// so on); encode() then compresses each level. A whole chain:
//
//   slop::ImageView level = image;
//   for(slop::u32 i = 1; i < slop::mip_count(image.width, image.height); ++i) {
//       const slop::u32 w = slop::mip_extent(image.width, i), h = slop::mip_extent(image.height, i);
//       std::vector<slop::u8>& pixels = levels.emplace_back(slop::usize{w} * h * 4);
//       const slop::MutableImageView next{.pixels = pixels.data(), .width = w, .height = h};
//       if(slop::downsample(level, next, {.srgb = true}) != slop::Status::Ok) { ... }
//       level = {.pixels = pixels.data(), .width = w, .height = h};
//   }
//
// As for encode(): noexcept, the calling thread only, no allocation (about 160 KB of stack), and the same bytes for the
// same input and options on every CPU. A filter reads neighbouring rows, so bands of one image cannot be filtered apart:
// use threads for different images or levels instead.

#include <slop/types.hpp>

namespace slop {
    // The filter that weighs the pixels of the level above.
    enum class MipFilter : u8 {
        Kaiser,    // a windowed sinc (width 3, alpha 4, as NVTT's): the sharpest. Can ring a little at hard edges. The default
        Box,       // the average of the pixels each output pixel covers: no ringing, never leaves the input's range, softer
        Mitchell,  // the Mitchell-Netravali cubic (B = C = 1/3): between the two, very little ringing
    };

    // How the filter reads past the edges of the image.
    enum class MipEdge : u8 {
        Clamp,  // repeats the edge pixels
        Wrap,   // the other side of the image: for textures that tile
    };

    // Pixels to write: as ImageView, but writable.
    struct MutableImageView {
        void* pixels = nullptr;
        u32 width = 0;
        u32 height = 0;
        usize row_pitch = 0;  // bytes from one row to the next; 0 = tightly packed (width * pixel size)
        PixelType type = PixelType::RGBA8_UNORM;
    };

    struct MipOptions {
        MipFilter filter = MipFilter::Kaiser;  // values past Mitchell are read as Kaiser
        MipEdge edge = MipEdge::Clamp;         // values past Wrap are read as Clamp
        // RGBA8_UNORM only: RGB are sRGB-encoded (a colour texture). They are filtered in linear light, or the levels come
        // out too dark. Alpha is always linear.
        bool srgb = false;
        // Filters the colour weighted by alpha, so that the colour of transparent pixels does not bleed into the visible
        // ones. Input and output both keep straight (not premultiplied) alpha.
        bool premultiply_alpha = false;
        // RGB hold a vector (X, Y, Z), as 0..255 for RGBA8_UNORM, -1..1 for the others. It is filtered and made unit length
        // again; srgb is ignored.
        bool normal_map = false;
        // Alpha-tested textures (foliage, fences): with a cutoff in (0, 1], the output's alpha is scaled so that the share
        // of its pixels with alpha >= alpha_cutoff is coverage. Without it, the levels get thinner or thicker with distance.
        f32 alpha_cutoff = 0;
        // The share to keep, from alpha_coverage() of the first level: pass the same value for every level of a chain.
        // Negative: the image's own coverage (which drifts a little from level to level).
        f32 coverage = -1;
    };

    // The size of a level: size >> level, and at least 1.
    [[nodiscard]] constexpr auto mip_extent(u32 size, u32 level) noexcept -> u32 {
        const u32 extent = level < 32 ? size >> level : 0u;
        return extent > 0 ? extent : 1u;
    }

    // The number of levels from width x height down to 1 x 1, the first included (0 when both are 0).
    [[nodiscard]] constexpr auto mip_count(u32 width, u32 height) noexcept -> u32 {
        u32 size = width > height ? width : height;
        u32 count = 0;
        for(; size > 0; size >>= 1) { ++count; }
        return count;
    }

    // The share of the image's pixels whose alpha is at least cutoff (0..1), as MipOptions::coverage takes it. 0 for an
    // invalid image.
    [[nodiscard]] SLOP_API auto alpha_coverage(const ImageView& image, f32 cutoff) noexcept -> f32;

    // Writes the next mip level of image into out: out must be mip_extent(width, 1) x mip_extent(height, 1), of the same
    // pixel type, and must not overlap image. Any size: an odd one is filtered at its true ratio (5 to 2 pixels), so no
    // row or column is dropped. A float output that comes out NaN (from a NaN or infinite input) is written as the
    // positive quiet NaN (0x7E00, 0x7FC00000).
    //
    // Status::InvalidImage: image or out has null pixels, a zero size or a row pitch below one row, or out has the wrong
    // size or pixel type. Status::UnsupportedPixelType: not a PixelType, or srgb with a type other than RGBA8_UNORM.
    [[nodiscard]] SLOP_API auto downsample(const ImageView& image, const MutableImageView& out, const MipOptions& options = {}) noexcept -> Status;
}
