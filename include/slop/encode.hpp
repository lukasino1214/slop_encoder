#pragma once

// slop_encoder: encoding an image to BC1-BC7 on the CPU.
//
// Every function is noexcept and runs on the calling thread only (the library never starts threads). An encode
// allocates nothing (it uses up to about 310 KB of stack) and gives the same bytes for the same input, options and
// build, on every CPU. To use several threads, encode bands of the image (see encode()).

#include <slop/types.hpp>

namespace slop {
    // Speed against quality, fastest first. A later level never spends less effort than an earlier one, and no block
    // comes out worse.
    enum class Quality : u8 {
        Realtime,    // maximum speed
        Fast,
        Balanced,    // the default
        High,
        Production,  // maximum quality
    };

    inline constexpr array all_qualities = {Quality::Realtime, Quality::Fast, Quality::Balanced, Quality::High, Quality::Production};

    // Lower-case name of a quality ("realtime", "fast", "balanced", "high", "production"), "" for values outside Quality.
    [[nodiscard]] SLOP_API auto to_string(Quality quality) noexcept -> const char*;

    // What the encoder minimises.
    enum class ErrorMetric : u8 {
        Uniform,     // squared error per channel, times channel_weights
        Perceptual,  // a luma-weighted error for colour textures; the exact weighting is the library's choice and may change
    };

    // What the texture's alpha channel holds.
    enum class AlphaMode : u8 {
        // Alpha is unused (RGBX, junk, or all 255): every pixel's alpha is read as 255, so it never counts and never
        // steers the search. BC1 is opaque, BC2 / BC3 store 255, and BC7 spends its bits on colour (its alpha may decode
        // to 254 where a p-bit serves the colour better).
        Opaque,
        // Alpha is data: it counts in the error, times channel_weights[3]. BC1 cannot store partial alpha and is encoded
        // opaque (use BC3 or BC7 for blended alpha).
        Blend,
        // Alpha is a mask. BC1: pixels with alpha below alpha_cutoff become transparent black (punch-through). The other
        // formats encode alpha as with Blend.
        Cutout,
    };

    // Lower-case name of an alpha mode ("opaque", "blend", "cutout"), "" for values outside AlphaMode.
    [[nodiscard]] SLOP_API auto to_string(AlphaMode mode) noexcept -> const char*;

    // BC1 only.
    struct Bc1Options {
        // Opaque blocks may use the 3-colour mode (the endpoints and their midpoint) where it lowers the error; they never
        // use its index 3 (black). Blocks with cut-out pixels always use the 3-colour mode. Turn it off only for decoders
        // that mishandle that mode.
        bool allow_three_color = true;
    };

    // BC7 only.
    struct Bc7Options {
        u8 mode_mask = 0xFF;  // bit m enables mode m; 0 means every mode
    };

    struct EncodeOptions {
        Quality quality = Quality::Balanced;  // values past Production are read as Production
        ErrorMetric metric = ErrorMetric::Uniform;
        // RGBA multipliers on the squared error. Negative, NaN and infinite are read as 0; BC7 reads those above 2^96 as 2^96.
        // The alpha weight counts only where alpha is encoded as data (AlphaMode::Blend and Cutout).
        array<f32, 4> channel_weights = {1, 1, 1, 1};
        // What the alpha channel holds (see AlphaMode). Values outside AlphaMode are read as Blend.
        AlphaMode alpha = AlphaMode::Blend;
        u8 alpha_cutoff = 128;  // AlphaMode::Cutout: BC1 pixels with alpha below it become transparent black
        Bc1Options bc1 = {};
        Bc7Options bc7 = {};
    };

    // Encodes the whole image into out, which needs at least compressed_size(format, width, height) bytes. Blocks are
    // written in row-major order.
    //
    // Several threads: encode bands of the image whose first row is a multiple of 4. A band's bytes are exactly that slice
    // of the whole image's, since edge blocks repeat only the last row of the image:
    //
    //   ImageView band = image;  // rows y .. y + rows - 1, y a multiple of 4
    //   band.pixels = static_cast<const u8*>(image.pixels) + y * pitch;
    //   band.height = rows;
    //   encode(format, band, out.subspan(y / 4 * compressed_size(format, image.width, 4), compressed_size(format, image.width, rows)), options);
    [[nodiscard]] SLOP_API auto encode(Format format, const ImageView& image, span<u8> out, const EncodeOptions& options = {}) noexcept -> Status;
}
