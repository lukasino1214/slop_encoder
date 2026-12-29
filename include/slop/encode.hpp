#pragma once

// slop_encoder: encoding an image to BC1-BC7 on the CPU.
//
// Every function is noexcept and runs on the calling thread only (the library never starts threads). An encode
// allocates nothing (it uses up to about 310 KB of stack) and gives the same bytes for the same input, options and
// build, on every CPU. To use several threads, encode bands of the image (see encode()).

#include <slop/types.hpp>

#include <span>

namespace slop {
    // Speed against quality, fastest first. A later level never spends less effort than an earlier one, and no block
    // comes out worse.
    enum class Quality : std::uint8_t {
        Realtime,    // maximum speed
        Fast,
        Balanced,    // the default
        High,
        Production,  // maximum quality
    };

    inline constexpr std::array all_qualities = {Quality::Realtime, Quality::Fast, Quality::Balanced, Quality::High, Quality::Production};

    // Lower-case name of a quality ("realtime", "fast", "balanced", "high", "production"), "" for values outside Quality.
    [[nodiscard]] SLOP_API auto to_string(Quality quality) noexcept -> const char*;

    // What the encoder minimises.
    enum class ErrorMetric : std::uint8_t {
        Uniform,     // squared error per channel, times channel_weights
        Perceptual,  // a luma-weighted error for colour textures; the exact weighting is the library's choice and may change
    };

    // BC1 only.
    struct Bc1Options {
        bool allow_three_color = true;     // may use the 3-colour mode where it lowers the error (opaque blocks never use index 3)
        std::uint8_t alpha_threshold = 0;  // 0: opaque. Otherwise pixels with alpha below it become transparent black
    };

    // BC7 only.
    struct Bc7Options {
        std::uint8_t mode_mask = 0xFF;  // bit m enables mode m; 0 means every mode
    };

    struct EncodeOptions {
        Quality quality = Quality::Balanced;  // values past Production are read as Production
        ErrorMetric metric = ErrorMetric::Uniform;
        // RGBA multipliers on the squared error. Negative, NaN and infinite are read as 0; BC7 reads those above 2^96 as 2^96.
        std::array<float, 4> channel_weights = {1, 1, 1, 1};
        // The texture's alpha is unused: it does not count in the error (the same as channel_weights[3] = 0). BC7 then
        // spends its bits on colour alone, and the alpha of opaque blocks may decode to 254. The other formats code alpha
        // apart from the colour (or not at all), so for them it changes nothing.
        bool ignore_alpha = false;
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
    //   band.pixels = static_cast<const std::byte*>(image.pixels) + y * pitch;
    //   band.height = rows;
    //   encode(format, band, out.subspan(y / 4 * compressed_size(format, image.width, 4), compressed_size(format, image.width, rows)), options);
    [[nodiscard]] SLOP_API auto encode(Format format, const ImageView& image, std::span<std::uint8_t> out, const EncodeOptions& options = {}) noexcept -> Status;
}
