#pragma once

namespace slopbench {
    // Four interleaved channels (RGBA) per pixel, rows tightly packed.
    template<typename T>
    struct Image {
        u32 width = 0;
        u32 height = 0;
        std::vector<T> data;

        Image() = default;
        Image(u32 w, u32 h) :
            width{w},
            height{h},
            data(s_cast<usize>(w) * h * 4) {}

        [[nodiscard]] auto row_pitch_bytes() const -> usize { return s_cast<usize>(width) * 4 * sizeof(T); }
        [[nodiscard]] auto pixel_count() const -> u64 { return s_cast<u64>(width) * height; }
        [[nodiscard]] auto at(u32 x, u32 y) -> T* { return data.data() + (s_cast<usize>(y) * width + x) * 4; }
        [[nodiscard]] auto at(u32 x, u32 y) const -> const T* { return data.data() + (s_cast<usize>(y) * width + x) * 4; }
    };

    using ImageRgba8 = Image<u8>;     // 8-bit unorm, non-premultiplied alpha
    using ImageRgbaF16 = Image<u16>;  // IEEE half floats (BC6H encoder input)
    using ImageRgbaF32 = Image<f32>;  // linear float (HDR sources and BC6H decode)

    // PNG, JPEG, TGA, BMP, ... (everything wuffs decodes), as RGBA8.
    auto load_ldr(const std::filesystem::path& path) -> std::expected<ImageRgba8, std::string>;
    // .exr (tinyexr) or .hdr (stb_image), as linear RGBA float. Missing alpha becomes 1.
    auto load_hdr(const std::filesystem::path& path) -> std::expected<ImageRgbaF32, std::string>;
    auto is_hdr_file(const std::filesystem::path& path) -> bool;
    auto is_ldr_file(const std::filesystem::path& path) -> bool;

    // Grows the image to a multiple of 4 in both directions by repeating the last column and row. Encoders only
    // see whole blocks; metrics later look at the original width x height only.
    template<typename T>
    auto pad_to_4(const Image<T>& image) -> Image<T> {
        const u32 w = (image.width + 3) & ~3u;
        const u32 h = (image.height + 3) & ~3u;
        if(w == image.width && h == image.height) { return image; }
        Image<T> out{w, h};
        for(u32 y = 0; y < h; ++y) {
            const u32 sy = std::min(y, image.height - 1);
            for(u32 x = 0; x < w; ++x) {
                const u32 sx = std::min(x, image.width - 1);
                std::memcpy(out.at(x, y), image.at(sx, sy), 4 * sizeof(T));
            }
        }
        return out;
    }

    // True when any pixel has alpha below 255.
    auto has_alpha(const ImageRgba8& image) -> bool;

    auto half_to_float(u16 h) -> f32;
    auto float_to_half(f32 f) -> u16;  // round to nearest even; NaN stays NaN, overflow becomes infinity
    auto to_half(const ImageRgbaF32& image) -> ImageRgbaF16;

    // HDR to displayable RGBA8: scale by 2^exposure, clamp, sRGB encode. Used for --dump-dir previews only.
    auto tonemap(const ImageRgbaF32& image, f32 exposure = 0.0f) -> ImageRgba8;

    auto write_png(const std::filesystem::path& path, const ImageRgba8& image) -> std::expected<void, std::string>;
}
