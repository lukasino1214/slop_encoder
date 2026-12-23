#pragma once

#include <bc/format.hpp>

namespace slopbench {
    // LDR input: RGBA8, non-premultiplied. width and height are multiples of 4 (the harness pads the source).
    struct SurfaceRgba8 {
        const u8* pixels = nullptr;
        u32 width = 0;
        u32 height = 0;
        usize row_pitch = 0;  // bytes
    };

    // BC6H input: RGBA IEEE half floats (A is ignored). width and height are multiples of 4.
    struct SurfaceRgbaF16 {
        const u16* pixels = nullptr;
        u32 width = 0;
        u32 height = 0;
        usize row_pitch = 0;  // bytes
    };

    struct EncodeInput {
        BcFormat format = {};
        std::variant<SurfaceRgba8, SurfaceRgbaF16> surface;
        // The source holds sRGB-encoded colour (albedo, photos). Encoders that weight their error perceptually
        // may use it; data textures (normals, masks, ORM) have it false.
        bool srgb = false;
        // Some pixel of the (padded) source has alpha below 255. Encoders may pick a faster opaque path when false.
        bool has_alpha = false;
        // Minimise perceptually weighted error instead of plain RGB error. Only set when supports_perceptual()
        // is true for the format; the harness runs such encoders both ways on sRGB colour textures.
        bool perceptual = false;

        [[nodiscard]] auto width() const -> u32 {
            return std::visit([](const auto& s) { return s.width; }, surface);
        }
        [[nodiscard]] auto height() const -> u32 {
            return std::visit([](const auto& s) { return s.height; }, surface);
        }
    };

    // One encoder library under test. Rules for implementations:
    //   * encode() runs on the calling thread only. It must not start threads or use a thread pool; configure the
    //     library for one thread. The harness checks the process thread count and flags rows that break this.
    //   * encode() writes compressed_size(format, width, height) bytes to `out`, blocks in row-major order.
    //   * Anything that only has to happen once (tables, contexts, ISPC settings) belongs in prepare(), which is
    //     not timed. encode() is called repeatedly with the same input and must give the same output every time.
    struct Encoder {
        Encoder() = default;
        Encoder(const Encoder&) = delete;
        Encoder(Encoder&&) = delete;
        auto operator=(const Encoder&) -> Encoder& = delete;
        auto operator=(Encoder&&) -> Encoder& = delete;
        virtual ~Encoder() = default;

        [[nodiscard]] virtual auto name() const -> std::string_view = 0;
        [[nodiscard]] virtual auto version() const -> std::string_view = 0;
        [[nodiscard]] virtual auto supports(BcFormat format) const -> bool = 0;
        // The library's own quality levels for this format, fastest first. Results are labelled "name:preset".
        [[nodiscard]] virtual auto presets(BcFormat format) const -> std::span<const std::string_view> = 0;
        // True when the library can weight its error perceptually for this format (colour formats only). The library's
        // own perceptual mode is used where it has one, Rec. 709 luma weights otherwise.
        [[nodiscard]] virtual auto supports_perceptual(BcFormat /*format*/) const -> bool { return false; }
        virtual void prepare(BcFormat /*format*/, std::string_view /*preset*/) {}
        virtual auto encode(const EncodeInput& input, std::string_view preset, std::span<u8> out) -> std::expected<void, std::string> = 0;
    };
}
