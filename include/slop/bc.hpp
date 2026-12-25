#pragma once

// slop_coder: BCn (BC1-BC7) texture encoder.
//
// The whole public interface is this header. It needs C++20 and nothing else. Every function is noexcept, runs on
// the calling thread only (the library never starts threads), allocates nothing (an encode uses up to about 125 KB of
// stack), and gives the same bytes for the same input, options and build. To use several threads, split a surface
// into bands of block rows with encode_rows().

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#define SLOP_VERSION_MAJOR 0
#define SLOP_VERSION_MINOR 6
#define SLOP_VERSION_PATCH 0

namespace slop {
    // Block-compressed formats. Every format stores 4x4 pixel blocks of 8 or 16 bytes, in row-major block order.
    enum class Format : std::uint8_t {
        BC1,        // RGB, optional 1-bit alpha (punch-through), 8 bytes per block
        BC2,        // RGB + explicit 4-bit alpha, 16 bytes
        BC3,        // RGB + interpolated alpha, 16 bytes
        BC4_UNORM,  // R, 8 bytes
        BC4_SNORM,  // signed R, 8 bytes
        BC5_UNORM,  // RG, 16 bytes (normal maps: X and Y)
        BC5_SNORM,  // signed RG, 16 bytes
        BC6H_UF16,  // RGB unsigned half float, 16 bytes
        BC6H_SF16,  // RGB signed half float, 16 bytes
        BC7,        // RGB or RGBA, 16 bytes
    };

    inline constexpr std::array all_formats = {Format::BC1, Format::BC2, Format::BC3, Format::BC4_UNORM, Format::BC4_SNORM, Format::BC5_UNORM,
        Format::BC5_SNORM, Format::BC6H_UF16, Format::BC6H_SF16, Format::BC7};

    // Layout of the source pixels: always four interleaved channels RGBA.
    enum class PixelType : std::uint8_t {
        RGBA8_UNORM,   // 4 x uint8, 0..255 (sRGB or linear; the encoder works on the stored values)
        RGBA8_SNORM,   // 4 x int8, -127..127 (-128 is read as -127)
        RGBA16_FLOAT,  // 4 x IEEE half float
        RGBA32_FLOAT,  // 4 x IEEE float
    };

    // The source image. Any width and height of at least 1: edge blocks that reach past the image repeat its last
    // column and row.
    struct Surface {
        const void* pixels = nullptr;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::size_t row_pitch = 0;  // bytes from one row to the next; 0 = tightly packed (width * pixel size)
        PixelType type = PixelType::RGBA8_UNORM;
    };

    // What the encoder minimises.
    enum class ErrorMetric : std::uint8_t {
        Uniform,     // squared error per channel, times channel_weights
        Perceptual,  // a luma-weighted error for colour textures; the exact weighting is the library's choice and may change
    };

    // Speed / quality tiers, fastest first: a later tier never spends less effort than an earlier one.
    enum class Tier : std::uint8_t {
        Realtime,    // maximum speed
        Fast,
        Balanced,    // the default
        High,
        Production,  // maximum quality
    };

    inline constexpr std::array all_tiers = {Tier::Realtime, Tier::Fast, Tier::Balanced, Tier::High, Tier::Production};
    inline constexpr Tier default_tier = Tier::Balanced;

    struct EncodeOptions {
        Tier tier = default_tier;                              // values past Production are read as Production
        ErrorMetric metric = ErrorMetric::Uniform;
        // RGBA multipliers on the squared error (negative, NaN and infinite are read as 0; BC7 reads those above 2^96 as
        // 2^96). For a texture whose alpha is unused, alpha 0 lets BC7 spend its bits on colour alone (the alpha of opaque
        // blocks may then decode to 254).
        std::array<float, 4> channel_weights = {1, 1, 1, 1};

        // BC1 only.
        bool bc1_allow_three_color = true;     // may use the 3-colour mode where it lowers the error (opaque blocks never use index 3)
        std::uint8_t bc1_alpha_threshold = 0;  // 0: opaque. Otherwise pixels with alpha below it become transparent black (index 3)

        // BC7 only: bit m enables mode m; 0 means every mode.
        std::uint8_t bc7_mode_mask = 0xFF;
    };

    enum class Status : std::uint8_t {
        Ok,
        InvalidFormat,         // not a Format value
        InvalidSurface,        // null pixels, zero width or height, or row_pitch smaller than one row
        UnsupportedPixelType,  // the format does not accept this pixel type (see accepts())
        OutputTooSmall,        // out has fewer bytes than the blocks need
        InvalidRange,          // encode_rows: rows outside the surface
        UnsupportedCpu,        // BC1-BC5 on an x86-64 CPU without SSE4.2 (made before about 2013)
        GpuError,              // slop::gpu only (slop/bc1_cuda.hpp): no usable CUDA device, or a CUDA call failed
    };

    struct FormatInfo {
        const char* name = "";        // "BC1", "BC4_SNORM", ...
        std::uint32_t block_bytes = 0;
        std::uint32_t channels = 0;   // channels stored: 1 (BC4), 2 (BC5), 3 (BC1 opaque, BC6H), 4 (BC1 with alpha, BC2, BC3, BC7)
        bool is_signed = false;       // SNORM or SF16
        bool hdr = false;             // half-float data (BC6H)
    };

    // Text for a Status ("ok", "output too small", ...).
    [[nodiscard]] auto status_text(Status status) noexcept -> const char*;

    // Lower-case name of a tier ("realtime", "fast", "balanced", "high", "production"), "" for values outside Tier.
    [[nodiscard]] auto tier_name(Tier tier) noexcept -> const char*;

    // A zeroed FormatInfo for values outside Format.
    [[nodiscard]] auto format_info(Format format) noexcept -> FormatInfo;

    // Whether a format can be encoded from a pixel type:
    //   RGBA8_UNORM                -> BC1, BC2, BC3, BC4_UNORM (reads R), BC5_UNORM (reads R, G), BC7
    //   RGBA8_SNORM                -> BC4_SNORM (R), BC5_SNORM (R, G)
    //   RGBA16_FLOAT, RGBA32_FLOAT -> BC6H_UF16 (NaN and negatives become 0), BC6H_SF16; both clamp to +-65504
    [[nodiscard]] auto accepts(Format format, PixelType type) noexcept -> bool;

    // Blocks across or down for a size in pixels.
    [[nodiscard]] constexpr auto blocks_for(std::uint32_t pixels) noexcept -> std::uint32_t { return pixels / 4 + (pixels % 4 != 0 ? 1u : 0u); }

    // Bytes of the compressed image: whole blocks, rounded up. 0 for an invalid format; SIZE_MAX when the size does not
    // fit in std::size_t (encode() then returns OutputTooSmall for any buffer).
    [[nodiscard]] auto compressed_size(Format format, std::uint32_t width, std::uint32_t height) noexcept -> std::size_t;

    // Encodes the whole surface into out (at least compressed_size() bytes), blocks in row-major order.
    [[nodiscard]] auto encode(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options = {}) noexcept -> Status;

    // Encodes block rows [first_block_row, first_block_row + block_row_count) into out, which receives
    // block_row_count * blocks_for(width) blocks. The bytes are exactly that part of encode()'s output, so bands
    // encoded on different threads join into the same image. A count of 0 does nothing and returns Ok.
    [[nodiscard]] auto encode_rows(Format format, const Surface& surface, std::uint32_t first_block_row, std::uint32_t block_row_count, std::span<std::uint8_t> out,
        const EncodeOptions& options = {}) noexcept -> Status;

    // "0.7.0"
    [[nodiscard]] auto version() noexcept -> const char*;
}
