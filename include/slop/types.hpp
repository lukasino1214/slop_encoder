#pragma once

// slop_encoder: the types every part of the interface shares. Formats, the pixels to encode, status codes and sizes.
//
// The public headers need C++20, and of the standard library only <cstddef> and <cstdint> (<slop/base.hpp>). <slop/slop.hpp> includes this one, <slop/encode.hpp> and <slop/mip.hpp>.

#include <slop/base.hpp>
#include <slop/export.hpp>
#include <slop/version.hpp>

namespace slop {
    // Block-compressed formats. Each stores 4x4 pixel blocks of 8 or 16 bytes, in row-major block order.
    enum class Format : u8 {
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

    inline constexpr array all_formats = {Format::BC1, Format::BC2, Format::BC3, Format::BC4_UNORM, Format::BC4_SNORM, Format::BC5_UNORM,
        Format::BC5_SNORM, Format::BC6H_UF16, Format::BC6H_SF16, Format::BC7};

    // Layout of the source pixels: always four interleaved channels, RGBA.
    enum class PixelType : u8 {
        RGBA8_UNORM,   // 4 x uint8, 0..255 (sRGB or linear: the encoder works on the stored values)
        RGBA8_SNORM,   // 4 x int8, -127..127 (-128 is read as -127)
        RGBA16_FLOAT,  // 4 x IEEE half float
        RGBA32_FLOAT,  // 4 x IEEE float
    };

    // A view of the pixels to encode. It does not own them. Any width and height of at least 1: edge blocks that reach
    // past the image repeat its last column and row.
    struct ImageView {
        const void* pixels = nullptr;
        u32 width = 0;
        u32 height = 0;
        usize row_pitch = 0;  // bytes from one row to the next; 0 = tightly packed (width * pixel size)
        PixelType type = PixelType::RGBA8_UNORM;
    };

    // Pixels to write (decode(), downsample()): as ImageView, but writable.
    struct MutableImageView {
        void* pixels = nullptr;
        u32 width = 0;
        u32 height = 0;
        usize row_pitch = 0;  // bytes from one row to the next; 0 = tightly packed (width * pixel size)
        PixelType type = PixelType::RGBA8_UNORM;
    };

    enum class Status : u8 {
        Ok,
        InvalidFormat,         // not a Format value
        InvalidImage,          // null pixels, zero width or height, or row_pitch smaller than one row (downsample: also an output of the wrong size or type)
        UnsupportedPixelType,  // the format does not accept this pixel type (see accepts())
        OutputTooSmall,        // out has fewer bytes than compressed_size()
        UnsupportedCpu,        // BC1-BC5 on an x86-64 CPU without SSE4.2 (made before about 2013)
        GpuError,              // slop::gpu only: no usable CUDA device, or a CUDA call failed
        InputTooSmall,         // decode: blocks has fewer bytes than compressed_size()
    };

    struct FormatInfo {
        const char* name = "";        // "BC1", "BC4_SNORM", ...
        u32 block_bytes = 0;
        u32 channels = 0;   // channels stored: 1 (BC4), 2 (BC5), 3 (BC1 opaque, BC6H), 4 (BC1 with alpha, BC2, BC3, BC7)
        bool is_signed = false;       // SNORM or SF16
        bool hdr = false;             // half-float data (BC6H)
    };

    // Text for a Status ("ok", "output too small", ...).
    [[nodiscard]] SLOP_API auto to_string(Status status) noexcept -> const char*;

    // The name of a format ("BC1", "BC4_SNORM", ...), "" for values outside Format.
    [[nodiscard]] SLOP_API auto to_string(Format format) noexcept -> const char*;

    // A zeroed FormatInfo for values outside Format.
    [[nodiscard]] SLOP_API auto format_info(Format format) noexcept -> FormatInfo;

    // Whether a format can be encoded from a pixel type:
    //   RGBA8_UNORM                -> BC1, BC2, BC3, BC4_UNORM (reads R), BC5_UNORM (reads R, G), BC7
    //   RGBA8_SNORM                -> BC4_SNORM (R), BC5_SNORM (R, G)
    //   RGBA16_FLOAT, RGBA32_FLOAT -> BC6H_UF16 (NaN and negatives become 0), BC6H_SF16; both clamp to +-65504
    [[nodiscard]] SLOP_API auto accepts(Format format, PixelType type) noexcept -> bool;

    // Blocks across or down for a size in pixels.
    [[nodiscard]] constexpr auto blocks_for(u32 pixels) noexcept -> u32 { return pixels / 4 + (pixels % 4 != 0 ? 1u : 0u); }

    // Bytes of the compressed image: whole blocks, rounded up. 0 for an invalid format; SIZE_MAX when the size does not
    // fit in usize (encode() then returns OutputTooSmall for any buffer).
    [[nodiscard]] SLOP_API auto compressed_size(Format format, u32 width, u32 height) noexcept -> usize;

    // The library's version, SLOP_VERSION_STRING of the build it comes from ("0.8.0").
    [[nodiscard]] SLOP_API auto version() noexcept -> const char*;

    // The instruction set the CPU encoders run on, picked at run time: "avx512vnni", "avx512", "avxvnni", "avx2",
    // "sse4.2", "generic" (the compiler's own, off x86-64), or "scalar" (an x86-64 CPU without SSE4.2).
    [[nodiscard]] SLOP_API auto cpu_kernel() noexcept -> const char*;
}
