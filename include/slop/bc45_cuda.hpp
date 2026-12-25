#pragma once

// BC4 and BC5 on NVIDIA GPUs with CUDA (CMake target slop::cuda, built with SLOP_CUDA; what the encoders share is in
// cuda.hpp).
//
// Gives exactly the bytes of slop::encode(format, ...) for the same surface and options, at every tier. Of the options, only
// the tier matters to these formats.
//
//   slop::gpu::Bc45Encoder encoder;
//   // Host to host: uploads, encodes, reads back.
//   encoder.encode(slop::Format::BC5_UNORM, surface, blocks, {.tier = slop::Tier::High});
//   // Device to device: both spans are device memory; returns once the work is queued on the stream.
//   encoder.encode_device(slop::Format::BC5_UNORM, device_surface, device_blocks, {.tier = slop::Tier::High}, stream);

#include <slop/cuda.hpp>

namespace slop::gpu {
    // For BC4_UNORM, BC4_SNORM (channel R), BC5_UNORM and BC5_SNORM (channels R and G). Any other format is InvalidFormat.
    class Bc45Encoder : public Encoder {
    public:
        // Allocates what encodes of up to width x height need at the given tier and the faster ones. Later encodes within that
        // size allocate nothing. host: also what encode() needs.
        [[nodiscard]] auto reserve(Format format, std::uint32_t width, std::uint32_t height, Tier tier = Tier::Production, bool host = false) noexcept -> Status;

        // Device to device, asynchronous: surface.pixels and out are device memory, and must stay valid until the stream
        // has run the work. Any size, pitch and alignment, as slop::encode; pixels and pitch at multiples of 16 bytes and
        // out at a multiple of 8 are the fast case. When the working memory has to grow, this waits for the device first.
        [[nodiscard]] auto encode_device(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options = {},
            CUstream_st* stream = nullptr) noexcept -> Status;

        // Host to host, blocking.
        [[nodiscard]] auto encode(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options = {}) noexcept -> Status;
    };
}
