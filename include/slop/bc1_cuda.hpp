#pragma once

// BC1 on NVIDIA GPUs with CUDA (CMake target slop::cuda, built with SLOP_CUDA; what the encoders share is in cuda.hpp).
//
// Gives exactly the bytes of slop::encode(Format::BC1, ...) for the same surface and options, at every tier (with channel
// weights up to 1e30: above that both encoders run out of the range of a float).
//
//   slop::gpu::Bc1Encoder encoder;
//   // Host to host: uploads, encodes, reads back.
//   encoder.encode(surface, blocks, {.tier = slop::Tier::High});
//   // Device to device: both spans are device memory; returns once the work is queued on the stream.
//   encoder.encode_device(device_surface, device_blocks, {.tier = slop::Tier::High}, stream);

#include <slop/cuda.hpp>

namespace slop::gpu {
    class Bc1Encoder : public Encoder {
    public:
        // Allocates what encodes of up to width x height need: for the given tier, or for any (Production needs the most).
        // Later encodes within that size allocate nothing. host: also what encode() needs.
        [[nodiscard]] auto reserve(std::uint32_t width, std::uint32_t height, Tier tier = Tier::Production, bool host = false) noexcept -> Status;

        // Device to device, asynchronous: surface.pixels and out are device memory, and must stay valid until the stream
        // has run the work. Any size, pitch and alignment, as slop::encode; pixels and pitch at multiples of 16 bytes and
        // out at a multiple of 8 are the fast case. When the working memory has to grow, this waits for the device first.
        [[nodiscard]] auto encode_device(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options = {}, CUstream_st* stream = nullptr) noexcept
            -> Status;

        // Host to host, blocking.
        [[nodiscard]] auto encode(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options = {}) noexcept -> Status;
    };
}
