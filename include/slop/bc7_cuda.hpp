#pragma once

// BC7 on NVIDIA GPUs with CUDA (CMake target slop::cuda, built with SLOP_CUDA; what the encoders share is in cuda.hpp).
//
// Gives exactly the bytes of slop::encode(Format::BC7, ...) for the same surface and options: at every tier, with any metric,
// channel weights and bc7_mode_mask. (In two cases a few blocks may get another encoding than on the CPU, though always a valid one,
// as the estimates leave the range of a float: channel weights below 1e-37 that are not 0; and, with a mask without mode 6, weights
// below 0.001, above 1e13 or more than a million times apart.)
//
//   slop::gpu::Bc7Encoder encoder;
//   // Host to host: uploads, encodes, reads back.
//   encoder.encode(surface, blocks, {.tier = slop::Tier::High});
//   // Device to device: both spans are device memory; returns once the work is queued on the stream.
//   encoder.encode_device(device_surface, device_blocks, {.tier = slop::Tier::High}, stream);

#include <slop/cuda.hpp>

namespace slop::gpu {
    class Bc7Encoder : public Encoder {
    public:
        // Allocates what encodes of up to width x height need: for the given tier, or for any. Later encodes within that size
        // allocate nothing. host: also what encode() needs.
        [[nodiscard]] auto reserve(std::uint32_t width, std::uint32_t height, Tier tier = Tier::Production, bool host = false) noexcept -> Status;

        // Device to device, asynchronous: surface.pixels and out are device memory, and must stay valid until the stream
        // has run the work. Any size, pitch and alignment, as slop::encode; pixels, pitch and out at multiples of 16 bytes are
        // the fast case. When the working memory has to grow, this waits for the device first.
        [[nodiscard]] auto encode_device(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options = {}, CUstream_st* stream = nullptr) noexcept
            -> Status;

        // Host to host, blocking.
        [[nodiscard]] auto encode(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options = {}) noexcept -> Status;
    };
}
