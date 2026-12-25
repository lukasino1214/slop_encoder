#pragma once

// slop_coder on NVIDIA GPUs: BC1 with CUDA (CMake target slop::cuda, built with SLOP_CUDA).
//
// Gives exactly the bytes of slop::encode(Format::BC1, ...) for the same surface and options, at every tier (with channel
// weights up to 1e30: above that both encoders run out of the range of a float). The header needs C++20 and no CUDA
// headers. Nothing throws; a failed CUDA call is Status::GpuError, and last_error() has its code.
//
//   slop::gpu::Bc1Encoder encoder;
//   // Host to host: uploads, encodes, reads back.
//   encoder.encode(surface, blocks, {.tier = slop::Tier::High});
//   // Device to device: both spans are device memory; returns once the work is queued on the stream.
//   encoder.encode_device(device_surface, device_blocks, {.tier = slop::Tier::High}, stream);

#include <slop/bc.hpp>

struct CUstream_st;  // cudaStream_t is a CUstream_st*

namespace slop::gpu {
    // Whether this machine has a CUDA device the encoder can run on.
    [[nodiscard]] auto available() noexcept -> bool;

    // Encodes on the CUDA device that is current on the calling thread (cudaSetDevice) at its first use, and must be used
    // with that device from then on. Owns the working memory of the slower tiers, so an encoder does one encode at a time:
    // use one encoder per thread, and one per stream (or order the streams yourself). Making one costs nothing; the first
    // encode allocates, unless reserve() did.
    class Bc1Encoder {
    public:
        Bc1Encoder() noexcept = default;
        ~Bc1Encoder();
        Bc1Encoder(Bc1Encoder&& other) noexcept;
        auto operator=(Bc1Encoder&& other) noexcept -> Bc1Encoder&;
        Bc1Encoder(const Bc1Encoder&) = delete;
        auto operator=(const Bc1Encoder&) -> Bc1Encoder& = delete;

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

        // The cudaError_t behind the last Status::GpuError (0: none), and its text.
        [[nodiscard]] auto last_error() const noexcept -> int { return error_; }
        [[nodiscard]] auto last_error_text() const noexcept -> const char*;

    private:
        struct Buffer {
            void* data = nullptr;
            std::size_t bytes = 0;
        };
        [[nodiscard]] auto grow(Buffer& buffer, std::size_t bytes) noexcept -> bool;
        [[nodiscard]] auto failed(int error) noexcept -> bool;  // remembers an error
        void release() noexcept;

        Buffer scratch_;  // the slower tiers' state per block
        Buffer pixels_;   // encode(): the surface and the blocks on the device
        Buffer blocks_;
        CUstream_st* stream_ = nullptr;  // encode()
        int processors_ = 0;             // of the device
        int error_ = 0;
    };
}
