#pragma once

// slop_encoder on NVIDIA GPUs with CUDA (CMake target slop::encoder_cuda, built with SLOP_CUDA): one encoder for BC1 to BC7.
//
// It gives exactly the bytes of slop::encode for the same format, image and options: at every quality, with any metric,
// channel weights and per-format options, any size and pitch. (Channel weights far out of the ordinary can make a few
// blocks come out another, valid way: for BC1 weights above 1e30, for BC6H above 1e25, where both encoders run out of the
// range of a float; for BC7 weights below 1e-37 that are not 0, and, with a mode mask without mode 6, weights below
// 0.001, above 1e13 or more than a million times apart.)
//
// The header needs C++20 and no CUDA headers. Nothing throws: a failed CUDA call is Status::GpuError, and last_error() has
// its code.
//
//   slop::gpu::Encoder encoder;
//   // Host to host: uploads, encodes, reads back.
//   encoder.encode(slop::Format::BC7, image, blocks, {.quality = slop::Quality::High});
//   // Device to device: both are device memory; returns once the work is queued on the stream.
//   encoder.encode_async(slop::Format::BC7, device_image, device_blocks, {.quality = slop::Quality::High}, stream);

#include <slop/slop.hpp>

struct CUstream_st;

namespace slop::gpu {
    // The same type as cudaStream_t. nullptr is the default stream.
    using Stream = CUstream_st*;

    // Pixels in device memory: as ImageView, but a type of its own, so that host and device memory are not mixed up.
    struct DeviceImageView {
        const void* pixels = nullptr;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::size_t row_pitch = 0;  // 0 = tightly packed
        PixelType type = PixelType::RGBA8_UNORM;
    };

    // Bytes in device memory.
    struct DeviceBuffer {
        void* data = nullptr;
        std::size_t size = 0;
    };

    // Whether this machine has a CUDA device the encoder can run on.
    [[nodiscard]] SLOP_API auto available() noexcept -> bool;

    // An encoder runs on the CUDA device that is current on the calling thread (cudaSetDevice) at its first use, and must be
    // used with that device from then on. It owns the working memory of the slower qualities, so it does one encode at a
    // time: use one encoder per thread, and one per stream (or order the streams yourself). Making one costs nothing; the
    // first encode allocates, unless reserve() did. The working memory is at most about 155 MB, however large the image;
    // BC1 to BC6H need none at Realtime and Fast.
    class SLOP_API Encoder {
    public:
        Encoder() noexcept = default;
        ~Encoder();
        Encoder(Encoder&& other) noexcept;
        auto operator=(Encoder&& other) noexcept -> Encoder&;
        Encoder(const Encoder&) = delete;
        auto operator=(const Encoder&) -> Encoder& = delete;

        // Allocates what encodes of up to width x height of this format and pixel type need, at this quality and the faster
        // ones, so that they allocate nothing. host_staging: also the device copies encode() makes of the image and blocks.
        [[nodiscard]] auto reserve(Format format, PixelType type, std::uint32_t width, std::uint32_t height, Quality quality = Quality::Production,
            bool host_staging = false) noexcept -> Status;

        // Frees all the device memory and the stream the encoder holds. The next encode allocates again.
        void release() noexcept;

        // Host to host, blocking: uploads the image, encodes it and copies the blocks to out.
        [[nodiscard]] auto encode(Format format, const ImageView& image, std::span<std::uint8_t> out, const EncodeOptions& options = {}) noexcept -> Status;

        // Device to device, asynchronous: returns once the work is queued on the stream. image.pixels and out must stay valid
        // until the stream has run it. Any size, pitch and alignment; pixels and pitch at multiples of 16 bytes, and out at
        // a multiple of the block size, are the fast case. When the working memory has to grow, this waits for the device first.
        [[nodiscard]] auto encode_async(Format format, const DeviceImageView& image, DeviceBuffer out, const EncodeOptions& options = {}, Stream stream = nullptr) noexcept
            -> Status;

        // The cudaError_t behind the last Status::GpuError (0: none), and its text.
        [[nodiscard]] auto last_error() const noexcept -> int;
        [[nodiscard]] auto last_error_text() const noexcept -> const char*;

    private:
        struct Impl;  // the device memory, the stream and the encoders of each format (src/cuda/context.hpp)
        [[nodiscard]] auto impl() noexcept -> Impl*;

        Impl* impl_ = nullptr;
        int error_ = 0;  // when there is no Impl
    };
}
