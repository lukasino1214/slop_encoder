#pragma once

// slop_coder on NVIDIA GPUs (CMake target slop::cuda, built with SLOP_CUDA): what its encoders share. The encoders are in
// bc1_cuda.hpp (BC1), bc23_cuda.hpp (BC2 and BC3), bc45_cuda.hpp (BC4 and BC5), bc6h_cuda.hpp (BC6H) and bc7_cuda.hpp (BC7). The
// headers need C++20 and no CUDA headers. Nothing throws; a failed CUDA call is Status::GpuError, and last_error() has its code.

#include <slop/bc.hpp>

struct CUstream_st;  // cudaStream_t is a CUstream_st*

namespace slop::gpu {
    // Whether this machine has a CUDA device the encoders can run on.
    [[nodiscard]] auto available() noexcept -> bool;

    // An encoder runs on the CUDA device that is current on the calling thread (cudaSetDevice) at its first use, and must be
    // used with that device from then on. It owns the working memory of the slower tiers, so an encoder does one encode at a
    // time: use one encoder per thread, and one per stream (or order the streams yourself). Making one costs nothing; the
    // first encode allocates, unless reserve() did.
    class Encoder {
    public:
        Encoder(const Encoder&) = delete;
        auto operator=(const Encoder&) -> Encoder& = delete;

        // The cudaError_t behind the last Status::GpuError (0: none), and its text.
        [[nodiscard]] auto last_error() const noexcept -> int { return error_; }
        [[nodiscard]] auto last_error_text() const noexcept -> const char*;

    protected:
        struct Buffer {
            void* data = nullptr;
            std::size_t bytes = 0;
        };

        Encoder() noexcept = default;
        ~Encoder();
        Encoder(Encoder&& other) noexcept;
        auto operator=(Encoder&& other) noexcept -> Encoder&;

        [[nodiscard]] auto failed(int error) noexcept -> bool;  // remembers an error
        [[nodiscard]] auto grow(Buffer& buffer, std::size_t bytes) noexcept -> bool;
        [[nodiscard]] auto find_processors() noexcept -> bool;  // sets processors_

        // Host to host encodes: reserve_host allocates, upload starts the copy of the surface to the device (device: that copy,
        // blocks: the room for its blocks) and download copies the blocks back and waits for stream_. download takes the
        // status so far, and must be called whatever that is.
        [[nodiscard]] auto reserve_host(Format format, PixelType type, std::uint32_t width, std::uint32_t height) noexcept -> bool;
        [[nodiscard]] auto upload(Format format, const Surface& surface, Surface& device, std::span<std::uint8_t>& blocks) noexcept -> Status;
        [[nodiscard]] auto download(std::span<const std::uint8_t> blocks, std::span<std::uint8_t> out, Status status) noexcept -> Status;

        Buffer scratch_;                 // the slower tiers' working memory
        CUstream_st* stream_ = nullptr;  // of the host to host encodes
        int processors_ = 0;             // of the device

    private:
        void release() noexcept;

        Buffer pixels_;  // host to host: the surface and the blocks on the device
        Buffer blocks_;
        int error_ = 0;
    };
}
