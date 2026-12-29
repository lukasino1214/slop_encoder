#pragma once

// What slop::gpu::Encoder holds (include/slop/gpu.hpp): the device memory, the stream of the host to host encodes, and an
// encoder per family of formats. Each family's two functions are in its own file: BC1 in bc1_cuda.cu, BC2 and BC3 in
// bc23_cuda.cu, BC4 and BC5 in bc4_cuda.cu, BC6H in bc6h_cuda.cu, BC7 in bc7_cuda.cu. They share one scratch buffer, so an
// encoder that switches formats keeps the largest working memory only once.

#include <slop/gpu.hpp>

#include "../common.hpp"

#include <span>

// Context is in slop::gpu so that each family's functions see the names they always have, but no public header declares it.
namespace slop::gpu {
    class Context {
    public:
        struct Buffer {
            void* data = nullptr;
            std::size_t bytes = 0;
        };

        Context() noexcept = default;
        ~Context();
        Context(const Context&) = delete;
        auto operator=(const Context&) -> Context& = delete;

        void release() noexcept;
        [[nodiscard]] auto error() const noexcept -> int { return error_; }

        // Per family: the working memory of encodes of up to width x height at the given tier and the faster ones, and an
        // encode from device memory to device memory, queued on the stream. The format is one of the family's.
        [[nodiscard]] auto reserve_bc1(std::uint32_t width, std::uint32_t height, Quality tier) noexcept -> Status;
        [[nodiscard]] auto encode_bc1(const ImageView& image, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status;
        [[nodiscard]] auto reserve_bc23(Format format, std::uint32_t width, std::uint32_t height, Quality tier) noexcept -> Status;
        [[nodiscard]] auto encode_bc23(Format format, const ImageView& image, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status;
        [[nodiscard]] auto reserve_bc45(Format format, std::uint32_t width, std::uint32_t height, Quality tier) noexcept -> Status;
        [[nodiscard]] auto encode_bc45(Format format, const ImageView& image, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status;
        [[nodiscard]] auto reserve_bc6h(Format format, PixelType type, std::uint32_t width, std::uint32_t height, Quality tier) noexcept -> Status;
        [[nodiscard]] auto encode_bc6h(Format format, const ImageView& image, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status;
        [[nodiscard]] auto reserve_bc7(std::uint32_t width, std::uint32_t height, Quality tier) noexcept -> Status;
        [[nodiscard]] auto encode_bc7(const ImageView& image, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status;

        // The family's reserve and encode for any format (InvalidFormat for values outside Format).
        [[nodiscard]] auto reserve(Format format, PixelType type, std::uint32_t width, std::uint32_t height, Quality tier) noexcept -> Status;
        [[nodiscard]] auto encode_device(Format format, const ImageView& image, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status;

        // Host to host encodes: reserve_host allocates, upload starts the copy of the image to the device (device: that copy,
        // blocks: the room for its blocks) and download copies the blocks back and waits for stream_. download takes the
        // status so far, and must be called whatever that is.
        [[nodiscard]] auto reserve_host(Format format, PixelType type, std::uint32_t width, std::uint32_t height) noexcept -> bool;
        [[nodiscard]] auto upload(Format format, const ImageView& image, ImageView& device, std::span<std::uint8_t>& blocks) noexcept -> Status;
        [[nodiscard]] auto download(std::span<const std::uint8_t> blocks, std::span<std::uint8_t> out, Status status) noexcept -> Status;

        [[nodiscard]] auto failed(int error) noexcept -> bool;  // remembers an error
        [[nodiscard]] auto grow(Buffer& buffer, std::size_t bytes) noexcept -> bool;
        [[nodiscard]] auto find_processors() noexcept -> bool;  // sets processors_

        Buffer scratch_;                 // the slower tiers' working memory
        CUstream_st* stream_ = nullptr;  // of the host to host encodes
        int processors_ = 0;             // of the device

    private:
        Buffer pixels_;  // host to host: the image and the blocks on the device
        Buffer blocks_;
        int error_ = 0;
    };
}
