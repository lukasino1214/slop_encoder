// slop::gpu::Encoder (include/slop/gpu.hpp) and what the CUDA encoders of each family share on the host (context.hpp).

#include "common.cuh"

#include <new>
#include <utility>

namespace slop::gpu {
    using namespace detail;

    Context::~Context() { release(); }

    void Context::release() noexcept {
        for(Buffer* b : {&scratch_, &pixels_, &blocks_}) {
            if(b->data != nullptr) { (void)cudaFree(b->data); }
            *b = {};
        }
        if(stream_ != nullptr) { (void)cudaStreamDestroy(stream_); }
        stream_ = nullptr;
    }

    auto Context::failed(int error) noexcept -> bool {
        if(error != 0) { error_ = error; }
        return error != 0;
    }

    auto Context::grow(Buffer& buffer, std::size_t bytes) noexcept -> bool {
        if(buffer.bytes >= bytes) { return true; }
        if(buffer.data != nullptr) {
            if(failed(cudaDeviceSynchronize()) || failed(cudaFree(buffer.data))) { return false; }
            buffer = {};
        }
        if(failed(cudaMalloc(&buffer.data, bytes))) { return false; }
        buffer.bytes = bytes;
        return true;
    }

    auto Context::find_processors() noexcept -> bool {
        if(processors_ != 0) { return true; }
        int device = 0;
        return !failed(cudaGetDevice(&device)) && !failed(cudaDeviceGetAttribute(&processors_, cudaDevAttrMultiProcessorCount, device));
    }

    namespace {
        // The copy of an image on the device: the pitch of its rows, a multiple of 256 bytes, and its size (too large to
        // allocate rather than overflowing).
        [[nodiscard]] auto device_pitch(PixelType type, u32 width) -> std::size_t { return (static_cast<std::size_t>(width) * pixel_bytes(type) + 255) / 256 * 256; }
        [[nodiscard]] auto device_bytes(PixelType type, u32 width, u32 height) -> std::size_t {
            constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
            const std::size_t pitch = device_pitch(type, width);
            return height > max / pitch ? max : pitch * height;
        }
    }

    auto Context::reserve_host(Format format, PixelType type, u32 width, u32 height) noexcept -> bool {
        return grow(pixels_, device_bytes(type, width, height)) && grow(blocks_, compressed_size(format, width, height));
    }

    auto Context::upload(Format format, const ImageView& image, ImageView& device, std::span<u8>& blocks) noexcept -> Status {
        if(!reserve_host(format, image.type, image.width, image.height)) { return Status::GpuError; }
        if(stream_ == nullptr && failed(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking))) { return Status::GpuError; }
        const std::size_t row = static_cast<std::size_t>(image.width) * pixel_bytes(image.type);
        device = image;
        device.pixels = pixels_.data;
        device.row_pitch = device_pitch(image.type, image.width);
        blocks = {static_cast<u8*>(blocks_.data), compressed_size(format, image.width, image.height)};
        const std::size_t pitch = image.row_pitch != 0 ? image.row_pitch : row;
        return failed(cudaMemcpy2DAsync(pixels_.data, device.row_pitch, image.pixels, pitch, row, image.height, cudaMemcpyHostToDevice, stream_)) ? Status::GpuError : Status::Ok;
    }

    auto Context::download(std::span<const u8> blocks, std::span<u8> out, Status status) noexcept -> Status {
        if(stream_ == nullptr) { return status; }
        if(status == Status::Ok && failed(cudaMemcpyAsync(out.data(), blocks.data(), blocks.size(), cudaMemcpyDeviceToHost, stream_))) { status = Status::GpuError; }
        // Also after an error: the caller's memory must not be in use any more.
        return failed(cudaStreamSynchronize(stream_)) ? Status::GpuError : status;
    }

    auto Context::reserve(Format format, PixelType type, u32 width, u32 height, Quality tier) noexcept -> Status {
        switch(format) {
        case Format::BC1: return reserve_bc1(width, height, tier);
        case Format::BC2:
        case Format::BC3: return reserve_bc23(format, width, height, tier);
        case Format::BC4_UNORM:
        case Format::BC4_SNORM:
        case Format::BC5_UNORM:
        case Format::BC5_SNORM: return reserve_bc45(format, width, height, tier);
        case Format::BC6H_UF16:
        case Format::BC6H_SF16: return reserve_bc6h(format, type, width, height, tier);
        case Format::BC7: return reserve_bc7(width, height, tier);
        }
        return Status::InvalidFormat;
    }

    auto Context::encode_device(Format format, const ImageView& image, std::span<u8> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status {
        switch(format) {
        case Format::BC1: return encode_bc1(image, out, options, stream);
        case Format::BC2:
        case Format::BC3: return encode_bc23(format, image, out, options, stream);
        case Format::BC4_UNORM:
        case Format::BC4_SNORM:
        case Format::BC5_UNORM:
        case Format::BC5_SNORM: return encode_bc45(format, image, out, options, stream);
        case Format::BC6H_UF16:
        case Format::BC6H_SF16: return encode_bc6h(format, image, out, options, stream);
        case Format::BC7: return encode_bc7(image, out, options, stream);
        }
        return Status::InvalidFormat;
    }
}

namespace slop::gpu {
    struct Encoder::Impl : Context {};

    auto available() noexcept -> bool {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    Encoder::~Encoder() { delete impl_; }
    Encoder::Encoder(Encoder&& other) noexcept : impl_(std::exchange(other.impl_, nullptr)), error_(std::exchange(other.error_, 0)) {}
    auto Encoder::operator=(Encoder&& other) noexcept -> Encoder& {
        std::swap(impl_, other.impl_);
        std::swap(error_, other.error_);
        return *this;
    }

    auto Encoder::impl() noexcept -> Impl* {
        if(impl_ == nullptr) {
            impl_ = new(std::nothrow) Impl;
            if(impl_ == nullptr) { error_ = cudaErrorMemoryAllocation; }
        }
        return impl_;
    }

    void Encoder::release() noexcept {
        if(impl_ != nullptr) { impl_->release(); }
    }

    auto Encoder::reserve(Format format, PixelType type, std::uint32_t width, std::uint32_t height, Quality quality, bool host_staging) noexcept -> Status {
        if(format_info(format).block_bytes == 0) { return Status::InvalidFormat; }
        if(!accepts(format, type)) { return Status::UnsupportedPixelType; }
        Impl* const c = impl();
        if(c == nullptr) { return Status::GpuError; }
        const Status status = c->reserve(format, type, width, height, quality);
        if(status != Status::Ok || !host_staging || detail::gpu::block_count(width, height) == 0) { return status; }
        return c->reserve_host(format, type, width, height) ? Status::Ok : Status::GpuError;
    }

    auto Encoder::encode(Format format, const ImageView& image, std::span<std::uint8_t> out, const EncodeOptions& options) noexcept -> Status {
        if(format_info(format).block_bytes == 0) { return Status::InvalidFormat; }
        if(const Status s = detail::gpu::check(format, image, out.size()); s != Status::Ok) { return s; }
        Impl* const c = impl();
        if(c == nullptr) { return Status::GpuError; }
        ImageView device;
        std::span<u8> blocks;
        Status status = c->upload(format, image, device, blocks);
        if(status == Status::Ok) { status = c->encode_device(format, device, blocks, options, c->stream_); }
        return c->download(blocks, out, status);
    }

    auto Encoder::encode_async(Format format, const DeviceImageView& image, DeviceBuffer out, const EncodeOptions& options, Stream stream) noexcept -> Status {
        if(format_info(format).block_bytes == 0) { return Status::InvalidFormat; }
        const ImageView device{.pixels = image.pixels, .width = image.width, .height = image.height, .row_pitch = image.row_pitch, .type = image.type};
        if(const Status s = detail::gpu::check(format, device, out.size); s != Status::Ok) { return s; }
        Impl* const c = impl();
        if(c == nullptr) { return Status::GpuError; }
        return c->encode_device(format, device, {static_cast<u8*>(out.data), out.size}, options, stream);
    }

    auto Encoder::last_error() const noexcept -> int { return impl_ != nullptr ? impl_->error() : error_; }

    auto Encoder::last_error_text() const noexcept -> const char* { return cudaGetErrorString(static_cast<cudaError_t>(last_error())); }
}
