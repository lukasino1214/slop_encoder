// What the CUDA encoders share on the host (include/slop/cuda.hpp).

#include "common.cuh"

#include <utility>

namespace slop::gpu {
    using namespace detail;

    auto available() noexcept -> bool {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    Encoder::~Encoder() { release(); }
    Encoder::Encoder(Encoder&& other) noexcept { *this = std::move(other); }
    auto Encoder::operator=(Encoder&& other) noexcept -> Encoder& {
        std::swap(scratch_, other.scratch_);
        std::swap(pixels_, other.pixels_);
        std::swap(blocks_, other.blocks_);
        std::swap(stream_, other.stream_);
        std::swap(processors_, other.processors_);
        std::swap(error_, other.error_);
        return *this;
    }

    void Encoder::release() noexcept {
        for(Buffer* b : {&scratch_, &pixels_, &blocks_}) {
            if(b->data != nullptr) { (void)cudaFree(b->data); }
            *b = {};
        }
        if(stream_ != nullptr) { (void)cudaStreamDestroy(stream_); }
        stream_ = nullptr;
    }

    auto Encoder::failed(int error) noexcept -> bool {
        if(error != 0) { error_ = error; }
        return error != 0;
    }

    auto Encoder::last_error_text() const noexcept -> const char* { return cudaGetErrorString(static_cast<cudaError_t>(error_)); }

    auto Encoder::grow(Buffer& buffer, std::size_t bytes) noexcept -> bool {
        if(buffer.bytes >= bytes) { return true; }
        if(buffer.data != nullptr) {
            if(failed(cudaDeviceSynchronize()) || failed(cudaFree(buffer.data))) { return false; }
            buffer = {};
        }
        if(failed(cudaMalloc(&buffer.data, bytes))) { return false; }
        buffer.bytes = bytes;
        return true;
    }

    auto Encoder::find_processors() noexcept -> bool {
        if(processors_ != 0) { return true; }
        int device = 0;
        return !failed(cudaGetDevice(&device)) && !failed(cudaDeviceGetAttribute(&processors_, cudaDevAttrMultiProcessorCount, device));
    }

    namespace {
        // The copy of a surface on the device: the pitch of its rows, a multiple of 256 bytes, and its size (too large to
        // allocate rather than overflowing).
        [[nodiscard]] auto device_pitch(PixelType type, u32 width) -> std::size_t { return (static_cast<std::size_t>(width) * pixel_bytes(type) + 255) / 256 * 256; }
        [[nodiscard]] auto device_bytes(PixelType type, u32 width, u32 height) -> std::size_t {
            constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
            const std::size_t pitch = device_pitch(type, width);
            return height > max / pitch ? max : pitch * height;
        }
    }

    auto Encoder::reserve_host(Format format, PixelType type, std::uint32_t width, std::uint32_t height) noexcept -> bool {
        return grow(pixels_, device_bytes(type, width, height)) && grow(blocks_, compressed_size(format, width, height));
    }

    auto Encoder::upload(Format format, const Surface& surface, Surface& device, std::span<std::uint8_t>& blocks) noexcept -> Status {
        if(!reserve_host(format, surface.type, surface.width, surface.height)) { return Status::GpuError; }
        if(stream_ == nullptr && failed(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking))) { return Status::GpuError; }
        const std::size_t row = static_cast<std::size_t>(surface.width) * pixel_bytes(surface.type);
        device = surface;
        device.pixels = pixels_.data;
        device.row_pitch = device_pitch(surface.type, surface.width);
        blocks = {static_cast<std::uint8_t*>(blocks_.data), compressed_size(format, surface.width, surface.height)};
        const std::size_t pitch = surface.row_pitch != 0 ? surface.row_pitch : row;
        return failed(cudaMemcpy2DAsync(pixels_.data, device.row_pitch, surface.pixels, pitch, row, surface.height, cudaMemcpyHostToDevice, stream_)) ? Status::GpuError : Status::Ok;
    }

    auto Encoder::download(std::span<const std::uint8_t> blocks, std::span<std::uint8_t> out, Status status) noexcept -> Status {
        if(stream_ == nullptr) { return status; }
        if(status == Status::Ok && failed(cudaMemcpyAsync(out.data(), blocks.data(), blocks.size(), cudaMemcpyDeviceToHost, stream_))) { status = Status::GpuError; }
        // Also after an error: the caller's memory must not be in use any more.
        return failed(cudaStreamSynchronize(stream_)) ? Status::GpuError : status;
    }
}
