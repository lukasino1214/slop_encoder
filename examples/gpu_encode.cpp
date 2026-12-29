// Encodes a generated image to BC7 on the GPU, both ways the encoder offers, and on the CPU, and checks that all three
// give the same bytes.
//
//   slop_gpu_encode [width height]

#include <slop/gpu.hpp>
#include <slop/slop.hpp>

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
    auto fail(const char* what, slop::Status status, const slop::gpu::Encoder& encoder) -> int {
        std::fprintf(stderr, "%s: %s", what, slop::to_string(status));
        if(status == slop::Status::GpuError) { std::fprintf(stderr, " (%s)", encoder.last_error_text()); }
        std::fprintf(stderr, "\n");
        return 1;
    }
}

int main(int argc, char** argv) {
    const std::uint32_t width = argc == 3 ? static_cast<std::uint32_t>(std::strtoul(argv[1], nullptr, 10)) : 1024;
    const std::uint32_t height = argc == 3 ? static_cast<std::uint32_t>(std::strtoul(argv[2], nullptr, 10)) : 1024;
    if(width == 0 || height == 0) {
        std::fprintf(stderr, "usage: %s [width height]\n", argv[0]);
        return 2;
    }
    if(!slop::gpu::available()) {
        std::fprintf(stderr, "no CUDA device\n");
        return 1;
    }

    // Some gradients and rings, RGBA8 and tightly packed.
    std::vector<std::uint8_t> pixels(std::size_t{width} * height * 4);
    for(std::uint32_t y = 0; y < height; ++y) {
        for(std::uint32_t x = 0; x < width; ++x) {
            std::uint8_t* p = &pixels[(std::size_t{y} * width + x) * 4];
            p[0] = static_cast<std::uint8_t>(x * 255 / width);
            p[1] = static_cast<std::uint8_t>(y * 255 / height);
            p[2] = static_cast<std::uint8_t>((x * x + y * y) / 64);
            p[3] = static_cast<std::uint8_t>(((x / 32 + y / 32) % 2 == 0) ? 255 : 128);
        }
    }

    const slop::Format format = slop::Format::BC7;
    const slop::ImageView image{.pixels = pixels.data(), .width = width, .height = height};
    const slop::EncodeOptions options{.quality = slop::Quality::Balanced, .metric = slop::ErrorMetric::Perceptual};
    const std::size_t size = slop::compressed_size(format, width, height);

    // The CPU, as the reference.
    std::vector<std::uint8_t> cpu(size);
    if(const slop::Status status = slop::encode(format, image, cpu, options); status != slop::Status::Ok) {
        std::fprintf(stderr, "slop::encode: %s\n", slop::to_string(status));
        return 1;
    }

    slop::gpu::Encoder encoder;
    // Optional: allocate everything up front, so that the encodes below allocate nothing.
    if(const slop::Status status = encoder.reserve(format, image.type, width, height, options.quality, true); status != slop::Status::Ok) {
        return fail("reserve", status, encoder);
    }

    // Host to host: the encoder uploads the image and reads the blocks back.
    std::vector<std::uint8_t> host(size);
    if(const slop::Status status = encoder.encode(format, image, host, options); status != slop::Status::Ok) {
        return fail("encode", status, encoder);
    }

    // Device to device, on a stream of our own: what a renderer does with an image that is already on the GPU.
    void* device_pixels = nullptr;
    void* device_blocks = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<std::uint8_t> device(size);
    bool ok = cudaMalloc(&device_pixels, pixels.size()) == cudaSuccess && cudaMalloc(&device_blocks, size) == cudaSuccess &&
              cudaStreamCreate(&stream) == cudaSuccess &&
              cudaMemcpyAsync(device_pixels, pixels.data(), pixels.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess;
    if(ok) {
        const slop::gpu::DeviceImageView device_image{.pixels = device_pixels, .width = width, .height = height};
        if(const slop::Status status = encoder.encode_async(format, device_image, {.data = device_blocks, .size = size}, options, stream);
            status != slop::Status::Ok) {
            fail("encode_async", status, encoder);
            ok = false;
        }
    }
    ok = ok && cudaMemcpyAsync(device.data(), device_blocks, size, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
         cudaStreamSynchronize(stream) == cudaSuccess;
    cudaFree(device_pixels);
    cudaFree(device_blocks);
    if(stream != nullptr) { cudaStreamDestroy(stream); }
    if(!ok) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    const bool same = host == cpu && device == cpu;
    std::printf("%ux%u BC7 %s, %zu bytes. GPU host to host: %s. GPU device to device: %s.\n", width, height, slop::to_string(options.quality), size,
        host == cpu ? "same bytes as the CPU" : "DIFFERENT bytes from the CPU", device == cpu ? "same bytes as the CPU" : "DIFFERENT bytes from the CPU");
    return same ? 0 : 1;
}
