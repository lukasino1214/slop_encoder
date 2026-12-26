// The BC4 and BC5 encoder on CUDA (include/slop/bc45_cuda.hpp): the host's side. The kernels are in bc4_passes.cuh.

#include <slop/bc45_cuda.hpp>

#include "bc4_passes.cuh"

namespace slop::gpu {
    namespace {
        using namespace detail;
        using namespace detail::gpu;
        using namespace bc4::gpu;

        [[nodiscard]] auto channels_of(Format format) -> u32 { return format == Format::BC5_UNORM || format == Format::BC5_SNORM ? 2 : 1; }
        [[nodiscard]] auto valid(Format format) -> bool {
            return format == Format::BC4_UNORM || format == Format::BC4_SNORM || format == Format::BC5_UNORM || format == Format::BC5_SNORM;
        }

        // The scratch memory for n channels of blocks: Work's arrays from base (null: only the size).
        [[nodiscard]] auto lay_out(Tier tier, std::size_t n, u8* base, Work& work) -> std::size_t {
            Arena arena{base};
            place(arena, tier, n, work);
            return arena.bytes;
        }

        template<typename Layout>
        void launch(const Source& source, const Params& params, const Work& work, u8* out, int processors, cudaStream_t stream) {
            const dim3 groups = thread_groups(source.blocks);
            const dim3 group{thread_group};
            const Regions first = regions_of(0);
            if(params.tier == Tier::Realtime) {
                front_kernel<Layout, 0><<<groups, group, 0, stream>>>(source, params, work, first, out);
            } else if(params.tier == Tier::Fast) {
                front_kernel<Layout, 1><<<groups, group, 0, stream>>>(source, params, work, first, out);
            } else {
                front_kernel<Layout, 2><<<groups, group, 0, stream>>>(source, params, work, first, out);
                launch_later<Layout>(source, params, work, out, processors, stream);
            }
        }
    }

    auto Bc45Encoder::reserve(Format format, std::uint32_t width, std::uint32_t height, Tier tier, bool host) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        const u64 blocks = block_count(width, height);
        if(blocks == 0) { return Status::Ok; }
        Work work{};
        const std::size_t bytes = lay_out(tier, run_length(blocks) * channels_of(format), nullptr, work);
        return grow(scratch_, bytes) && (!host || reserve_host(format, PixelType::RGBA8_UNORM, width, height)) ? Status::Ok : Status::GpuError;
    }

    auto Bc45Encoder::encode_device(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        if(const Status s = check(format, surface, out.size()); s != Status::Ok) { return s; }
        if(!find_processors()) { return Status::GpuError; }
        const bool snorm = format == Format::BC4_SNORM || format == Format::BC5_SNORM;
        const Params params{.max_value = snorm ? 254 : 255, .snorm = snorm, .tier = make_settings(options).tier};
        const u32 channels = channels_of(format);
        const u64 blocks = block_count(surface.width, surface.height);
        const std::size_t run = run_length(blocks);
        (void)cudaGetLastError();  // only a launch's own error counts below
        Work work{};
        if(const std::size_t bytes = lay_out(params.tier, run * channels, nullptr, work); bytes != 0) {
            if(!grow(scratch_, bytes)) { return Status::GpuError; }
            (void)lay_out(params.tier, run * channels, static_cast<u8*>(scratch_.data), work);
        }
        for(u64 first = 0; first < blocks; first += run) {
            const Source source = source_of(surface, first, run);
            u8* dst = out.data() + static_cast<std::size_t>(first) * 8 * channels;
            if(work.header != nullptr && failed(cudaMemsetAsync(work.header, 0, sizeof(Header), stream))) { return Status::GpuError; }
            if(channels == 2) {
                launch<Packed<2>>(source, params, work, dst, processors_, stream);
            } else {
                launch<Packed<1>>(source, params, work, dst, processors_, stream);
            }
            if(failed(cudaGetLastError())) { return Status::GpuError; }
        }
        return Status::Ok;
    }

    auto Bc45Encoder::encode(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        if(const Status s = check(format, surface, out.size()); s != Status::Ok) { return s; }
        Surface device;
        std::span<std::uint8_t> blocks;
        Status status = upload(format, surface, device, blocks);
        if(status == Status::Ok) { status = encode_device(format, device, blocks, options, stream_); }
        return download(blocks, out, status);
    }
}
