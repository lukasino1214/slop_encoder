// The BC1 encoder on CUDA (include/slop/bc1_cuda.hpp): the host's side. The kernels are in bc1_passes.cuh.

#include <slop/bc1_cuda.hpp>

#include "bc1_passes.cuh"

namespace slop::gpu {
    namespace {
        using namespace detail;
        using namespace detail::gpu;
        using namespace bc1::gpu;

        // The scratch memory for n blocks: Work's arrays from base (null: only the size). (151 MB for a whole run of run_blocks
        // blocks at Production.)
        [[nodiscard]] auto lay_out(Tier tier, std::size_t n, u8* base, Work& work) -> std::size_t {
            Arena arena{base};
            place_front(arena, tier, n, work);
            place_later(arena, tier, n, Kind::opaque, work);
            return arena.bytes;
        }

        template<bool Integer, Kind K>
        void launch(const Source& source, const Params& params, const Work& work, u8* out, int processors, cudaStream_t stream) {
            const dim3 groups = thread_groups(source.blocks);
            const dim3 group{thread_group};
            if(params.tier == Tier::Realtime) {
                front_kernel<Integer, K, 0><<<groups, group, 0, stream>>>(source, params, work, out);
            } else if(params.tier == Tier::Fast) {
                front_kernel<Integer, K, 1><<<groups, group, 0, stream>>>(source, params, work, out);
            } else {
                front_kernel<Integer, K, 2><<<groups, group, 0, stream>>>(source, params, work, out);
                launch_later<Integer, K>(source, params, work, out, processors, stream);
            }
        }
    }

    auto Bc1Encoder::reserve(std::uint32_t width, std::uint32_t height, Tier tier, bool host) noexcept -> Status {
        const u64 blocks = block_count(width, height);
        if(blocks == 0) { return Status::Ok; }
        Work work{};
        return grow(scratch_, lay_out(tier, run_length(blocks), nullptr, work)) && (!host || reserve_host(Format::BC1, PixelType::RGBA8_UNORM, width, height)) ? Status::Ok : Status::GpuError;
    }

    auto Bc1Encoder::encode_device(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status {
        if(const Status s = check(Format::BC1, surface, out.size()); s != Status::Ok) { return s; }
        if(!find_processors()) { return Status::GpuError; }
        const Params params = make_gpu_params(options, false);
        const u64 blocks = block_count(surface.width, surface.height);
        const std::size_t run = run_length(blocks);
        Work work{};
        if(const std::size_t bytes = lay_out(params.tier, run, nullptr, work); bytes != 0) {
            if(!grow(scratch_, bytes)) { return Status::GpuError; }
            (void)lay_out(params.tier, run, static_cast<u8*>(scratch_.data), work);
        }

        (void)cudaGetLastError();  // only a launch's own error counts below
        for(u64 first = 0; first < blocks; first += run) {
            const Source source = source_of(surface, first, run);
            u8* dst = out.data() + static_cast<std::size_t>(first) * 8;
            work.capacity = source.blocks;
            if(work.header != nullptr && failed(cudaMemsetAsync(work.header, 0, sizeof(Header), stream))) { return Status::GpuError; }
            const auto start = [&]<bool Integer>(std::bool_constant<Integer>) {
                if(params.alpha_threshold > 0) {
                    launch<Integer, Kind::transparent>(source, params, work, dst, processors_, stream);
                } else {
                    launch<Integer, Kind::opaque>(source, params, work, dst, processors_, stream);
                }
            };
            if(params.integer_weights) {
                start(std::true_type{});
            } else {
                start(std::false_type{});
            }
            if(failed(cudaGetLastError())) { return Status::GpuError; }
        }
        return Status::Ok;
    }

    auto Bc1Encoder::encode(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options) noexcept -> Status {
        if(const Status s = check(Format::BC1, surface, out.size()); s != Status::Ok) { return s; }
        Surface device;
        std::span<std::uint8_t> blocks;
        Status status = upload(Format::BC1, surface, device, blocks);
        if(status == Status::Ok) { status = encode_device(device, blocks, options, stream_); }
        return download(blocks, out, status);
    }
}
