// The BC6H encoder on CUDA (include/slop/bc6h_cuda.hpp), the host's side. The passes are in bc6h_passes.cuh.

#include <slop/bc6h_cuda.hpp>

#include "bc6h_passes.cuh"

namespace slop::detail::bc6h::gpu {
    extern template void launch<false, false>(const Source&, const KernelParams&, const Work&, u8*, int, cudaStream_t);
    extern template void launch<false, true>(const Source&, const KernelParams&, const Work&, u8*, int, cudaStream_t);
    extern template void launch<true, false>(const Source&, const KernelParams&, const Work&, u8*, int, cudaStream_t);
    extern template void launch<true, true>(const Source&, const KernelParams&, const Work&, u8*, int, cudaStream_t);
}

namespace slop::gpu {
    namespace {
        using namespace detail;
        using namespace detail::gpu;
        using namespace bc6h::gpu;
        using namespace bc6h::tuning;
        using bc6h::KernelParams;

        [[nodiscard]] auto valid(Format format) -> bool { return format == Format::BC6H_UF16 || format == Format::BC6H_SF16; }

        // Production keeps much more for a block, and takes shorter runs instead.
        [[nodiscard]] auto run_of(Tier tier, u64 blocks) -> std::size_t { return static_cast<std::size_t>(std::min<u64>(blocks, tier == Tier::Production ? run_blocks / 4 : run_blocks)); }

        // The scratch memory for n blocks: Work's arrays from base (null: only the size).
        [[nodiscard]] auto lay_out(Tier tier, std::size_t n, u8* base, Work& work) -> std::size_t {
            Arena arena{base};
            if(tier >= Tier::Balanced) {
                arena.place(work.header, 1);
                arena.place(work.id, n);
                arena.place(work.order, n);
                arena.place(work.one, n);
                arena.place(work.one_meta, n);
                arena.place(work.two, 2 * n * (tier == Tier::Production ? production_shapes : (tier == Tier::High ? 2 : 1)));
            }
            if(tier >= Tier::High) {
                arena.place(work.climb1, n);
                arena.place(work.climb2, 2 * n);
                arena.place(work.climb3, 2 * n);
            }
            if(tier >= Tier::Production) {
                arena.place(work.error, n * production_shapes);
                arena.place(work.picks, n);
            }
            return arena.bytes;
        }
    }

    auto Bc6hEncoder::reserve(Format format, PixelType type, std::uint32_t width, std::uint32_t height, Tier tier, bool host) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        if(static_cast<u32>(type) > static_cast<u32>(PixelType::RGBA32_FLOAT) || !accepts(format, type)) { return Status::UnsupportedPixelType; }
        const u64 blocks = block_count(width, height);
        if(blocks == 0) { return Status::Ok; }
        std::size_t bytes = 0;
        for(const Tier t : {Tier::Balanced, Tier::High, Tier::Production}) {
            Work work{};
            if(t <= tier) { bytes = std::max(bytes, lay_out(t, run_of(t, blocks), nullptr, work)); }
        }
        return grow(scratch_, bytes) && (!host || reserve_host(format, type, width, height)) ? Status::Ok : Status::GpuError;
    }

    auto Bc6hEncoder::encode_device(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        if(const Status s = check(format, surface, out.size()); s != Status::Ok) { return s; }
        if(!find_processors()) { return Status::GpuError; }
        const Settings settings = make_settings(options);
        const KernelParams params =
            bc6h::kernel_params({.is_signed = format == Format::BC6H_SF16, .tier = settings.tier, .weights = {settings.weights.w[0], settings.weights.w[1], settings.weights.w[2]}});
        const u64 blocks = block_count(surface.width, surface.height);
        const std::size_t run = run_of(params.tier, blocks);
        (void)cudaGetLastError();  // only a launch's own error counts below
        Work work{};
        if(const std::size_t bytes = lay_out(params.tier, run, nullptr, work); bytes != 0) {
            if(!grow(scratch_, bytes)) { return Status::GpuError; }
            (void)lay_out(params.tier, run, static_cast<u8*>(scratch_.data), work);
        }
        for(u64 first = 0; first < blocks; first += run) {
            const Source source = source_of(surface, first, run);
            u8* dst = out.data() + static_cast<std::size_t>(first) * 16;
            work.entries = source.blocks;
            if(work.header != nullptr && failed(cudaMemsetAsync(work.header, 0, sizeof(Header), stream))) { return Status::GpuError; }
            const auto start = [&]<bool Signed>(std::bool_constant<Signed>) {
                if(params.weighted) {
                    launch<Signed, true>(source, params, work, dst, processors_, stream);
                } else {
                    launch<Signed, false>(source, params, work, dst, processors_, stream);
                }
            };
            if(params.is_signed) {
                start(std::true_type{});
            } else {
                start(std::false_type{});
            }
            if(failed(cudaGetLastError())) { return Status::GpuError; }
        }
        return Status::Ok;
    }

    auto Bc6hEncoder::encode(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        if(const Status s = check(format, surface, out.size()); s != Status::Ok) { return s; }
        Surface device;
        std::span<std::uint8_t> blocks;
        Status status = upload(format, surface, device, blocks);
        if(status == Status::Ok) { status = encode_device(format, device, blocks, options, stream_); }
        return download(blocks, out, status);
    }
}
