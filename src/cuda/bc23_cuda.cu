// The BC2 and BC3 encoder on CUDA (include/slop/bc23_cuda.hpp). A block is 8 bytes of alpha and 8 bytes of colours, coded each
// by itself: BC2's alpha has 4 bits per pixel, BC3's is a BC4 block, and the colours are a BC1 block that is always read in the
// 4-colour mode. So these are the passes of BC1 (bc1_passes.cuh) and BC4 (bc4_passes.cuh) with other places for their blocks,
// behind a front pass of their own, which loads the pixels once for both halves:
//
//   Realtime, Fast   the front pass codes and stores whole blocks.
//   Balanced and up  it stores the halves that are done, and lists the others. The passes for the lists of alphas follow, then
//                    those for the lists of colours.

#include <slop/bc23_cuda.hpp>

#include "bc1_passes.cuh"
#include "bc4_passes.cuh"

namespace slop::gpu {
    namespace {
        using namespace detail;
        using namespace detail::gpu;
        namespace colour = detail::bc1::gpu;
        namespace alpha = detail::bc4::gpu;

        [[nodiscard]] auto valid(Format format) -> bool { return format == Format::BC2 || format == Format::BC3; }

        // The working memory of the slower tiers. The alphas' (of BC3) is where the colours' passes after the front pass have
        // theirs, as these only start when the alphas are done.
        struct Work {
            colour::Work colours;
            alpha::Work alphas;
        };

        // The scratch memory for n blocks: Work's arrays from base (null: only the size). (143 MB for a whole run of run_blocks
        // blocks at Production.)
        [[nodiscard]] auto lay_out(Format format, Tier tier, std::size_t n, u8* base, Work& work) -> std::size_t {
            Arena front{base};
            colour::place_front(front, tier, n, work.colours);
            Arena later = front;
            colour::place_later(later, tier, n, colour::Kind::half, work.colours);
            Arena alphas = front;
            if(format == Format::BC3) { alpha::place(alphas, tier, n, work.alphas); }
            return std::max(later.bytes, alphas.bytes);
        }

        // BC2's alpha: (a + 8) / 17 in 4 bits, the first pixel's lowest.
        constexpr u32 seventeenth = 241;  // of 4096
        static_assert([] {
            for(u32 a = 0; a < 256; ++a) {
                if((a + 8) * seventeenth >= 65536 || ((a + 8) * seventeenth) >> 12 != (a + 8) / 17) { return false; }
            }
            return true;
        }());
        [[nodiscard]] SLOP_GPU auto explicit_alpha(const u32 (&pixels)[16]) -> uint2 {
            u32 words[2] = {0, 0};
#pragma unroll
            for(u32 i = 0; i < 8; ++i) {
                // Pixels k and k + 4 of a half, in the halves of a word.
                const u32 k = i % 4;
                const u32* half = &pixels[i / 4 * 8];
                const u32 two = (half[k] >> 24) | ((half[k + 4] >> 8) & 0x00FF0000u);
                const u32 scaled = two * seventeenth + 0x00080008u * seventeenth;
                words[i / 4] |= (scaled >> (12 - 4 * k)) & (0x000F000Fu << (4 * k));
            }
            return make_uint2(words[0], words[1]);
        }

        // Depth: 0 Realtime, 1 Fast, 2 the slower tiers. Both halves would take about 250 registers, which leaves 8 warps at a time on
        // a processor. With 168 there are 12, which makes the two short front passes 2 to 9 % faster, but the long one up to 5 %
        // slower. (A front pass for each half, loading the pixels twice, is never faster and up to 23 % slower.)
        template<Format F, bool Integer, u32 Depth>
        __global__ __maxnreg__(Depth < 2 ? 168 : 255) void front_kernel(Source source, colour::Params params, Work work, alpha::Regions regions, u8* out) {
            const u32 b = blockIdx.x * blockDim.x + threadIdx.x;
            if(b >= source.blocks) { return; }
            u32 pixels[16];
            load_block(source, b, pixels);
            uint2 first = make_uint2(0, 0);
            if constexpr(F == Format::BC2) {
                first = explicit_alpha(pixels);
                if constexpr(Depth >= 2) { store_block(out, 2 * b, first); }
            } else {
                const alpha::Params alpha_params{.max_value = 255, .snorm = false, .tier = Tier::Realtime};  // (the kernels do not read the tier)
                alpha::Channel channel{alpha_params};
                channel.load(pixels, 3);
                alpha::front<Depth>(channel);
                if constexpr(Depth >= 2) {
                    alpha::store_or_list<alpha::AlphaHalf>(channel, work.alphas, regions, b, out);
                } else {
                    first = channel.store();
                }
            }
            colour::Block<Integer, colour::Kind::half> block{params, pixels};
            colour::front<Depth>(block);
            if constexpr(Depth >= 2) {
                colour::store_or_list(block, params, work.colours, b, out);
            } else {
                const uint2 second = block.store();
                store_block(out, b, make_uint4(first.x, first.y, second.x, second.y));
            }
        }

        template<Format F, bool Integer>
        void launch(const Source& source, const colour::Params& params, const Work& work, u8* out, int processors, cudaStream_t stream) {
            const dim3 groups = thread_groups(source.blocks);
            const dim3 group{thread_group};
            const alpha::Regions first = alpha::regions_of(0);
            if(params.tier == Tier::Realtime) {
                front_kernel<F, Integer, 0><<<groups, group, 0, stream>>>(source, params, work, first, out);
            } else if(params.tier == Tier::Fast) {
                front_kernel<F, Integer, 1><<<groups, group, 0, stream>>>(source, params, work, first, out);
            } else {
                front_kernel<F, Integer, 2><<<groups, group, 0, stream>>>(source, params, work, first, out);
                if constexpr(F == Format::BC3) {
                    const alpha::Params alpha_params{.max_value = 255, .snorm = false, .tier = params.tier};
                    alpha::launch_later<alpha::AlphaHalf>(source, alpha_params, work.alphas, out, processors, stream);
                }
                colour::launch_later<Integer, colour::Kind::half>(source, params, work.colours, out, processors, stream);
            }
        }
    }

    auto Bc23Encoder::reserve(Format format, std::uint32_t width, std::uint32_t height, Tier tier, bool host) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        const u64 blocks = block_count(width, height);
        if(blocks == 0) { return Status::Ok; }
        Work work{};
        const std::size_t bytes = lay_out(format, tier, run_length(blocks), nullptr, work);
        return grow(scratch_, bytes) && (!host || reserve_host(format, PixelType::RGBA8_UNORM, width, height)) ? Status::Ok : Status::GpuError;
    }

    auto Bc23Encoder::encode_device(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        if(const Status s = check(format, surface, out.size()); s != Status::Ok) { return s; }
        if(!find_processors()) { return Status::GpuError; }
        const colour::Params params = colour::make_gpu_params(options, true);
        const u64 blocks = block_count(surface.width, surface.height);
        const std::size_t run = run_length(blocks);
        Work work{};
        if(const std::size_t bytes = lay_out(format, params.tier, run, nullptr, work); bytes != 0) {
            if(!grow(scratch_, bytes)) { return Status::GpuError; }
            (void)lay_out(format, params.tier, run, static_cast<u8*>(scratch_.data), work);
        }

        (void)cudaGetLastError();  // only a launch's own error counts below
        for(u64 first = 0; first < blocks; first += run) {
            const Source source = source_of(surface, first, run);
            u8* dst = out.data() + static_cast<std::size_t>(first) * 16;
            work.colours.capacity = source.blocks;
            if(work.colours.header != nullptr && failed(cudaMemsetAsync(work.colours.header, 0, sizeof(colour::Header), stream))) { return Status::GpuError; }
            if(work.alphas.header != nullptr && failed(cudaMemsetAsync(work.alphas.header, 0, sizeof(alpha::Header), stream))) { return Status::GpuError; }
            const auto start = [&]<bool Integer>(std::bool_constant<Integer>) {
                if(format == Format::BC2) {
                    launch<Format::BC2, Integer>(source, params, work, dst, processors_, stream);
                } else {
                    launch<Format::BC3, Integer>(source, params, work, dst, processors_, stream);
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

    auto Bc23Encoder::encode(Format format, const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options) noexcept -> Status {
        if(!valid(format)) { return Status::InvalidFormat; }
        if(const Status s = check(format, surface, out.size()); s != Status::Ok) { return s; }
        Surface device;
        std::span<std::uint8_t> blocks;
        Status status = upload(format, surface, device, blocks);
        if(status == Status::Ok) { status = encode_device(format, device, blocks, options, stream_); }
        return download(blocks, out, status);
    }
}
