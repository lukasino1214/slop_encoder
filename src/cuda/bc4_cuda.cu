// The BC4 and BC5 encoder on CUDA (include/slop/bc45_cuda.hpp): the channel encoder of src/bc4_kernel.hpp, with the same
// bytes. BC5 is two channels coded each by itself, so all of it works on channels of blocks.
//
//   front    every block, one per thread, both channels: Realtime and Fast. The only pass of these tiers. For the slower ones
//            it stores the channels that have no error left, and lists the others with their values and best pairs, and with
//            the region to search first.
//   regions  Balanced and up, once per stage: the region search (bc4_search.cuh), one region of a channel per warp.
//   slow     the same for the channels with 0 or max values and a few others, which take longer: all regions of the stage.
//   refine   then least squares and the hill climb, one channel of a block per thread. It writes the next stage's regions; the
//            last stage's stores the blocks.
//
// The lists' lengths stay on the device: a pass is launched for as many entries as there could be, and threads past the end
// return at once, so nothing waits for the host. The order of the lists varies from run to run; the bytes do not depend on
// it.

#include <slop/bc45_cuda.hpp>

#include "bc4_block.cuh"
#include "bc4_search.cuh"
#include "common.cuh"

namespace slop::gpu {
    namespace {
        using namespace detail;
        using namespace detail::gpu;
        using namespace bc4::gpu;
        using bc4::Region;

        // A stage's regions (bc4_tuning.hpp): of the 8-value mode, and of the 6-value mode with and without 0 or max values.
        struct Regions {
            Region eight;
            Region extreme;
            Region other;
        };
        [[nodiscard]] auto regions_of(u32 stage) -> Regions { return {bc4::regions[stage][0], bc4::regions[stage][1], bc4::regions[stage][2]}; }

        struct Header {
            u32 count;         // channels of blocks in the list
            u32 slow[3];       // per stage: how many of them take the slow pass
            u32 next[3];       // per stage: where the search goes on
            u32 next_slow[3];  // and the slow pass
        };

        // The working memory: the list of the channels of blocks that still have an error.
        struct Work {
            Header* header;
            u32* id;        // the block's number in the run * channels + the channel
            uint4* values;  // ascending, a byte each
            uint4* state;   // the best pairs (Channel::save); w: whether the block is stored
            Job* jobs;      // the regions to search: one per entry at the first stage, then one per entry and mode, first those of
                            // the 8-value mode. The search puts what it finds in x.
            u32* slow;      // the entries that take the slow pass
        };

        // Writes a stage's regions for entry `at`, or lists it for the slow pass. The channel's values are lo to hi.
        template<bool First>
        SLOP_GPU void plan(const Work& work, u32 entries, u32 stage, const Regions& regions, const Channel& channel, i32 lo, i32 hi, u32 at, bool wanted) {
            const i32 distance = min(lo, channel.p.max_value - hi);
            // The first stage's 6-value search is for blocks with 0 or max values alone.
            const bool slow = wanted && (First ? distance == 0 : to_float(distance * distance) < channel.best6.error);
            if(wanted) {
                Job job = make_uint2(0, 0);
                if(!slow) { job = make_job(true, area_of<true>(channel, regions.eight, lo, hi, channel.best8.error), channel.best8.error); }
                work.jobs[at] = job;
                if constexpr(!First) {
                    if(!slow) { job = make_job(false, area_of<false>(channel, regions.other, lo, hi, channel.best6.error), channel.best6.error); }
                    work.jobs[entries + at] = job;
                }
            }
            const u32 k = append(&work.header->slow[stage], slow);
            if(slow) { work.slow[k] = at; }
        }

        // Depth: 0 Realtime, 1 Fast, 2 the slower tiers.
        template<u32 Channels, u32 Depth>
        __global__ void front_kernel(Source source, Params params, Work work, Regions regions, u8* out) {
            const u32 b = blockIdx.x * blockDim.x + threadIdx.x;
            if(b >= source.blocks) { return; }
            u32 pixels[16];
            load_block(source, b, pixels);
            if(params.snorm) {
#pragma unroll
                for(u32& pixel : pixels) { pixel = snorm_values(pixel); }
            }
#pragma unroll 1
            for(u32 k = 0; k < Channels; ++k) {
                Channel channel{params};
                channel.load(pixels, k);
                channel.realtime();
                if constexpr(Depth >= 1) {
                    if(channel.alive()) { channel.fast(); }
                }
                const bool listed = Depth >= 2 && channel.alive();
                if(!listed) { store_block(out, b * Channels + k, channel.store()); }
                if constexpr(Depth >= 2) {
                    const u32 at = append(&work.header->count, listed);
                    i32 lo = 0;
                    i32 hi = 0;
                    if(listed) {
                        work.id[at] = b * Channels + k;
                        work.state[at] = channel.save();
                        const uint4 values = channel.sort();
                        work.values[at] = values;
                        lo = static_cast<i32>(values.x & 0xFFu);
                        hi = static_cast<i32>(values.w >> 24);
                    }
                    plan<true>(work, 0, 0, regions, channel, lo, hi, at, listed);
                }
            }
        }

        // The regions of a stage. A warp takes 32 at a time.
        template<bool First>
        __global__ void regions_kernel(Params params, Work work, u32 stage, u32 entries, Regions before) {
            __shared__ Shared shared;
            const u32 lane = threadIdx.x & 31u;
            const Search<false, !First> search{shared, lane, params.max_value};
            const u32 count = work.header->count;
            const u32 end = First ? count : 2 * count;
            for(u32 first = take(&work.header->next[stage], 32); first < end; first = take(&work.header->next[stage], 32)) {
                const u32 k = first + lane;
                const u32 at = k < count ? k : k - count;
                Job* job = &work.jobs[k < count ? k : entries + at];
                const Job region = k < end ? *job : make_uint2(0, 0);
                search.run(search.load(region.y != 0 ? work.values[at] : make_uint4(0, 0, 0, 0), region, before.eight, before.other));
                if(region.y != 0) { job->x = shared.best[lane]; }
                __syncwarp();
            }
        }

        // The same for the blocks that need the slow search.
        template<bool First>
        __global__ void slow_kernel(Params params, Work work, u32 stage, Regions regions) {
            __shared__ Shared shared;
            const u32 lane = threadIdx.x & 31u;
            const u32 count = work.header->slow[stage];
            for(u32 k = take(&work.header->next_slow[stage], 1); k < count; k = take(&work.header->next_slow[stage], 1)) {
                const u32 at = work.slow[k];
                Channel channel{params};
                channel.restore(work.state[at]);
                const uint4 values = work.values[at];
                channel.load(values);
                const auto lo = static_cast<i32>(values.x & 0xFFu);
                const auto hi = static_cast<i32>(values.w >> 24);
                const SlowSearch search{shared, lane, values};
                search.region<true>(lo, hi, regions.eight, channel);
                const bool extreme = lo == 0 || hi == params.max_value;
                // (Balanced tries only one pair without 0 and max values: refine_kernel does.)
                if(!First || extreme) { search.regions6(extreme ? regions.extreme : regions.other, channel); }
                if(lane == 0) { work.state[at] = channel.save(); }
                __syncwarp();
            }
        }

        // The rest of a stage; then the next one's regions, or for the last stage the blocks.
        template<u32 Channels, bool First, bool Last>
        __global__ void refine_kernel(Source source, Params params, Work work, u32 stage, u32 entries, Regions next, u8* out) {
            const u32 at = blockIdx.x * blockDim.x + threadIdx.x;
            if(at >= work.header->count) { return; }
            const uint4 state = work.state[at];
            if(!First && state.w != 0) { return; }
            Channel channel{params};
            channel.restore(state);
            channel.load(work.values[at]);
            const i32 lo = to_int(channel.biased[0]);
            const i32 hi = to_int(channel.biased[15]);
            const Job eight = work.jobs[at];
            if(eight.y != 0) { judge_found(channel, true, eight.x); }
            if constexpr(First) {
                if(lo != 0 && hi != params.max_value && channel.alive()) { channel.consider(lo, hi); }
            } else {
                const Job six = work.jobs[entries + at];
                if(six.y != 0) { judge_found(channel, false, six.x); }
            }
            channel.refine_modes();
            if constexpr(!First) { channel.hill_climb(); }
            const bool done = Last || !channel.alive();
            if constexpr(!Last) {
                uint4 saved = channel.save();
                saved.w = done ? 1 : 0;
                work.state[at] = saved;
                if(done) {
                    work.jobs[at] = make_uint2(0, 0);
                    work.jobs[entries + at] = make_uint2(0, 0);
                }
                plan<false>(work, entries, stage + 1, next, channel, lo, hi, at, !done);
            }
            if(done) {
                const u32 id = work.id[at];
                u32 pixels[16];
                load_block(source, id / Channels, pixels);
                if(params.snorm) {
#pragma unroll
                    for(u32& pixel : pixels) { pixel = snorm_values(pixel); }
                }
                channel.load(pixels, id % Channels);
                store_block(out, id, channel.store());
            }
        }

        [[nodiscard]] auto channels_of(Format format) -> u32 { return format == Format::BC5_UNORM || format == Format::BC5_SNORM ? 2 : 1; }
        [[nodiscard]] auto valid(Format format) -> bool {
            return format == Format::BC4_UNORM || format == Format::BC4_SNORM || format == Format::BC5_UNORM || format == Format::BC5_SNORM;
        }

        // The scratch memory for n channels of blocks: Work's arrays from base (null: only the size).
        [[nodiscard]] auto lay_out(Tier tier, std::size_t n, u8* base, Work& work) -> std::size_t {
            Arena arena{base};
            if(tier >= Tier::Balanced) {
                arena.place(work.header, 1);
                arena.place(work.id, n);
                arena.place(work.values, n);
                arena.place(work.state, n);
                arena.place(work.jobs, tier == Tier::Balanced ? n : 2 * n);
                arena.place(work.slow, n);
            }
            return arena.bytes;
        }

        template<u32 Channels>
        void launch(const Source& source, const Params& params, const Work& work, u8* out, int processors, cudaStream_t stream) {
            const dim3 group{128};
            const auto groups = [](std::size_t threads) { return dim3{static_cast<u32>((threads + 127) / 128)}; };
            const Tier tier = params.tier;
            const Regions first = regions_of(0);
            if(tier == Tier::Realtime) {
                front_kernel<Channels, 0><<<groups(source.blocks), group, 0, stream>>>(source, params, work, first, out);
                return;
            }
            if(tier == Tier::Fast) {
                front_kernel<Channels, 1><<<groups(source.blocks), group, 0, stream>>>(source, params, work, first, out);
                return;
            }
            front_kernel<Channels, 2><<<groups(source.blocks), group, 0, stream>>>(source, params, work, first, out);
            // The search: warps that take entries until the list is empty, as many as the processors have slots for.
            constexpr u32 warp_slots = 48;
            const u32 entries = source.blocks * Channels;
            const dim3 warp{32};
            const auto warps = [&](u32 jobs) { return dim3{std::min(jobs, static_cast<u32>(processors) * warp_slots)}; };
            const auto refine = [&](auto* kernel, u32 stage) { kernel<<<groups(entries), group, 0, stream>>>(source, params, work, stage, entries, regions_of(std::min(stage + 1, 2u)), out); };
            const u32 stages = tier == Tier::Balanced ? 1 : (tier == Tier::High ? 2 : 3);
            for(u32 stage = 0; stage < stages; ++stage) {
                const bool last = stage + 1 == stages;
                if(stage == 0) {
                    regions_kernel<true><<<warps(entries), warp, 0, stream>>>(params, work, stage, entries, regions_of(0));
                    slow_kernel<true><<<warps(entries), warp, 0, stream>>>(params, work, stage, regions_of(stage));
                    refine(last ? refine_kernel<Channels, true, true> : refine_kernel<Channels, true, false>, stage);
                } else {
                    regions_kernel<false><<<warps(2 * entries), warp, 0, stream>>>(params, work, stage, entries, regions_of(stage - 1));
                    slow_kernel<false><<<warps(entries), warp, 0, stream>>>(params, work, stage, regions_of(stage));
                    refine(last ? refine_kernel<Channels, false, true> : refine_kernel<Channels, false, false>, stage);
                }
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
                launch<2>(source, params, work, dst, processors_, stream);
            } else {
                launch<1>(source, params, work, dst, processors_, stream);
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
