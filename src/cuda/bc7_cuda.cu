// The BC7 encoder on CUDA (include/slop/bc7_cuda.hpp): the host's side, with the order of the passes (bc7_passes.cuh).

#include <slop/bc7_cuda.hpp>

#include "bc7_passes.cuh"

namespace slop::detail::bc7::gpu {
    SLOP_BC7_STEPS(extern, true)
    SLOP_BC7_STEPS(extern, false)
    SLOP_BC7_REFINE(extern, true)
    SLOP_BC7_REFINE(extern, false)
    SLOP_BC7_CLIMBS(extern, true)
    SLOP_BC7_CLIMBS(extern, false)

    // ---- The best modes ----

    // Puts the results of the last `merged` modes together (after refine or climb, which leave that to this pass); then sorts the modes by
    // their error, and queues the block for the best `count` of them. For climbs it leaves out the candidates that are at a summit.
    __global__ void select_kernel(Work work, u32 merged, u32 round, u32 count, bool climbs, bool pairs, bool only_fast) {
        const u32 thread = blockIdx.x * blockDim.x + threadIdx.x;
        const u32 klass = thread >= work.entries ? other_class : opaque_class;
        const u32 k = klass == other_class ? thread - work.entries : thread;
        const bool valid = thread < 2 * work.entries && k < work.header->open[klass];
        u32 id = 0;
        u32 state = 0;
        f32 best = 0.0f;
        u32 order = 0;
        f32 error[mode_count];
        if(valid) {
            id = listed(work, klass, k);
            state = work.state[id];
            best = work.error[id];
#pragma unroll
            for(u32 m = 0; m < mode_count; ++m) { error[m] = work.mode_error[slot_of(work, m, id)]; }
            if(merged != 0 && best > 0.0f) {
                const u32 last = work.order[id];
#pragma unroll 1
                for(u32 r = 0; r < merged; ++r) {
                    const u32 mode = (last >> (4 * r)) & 15u;
                    const f32 e = work.mode_error[slot_of(work, mode, id)];
                    if(e < best) {
                        best = e;
                        state = (state & ~state_mode) | mode;
                    }
                }
                work.error[id] = best;
                work.state[id] = state;
            }
            // Each mode's place: how many come before it. (Of equal errors the lower mode does.)
#pragma unroll
            for(u32 m = 0; m < mode_count; ++m) {
                u32 place = 0;
#pragma unroll
                for(u32 o = 0; o < mode_count; ++o) {
                    if(o != m) { place += (o < m ? error[o] <= error[m] : error[o] < error[m]) ? 1u : 0u; }
                }
                order |= m << (4 * place);
            }
            work.order[id] = order;
        }
        const bool wanted = valid && best > 0.0f && (!only_fast || (state & state_fast) != 0);
#pragma unroll 1
        for(u32 r = 0; r < count; ++r) {
            const u32 mode = (order >> (4 * r)) & 7u;
            bool queued = wanted;
            if(queued) {
                const f32 e = work.mode_error[slot_of(work, mode, id)];
                queued = e < no_error && e > 0.0f;
                if(queued && climbs && !pairs) { queued = (work.slots[2 * slot_of(work, mode, id)].x & summit_bit) == 0; }
            }
#pragma unroll 1
            for(u32 c = 0; c < class_count; ++c) {
#pragma unroll 1
                for(u32 m = 0; m < mode_count; ++m) {
                    const bool own = queued && c == klass && m == mode;
                    if(!__any_sync(__activemask(), own)) { continue; }
                    const u32 at = append(&work.header->queued[round][c][m], own);
                    if(own) { queue_at(work, c, m, at) = id | (r << 20); }
                }
            }
        }
    }

    // ---- The blocks ----

    __global__ void store_kernel(Work work, u8* out) {
        const u32 thread = blockIdx.x * blockDim.x + threadIdx.x;
        const u32 klass = thread >= work.entries ? other_class : opaque_class;
        const u32 k = klass == other_class ? thread - work.entries : thread;
        if(thread >= 2 * work.entries || k >= work.header->open[klass]) { return; }
        const u32 id = listed(work, klass, k);
        store_block(out, id, write_block(load_slot(work, work.state[id] & state_mode, id)));
    }

    // ---- An encode of a run of blocks, queued on the stream ----

    // The steps of a stage for one class of blocks, in order.
    struct Steps {
        std::array<Step, 8> step = {};
        u32 count = 0;
        void add(Kind kind, Step s) {
            s.kind = kind;
            step[count++] = s;
        }
    };

    // The CPU encoder's stages (its stage_realtime() and so on), for one class of blocks. Modes that are not allowed have no steps.
    template<bool Opaque>
    struct Stages {
        const KernelParams& params;

        [[nodiscard]] auto allowed(u32 mode) const -> bool { return ((params.mask >> mode) & 1u) != 0; }
        void part(Steps& to, u32 mode, const Step& step) const {
            constexpr std::array kinds = {Kind::Part0, Kind::Part1, Kind::Part2, Kind::Part3, Kind::None, Kind::None, Kind::None, Kind::Part7};
            if(allowed(mode)) { to.add(kinds[mode], step); }
        }
        void split(Steps& to, const Step& step) const {
            const u32 can = every_rotation((allowed(5) ? split_five : 0u) | (allowed(4) ? split_four | split_four_other : 0u));
            if((step.set & can) != 0) { to.add(Kind::Split, step); }
        }
        [[nodiscard]] auto rank_two() const -> Kind { return params.tier >= Tier::High ? Kind::RankTwoMore : Kind::RankTwo; }

        // The mode Realtime falls back to, when none of those it tries is allowed; 8: some is.
        [[nodiscard]] auto fallback() const -> u32 {
            if(Opaque ? allowed(6) || allowed(4) || allowed(1) : allowed(6) || allowed(5) || allowed(7)) { return 8; }
            for(const u32 mode : fallback_order) {
                if(allowed(mode)) { return mode; }
            }
            return 8;
        }

        void realtime(Steps& to) const {
            constexpr f32 gate45 = realtime_gate45 * 16.0f;
            constexpr f32 gate1 = realtime_gate1 * 16.0f;
            constexpr f32 gate7 = realtime_gate7 * 16.0f;
            split(to, Opaque ? Step{.gate = gate45, .set = split_four | split_four_other, .stray = true} : Step{.set = split_five});
            const u32 mode = Opaque ? 1 : 7;
            const f32 gate = Opaque ? gate1 : gate7;
            if(allowed(mode)) {
                to.add(rank_two(), {.last = realtime_rank, .gate = gate});
                part(to, mode, {.last = 1, .gate = gate, .skip = fast_skip});
            }
            const u32 other = fallback();
            if(other == 4 || other == 5) {
                split(to, {.set = other == 5 ? split_five : split_four});
            } else if(other < 8) {
                to.add(subsets_of[other] == 3 ? Kind::RankThree : rank_two(), {.last = other == 0 ? 16u : 64u});
                part(to, other, {.last = 1, .skip = fast_skip});
            }
        }
        // The modes the best candidate may have after that.
        [[nodiscard]] auto realtime_modes() const -> u32 {
            const u32 other = fallback();
            return other < 8 ? 1u << other : params.mask & (Opaque ? 0x52u : 0xE0u);
        }

        void fast(Steps& to) const {
            const bool more = params.tier > Tier::Fast;
            // The ranking does for Balanced as well, which works on the other blocks, too. (After a fallback to mode 3 the CPU encoder
            // has ranked all partitions.)
            const u32 parts = Opaque && fallback() == 3 ? 64u : fast_rank2_parts;
            if(Opaque ? allowed(1) || allowed(3) : allowed(7) || (more && (allowed(1) || allowed(3)))) { to.add(rank_two(), {.last = parts, .only_fast = !more}); }
            if constexpr(Opaque) {
                part(to, 1, {.last = 1, .skip = fast_skip, .only_fast = true});
                part(to, 3, {.last = 1, .skip = fast_skip, .only_fast = true});
                if(allowed(0)) {
                    to.add(Kind::RankThree, {.last = 16, .gate = fast_gate0 * 16.0f, .only_fast = true});
                    part(to, 0, {.last = 1, .gate = fast_gate0 * 16.0f, .skip = fast_skip, .only_fast = true});
                }
                split(to, {.set = split_five, .stray = true, .only_fast = true});
            } else {
                part(to, 7, {.last = 1, .skip = fast_skip, .only_fast = true});
                split(to, {.set = split_four | split_four_other, .only_fast = true});
            }
        }

        void balanced(Steps& to) const {
            if constexpr(Opaque) {
                for(u32 r = 0; r < balanced_parts2; ++r) {
                    part(to, 1, {.first = r, .last = r + 1, .skip = balanced_skip});
                    part(to, 3, {.first = r, .last = r + 1, .skip = balanced_skip});
                }
                split(to, {.set = split_five, .stray = true});
            } else {
                if(allowed(7) || allowed(1) || allowed(3)) { to.add(rank_two(), {.first = fast_rank2_parts, .last = 64}); }
                part(to, 7, {.last = balanced_parts2, .skip = balanced_skip});
                split(to, {.set = every_rotation(split_five | split_four)});
                part(to, 1, {.last = balanced_parts2, .skip = balanced_skip});
                part(to, 3, {.last = balanced_parts2, .skip = balanced_skip});
            }
            if(allowed(6)) { to.add(Kind::Six, {}); }
        }

        void high(Steps& to) const {
            if constexpr(Opaque) {
                // (Fast has ranked the first partitions if it could use them.)
                if((allowed(1) || allowed(3) || allowed(7)) && fallback() != 3) { to.add(rank_two(), {.first = allowed(1) || allowed(3) ? fast_rank2_parts : 0u, .last = 64}); }
                part(to, 1, {.last = high_parts2, .skip = high_skip});
                part(to, 3, {.last = high_parts2, .skip = high_skip});
                if(allowed(0) || allowed(2)) { to.add(Kind::RankThree, {.last = 64}); }
                part(to, 0, {.last = high_parts0, .skip = high_skip});
                part(to, 2, {.last = high_parts_m2, .skip = high_skip});
            } else {
                // (Balanced has tried the same partitions of modes 1 and 3.)
                part(to, 7, {.last = high_parts2, .skip = high_skip});
            }
            split(to, {.set = every_rotation(split_five | split_four | split_four_other)});
        }

        void production(Steps& to) const {
            if(!Opaque && (allowed(0) || allowed(2))) { to.add(Kind::RankThree, {.last = 64}); }
            part(to, 1, {.last = production_parts2, .skip = production_skip, .search = true});
            part(to, 3, {.last = production_parts2, .skip = production_skip, .search = true});
            part(to, 7, {.last = production_parts2, .skip = production_skip, .search = true});
            part(to, 0, {.last = production_parts0, .skip = production_skip, .search = true});
            // (High has tried the first partitions of mode 2 on the opaque blocks: without p-bits there is nothing more to them.)
            part(to, 2, {.first = Opaque ? high_parts_m2 : 0u, .last = production_parts_m2, .skip = production_skip, .search = true});
        }
    };

    template<bool Unit>
    void launch(const Launch& l) {
        const Tier tier = l.params.tier;
        const dim3 group{128};
        const dim3 lists = Launch::groups(2 * static_cast<std::size_t>(l.work.entries));
        // The steps of a stage: the next one of both classes at a time.
        const auto steps = [&](auto stage) {
            Steps opaque;
            Steps other;
            stage(Stages<true>{l.params}, opaque);
            stage(Stages<false>{l.params}, other);
            for(u32 i = 0; i < std::max(opaque.count, other.count); ++i) { run_steps<Unit>(l, opaque.step[i], other.step[i]); }
        };
        const auto select = [&](u32 merged, Round round, u32 count, bool climbs = false, bool pairs = false, bool only_fast = false) {
            select_kernel<<<lists, group, 0, l.stream>>>(l.work, merged, round, count, climbs, pairs, only_fast);
        };
        const auto merge = [&](u32 merged) { select(merged, fast_round, 0); };
        const u32 modes = l.params.mask * 0x101u;  // of both classes
        const auto refine = [&](Round round, u32 passes) { run_refine<Unit>(l, {.modes = modes, .passes = passes, .round = round, .search = true}); };
        const auto climb = [&](Round round, bool pairs) { run_climbs<Unit>(l, {.modes = modes, .round = round, .moves = pairs ? 8u : 4u}); };

        run_front<Unit>(l, tier == Tier::Realtime);
        steps([](const auto& s, Steps& to) { s.realtime(to); });
        // Least squares on the best mode (once more after a fallback, which has its own).
        const Stages<true> opaque{l.params};
        const Stages<false> other{l.params};
        const u32 fallen = (opaque.fallback() < 8 ? 0xFFu : 0u) | (other.fallback() < 8 ? 0xFF00u : 0u);
        const u32 best = opaque.realtime_modes() | (other.realtime_modes() << mode_count);
        for(const u32 passes : {1u, 2u}) {
            const u32 of = best & (passes == 2 ? fallen : ~fallen);
            if(of != 0) { run_refine<Unit>(l, {.modes = of, .passes = passes, .only_best = true, .write = tier == Tier::Realtime}); }
        }
        if(tier == Tier::Realtime) { return; }

        steps([](const auto& s, Steps& to) { s.fast(to); });
        select(0, fast_round, fast_refine, false, false, true);
        refine(fast_round, fast_passes);
        merge(fast_refine);
        if(tier >= Tier::Balanced) {
            steps([](const auto& s, Steps& to) { s.balanced(to); });
            select(0, balanced_round, balanced_refine);
            refine(balanced_round, balanced_passes);
            select(balanced_refine, balanced_climb_round, balanced_climbs, true, false);
            climb(balanced_climb_round, false);
            merge(balanced_climbs);
        }
        if(tier >= Tier::High) {
            steps([](const auto& s, Steps& to) { s.high(to); });
            select(0, high_round, high_refine);
            refine(high_round, high_passes);
            select(high_refine, high_climb_round, high_climbs, true, false);
            climb(high_climb_round, false);
            merge(high_climbs);
        }
        if(tier >= Tier::Production) {
            steps([](const auto& s, Steps& to) { s.production(to); });
            select(0, production_round, production_refine);
            refine(production_round, production_passes);
            select(production_refine, production_climb_round, production_climbs, true, production_pairs != 0);
            climb(production_climb_round, production_pairs != 0);
            merge(production_climbs);
        }
        store_kernel<<<lists, group, 0, l.stream>>>(l.work, l.out);
    }
}

namespace slop::gpu {
    namespace {
        using namespace detail;
        using namespace detail::gpu;
        using namespace bc7::gpu;
        using bc7::KernelParams;

        // Realtime keeps one candidate of a block; the slower tiers keep much more, and take shorter runs instead.
        [[nodiscard]] auto run_of(Tier tier, u64 blocks) -> std::size_t { return static_cast<std::size_t>(std::min<u64>(blocks, tier == Tier::Realtime ? run_blocks : run_blocks / 4)); }

        // The scratch memory for n blocks: Work's arrays from base (null: only the size).
        [[nodiscard]] auto lay_out(Tier tier, std::size_t n, u8* base, Work& work) -> std::size_t {
            Arena arena{base};
            const bool realtime = tier == Tier::Realtime;
            work.entries = static_cast<u32>(n);
            work.stride = realtime ? 0 : work.entries;
            work.ranks = tier >= Tier::High ? 8 : 2;
            work.ranks3 = 4;
            arena.place(work.header, 1);
            arena.place(work.open, n);
            arena.place(work.error, n);
            arena.place(work.state, n);
            arena.place(work.axis, n);
            arena.place(work.slots, 2 * n * (realtime ? 1 : bc7::mode_count));
            arena.place(work.ranked, 4 * n);
            arena.place(work.scores, (2 * work.ranks + 2 * work.ranks3) * n);
            if(realtime) {
                work.mode_error = work.error;
                return arena.bytes;
            }
            arena.place(work.mode_error, bc7::mode_count * n);
            arena.place(work.order, n);
            arena.place(work.queue, bc7::mode_count * n);
            arena.place(work.tried, 2 * n);
            if(tier >= Tier::Balanced) { arena.place(work.climbed, 3 * n * (tier == Tier::Balanced ? bc7::tuning::balanced_climbs : std::max(bc7::tuning::high_climbs, bc7::tuning::production_climbs))); }
            return arena.bytes;
        }
    }

    auto Bc7Encoder::reserve(std::uint32_t width, std::uint32_t height, Tier tier, bool host) noexcept -> Status {
        const u64 blocks = block_count(width, height);
        if(blocks == 0) { return Status::Ok; }
        std::size_t bytes = 0;
        for(const Tier t : all_tiers) {
            Work work{};
            if(t <= tier) { bytes = std::max(bytes, lay_out(t, run_of(t, blocks), nullptr, work)); }
        }
        return grow(scratch_, bytes) && (!host || reserve_host(Format::BC7, PixelType::RGBA8_UNORM, width, height)) ? Status::Ok : Status::GpuError;
    }

    auto Bc7Encoder::encode_device(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options, CUstream_st* stream) noexcept -> Status {
        if(const Status s = check(Format::BC7, surface, out.size()); s != Status::Ok) { return s; }
        if(!find_processors()) { return Status::GpuError; }
        const Settings settings = make_settings(options);
        const KernelParams params = bc7::kernel_params({.tier = settings.tier, .weights = settings.weights.w, .mode_mask = settings.bc7_mode_mask});
        // Weights of 0 and 1 only: every error is a small integer.
        const bool unit = std::all_of(std::begin(params.w), std::end(params.w), [](f32 w) { return w == 0.0f || w == 1.0f; });
        const u64 blocks = block_count(surface.width, surface.height);
        const std::size_t run = run_of(params.tier, blocks);
        Work work{};
        if(!grow(scratch_, lay_out(params.tier, run, nullptr, work))) { return Status::GpuError; }
        (void)lay_out(params.tier, run, static_cast<u8*>(scratch_.data), work);

        (void)cudaGetLastError();  // only a launch's own error counts below
        for(u64 first = 0; first < blocks; first += run) {
            const Source source = source_of(surface, first, run);
            u8* dst = out.data() + static_cast<std::size_t>(first) * 16;
            if(failed(cudaMemsetAsync(work.header, 0, sizeof(Header), stream))) { return Status::GpuError; }
            u32 passes = 0;
            const Launch l{source, params, work, dst, processors_, stream, passes};
            if(unit) {
                launch<true>(l);
            } else {
                launch<false>(l);
            }
            if(failed(cudaGetLastError())) { return Status::GpuError; }
        }
        return Status::Ok;
    }

    auto Bc7Encoder::encode(const Surface& surface, std::span<std::uint8_t> out, const EncodeOptions& options) noexcept -> Status {
        if(const Status s = check(Format::BC7, surface, out.size()); s != Status::Ok) { return s; }
        Surface device;
        std::span<std::uint8_t> blocks;
        Status status = upload(Format::BC7, surface, device, blocks);
        if(status == Status::Ok) { status = encode_device(device, blocks, options, stream_); }
        return download(blocks, out, status);
    }
}
