#include <run/kernels.hpp>
#include <image/image.hpp>
#include <platform/platform.hpp>

// The library's internal kernel entry points (src/bc1.hpp, src/bc4.hpp, src/bc6h.hpp, src/bc7.hpp; this file alone has
// src/ on its include path), and its block reader for BC6H's halves.
#include "bc1.hpp"
#include "bc4.hpp"
#include "bc6h.hpp"
#include "bc7.hpp"
#include "block_io.hpp"

namespace slopbench {
    namespace {
        namespace bc1 = slop::detail::bc1;
        namespace bc4 = slop::detail::bc4;
        namespace bc6h = slop::detail::bc6h;
        namespace bc7 = slop::detail::bc7;

        using slop::detail::all_isas;
        using slop::detail::Isa;
        using slop::detail::isa_available;
        using slop::detail::isa_name;

        struct BlockSet {
            std::string mode;
            std::vector<u32> pixels;  // 16 per block, R in the low byte
            u32 images = 0;
            std::vector<u32> channels;  // the channels the channel kernel encodes (bc4, bc5, bc3a); empty: the colour kernel
            // BC6H (bc6h, bc6hs): 48 halves per block instead of the pixels, made representable as the library does.
            bool hdr = false;
            bool is_signed = false;
            std::vector<u16> halves;
            // BC7 (bc7, bc7a): the images without alpha (encoded with alpha weight 0, as a run does), or those with it.
            bool bc7 = false;
            bool alpha = false;
            [[nodiscard]] auto blocks() const -> usize { return hdr ? halves.size() / 48 : pixels.size() / 16; }
            [[nodiscard]] auto block_bytes() const -> usize { return hdr || bc7 ? 16 : 8 * std::max<usize>(1, channels.size()); }
            // Whether the set has a scalar encoder to compare (BC6H and BC7).
            [[nodiscard]] auto has_scalar() const -> bool { return hdr || bc7; }
        };

        struct ModeInfo {
            std::string_view mode;
            std::vector<BcFormat> formats;  // the images of categories with one of these
            std::vector<u32> channels;
            bool hdr = false;
            bool is_signed = false;
            bool bc7 = false;
            bool alpha = false;
        };
        const std::array<ModeInfo, 10> modes = {{
            {.mode = "bc1", .formats = {BcFormat::BC1}, .channels = {}},
            {.mode = "bc3", .formats = {BcFormat::BC2, BcFormat::BC3}, .channels = {}},
            {.mode = "bc1a", .formats = {BcFormat::BC2, BcFormat::BC3}, .channels = {}},
            {.mode = "bc4", .formats = {BcFormat::BC4}, .channels = {0}},
            {.mode = "bc5", .formats = {BcFormat::BC5}, .channels = {0, 1}},
            {.mode = "bc3a", .formats = {BcFormat::BC2, BcFormat::BC3}, .channels = {3}},
            {.mode = "bc6h", .formats = {BcFormat::BC6H}, .channels = {}, .hdr = true, .is_signed = false},
            {.mode = "bc6hs", .formats = {BcFormat::BC6H}, .channels = {}, .hdr = true, .is_signed = true},
            {.mode = "bc7", .formats = {BcFormat::BC7}, .channels = {}, .bc7 = true, .alpha = false},
            {.mode = "bc7a", .formats = {BcFormat::BC7}, .channels = {}, .bc7 = true, .alpha = true},
        }};

        auto find_mode(std::string_view mode) -> const ModeInfo* {
            for(const ModeInfo& m : modes) {
                if(m.mode == mode) { return &m; }
            }
            return nullptr;
        }

        auto wants(const std::vector<std::string>& list, std::string_view item) -> bool {
            return list.empty() || std::ranges::find(list, item) != list.end();
        }

        auto has_format(const CategoryInfo& category, std::span<const BcFormat> formats) -> bool {
            for(const BcFormat f : category.formats) {
                if(std::ranges::find(formats, f) != formats.end()) { return true; }
            }
            return false;
        }

        // The blocks of one image, row by row, after padding to whole blocks. source_channel != 0: that channel of a
        // packed texture goes to R (as the harness does for BC4).
        void append_blocks(const ImageRgba8& image, u32 source_channel, std::vector<u32>& out) {
            for(u32 by = 0; by < image.height / 4; ++by) {
                for(u32 bx = 0; bx < image.width / 4; ++bx) {
                    for(u32 y = 0; y < 4; ++y) {
                        for(u32 x = 0; x < 4; ++x) {
                            const u8* p = image.at(bx * 4 + x, by * 4 + y);
                            const u8 r = p[source_channel];
                            out.push_back(u32{r} | (u32{p[1]} << 8) | (u32{p[2]} << 16) | (u32{p[3]} << 24));
                        }
                    }
                }
            }
        }

        // The blocks of one HDR image as BC6H's halves, row by row, after padding to whole blocks.
        void append_blocks(const ImageRgbaF32& image, bool is_signed, std::vector<u16>& out) {
            const slop::ImageView surface{.pixels = image.data.data(), .width = image.width, .height = image.height, .row_pitch = 0, .type = slop::PixelType::RGBA32_FLOAT};
            for(u32 by = 0; by < image.height / 4; ++by) {
                for(u32 bx = 0; bx < image.width / 4; ++bx) {
                    slop::detail::BlockHalf block{};
                    slop::detail::load_block_half(surface, image.row_pitch_bytes(), bx, by, is_signed, block);
                    out.insert(out.end(), block.begin(), block.end());
                }
            }
        }

        // FNV-1a, 64 bits.
        auto hash_of(std::span<const u8> bytes) -> u64 {
            u64 h = 0xcbf29ce484222325ull;
            for(const u8 b : bytes) { h = (h ^ b) * 0x100000001b3ull; }
            return h;
        }

        struct Measurement {
            f64 seconds = 0;  // median of the timed runs
            u64 hash = 0;
#if defined(SLOP_KERNEL_PROFILE)
            std::vector<u64> cycles;  // per stage, summed over the timed runs
            u32 runs = 0;
#endif
        };

        // What one run encodes: the colour kernel, or the channel kernel on each of the set's channels (BC5: both
        // halves of each 16-byte block), or BC6H.
        struct Job {
            const BlockSet* set = nullptr;
            bc1::KernelParams color;
            slop::detail::ChannelParams channel;
            slop::detail::Bc6hParams hdr;
            slop::detail::Bc7Params bc7;
        };

        // The encoders measured: a kernel, or (BC6H and BC7 only) the scalar encoder.
        struct Column {
            std::string name;
            Isa isa = Isa::Default;
            bool scalar = false;
        };

        void run_job(const Column& column, const Job& job, std::vector<u8>& out) {
            const BlockSet& set = *job.set;
            const Isa isa = column.isa;
            const auto count = s_cast<u32>(set.blocks());
            if(set.hdr) {
                if(column.scalar) {
                    bc6h::encode_blocks_scalar(set.halves.data(), count, job.hdr, out.data());
                } else {
                    bc6h::encode_blocks_with(isa, set.halves.data(), count, job.hdr, out.data());
                }
                return;
            }
            if(set.bc7) {
                if(column.scalar) {
                    bc7::encode_blocks_scalar(set.pixels.data(), count, job.bc7, out.data());
                } else {
                    bc7::encode_blocks_with(isa, set.pixels.data(), count, job.bc7, out.data());
                }
                return;
            }
            if(set.channels.empty()) {
                bc1::encode_color_blocks_with(isa, set.pixels.data(), count, job.color, out.data(), 8);
                return;
            }
            if(set.channels.size() == 2) {
                bc4::encode_channel_pair_blocks_with(isa, set.pixels.data(), count, job.channel, out.data(), 16);  // BC5
                return;
            }
            bc4::encode_channel_blocks_with(isa, set.pixels.data(), count, set.channels[0], job.channel, out.data(), 8);
        }

#if defined(SLOP_KERNEL_PROFILE)
        auto profile_counters(const BlockSet& set) -> std::span<u64> {
            if(set.hdr) { return bc6h::profile_cycles; }
            if(set.bc7) { return bc7::profile_cycles; }
            if(set.channels.empty()) { return bc1::profile_cycles; }
            return bc4::profile_cycles;
        }

        auto profile_stage_name(const BlockSet& set, u32 stage) -> const char* {
            if(set.hdr) { return bc6h::stage_name(stage); }
            if(set.bc7) { return bc7::stage_name(stage); }
            return set.channels.empty() ? bc1::stage_name(stage) : bc4::stage_name(stage);
        }
#endif

        auto measure(const Column& column, const Job& job, const KernelBenchOptions& options) -> Measurement {
            const BlockSet& set = *job.set;
            std::vector<u8> out(set.blocks() * set.block_bytes());
            Measurement m;
            run_job(column, job, out);  // warm-up, and the bytes
            m.hash = hash_of(out);
#if defined(SLOP_KERNEL_PROFILE)
            std::ranges::fill(profile_counters(set), u64{0});
#endif
            std::vector<f64> times;
            f64 total = 0;
            while(times.size() < options.min_runs || total < options.min_time) {
                const auto start = std::chrono::steady_clock::now();
                run_job(column, job, out);
                const f64 t = std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
                times.push_back(t);
                total += t;
                if(times.size() >= 1000) { break; }
            }
#if defined(SLOP_KERNEL_PROFILE)
            const std::span<u64> counters = profile_counters(set);
            m.cycles.assign(counters.begin(), counters.end());
            m.runs = s_cast<u32>(times.size());
#endif
            std::ranges::sort(times);
            m.seconds = times[times.size() / 2];
            return m;
        }
    }

    auto command_kernels(const KernelBenchOptions& options) -> i32 {
        if(const std::string pinned = platform::pin_benchmark_thread(options.core); !pinned.empty()) { fmt::println("note: {}", pinned); }

        std::vector<Column> columns;
        for(const Isa isa : all_isas) {
            if(isa_available(isa) && wants(options.isas, isa_name(isa))) { columns.push_back({.name = isa_name(isa), .isa = isa, .scalar = false}); }
        }
        auto images = scan_corpus(options.assets);
        if(!images) {
            fmt::println(stderr, "{}", images.error());
            return 1;
        }
        std::vector<BlockSet> sets;
        for(const std::string& mode : options.modes) {
            const ModeInfo* info = find_mode(mode);
            if(info == nullptr) {
                fmt::println(stderr, "unknown mode '{}' (bc1, bc3, bc1a, bc4, bc5, bc3a, bc6h, bc6hs, bc7, bc7a)", mode);
                return 1;
            }
            sets.push_back({.mode = mode, .pixels = {}, .images = 0, .channels = info->channels, .hdr = info->hdr, .is_signed = info->is_signed, .halves = {},
                .bc7 = info->bc7, .alpha = info->alpha});
        }
        // BC6H and BC7 also run the scalar encoder (the fallback without SSE4.2), last.
        if(std::ranges::any_of(sets, [](const BlockSet& set) { return set.has_scalar(); }) && wants(options.isas, "scalar")) {
            columns.push_back({.name = "scalar", .isa = Isa::Default, .scalar = true});
        }
        if(columns.empty()) {
            fmt::println(stderr, "no kernel of this build runs on this CPU (or none matches --isas)");
            return 1;
        }
        // Whether a set takes an image: a category of its formats (HDR images for BC6H); a packed texture's channel only
        // for BC4.
        const auto takes = [](const BlockSet& set, const CorpusImage& image) {
            return set.hdr == image.category->hdr && has_format(*image.category, find_mode(set.mode)->formats) && (image.source_channel == 0 || set.mode == "bc4");
        };
        for(const CorpusImage& image : *images) {
            if(!wants(options.categories, image.category->id)) { continue; }
            if(options.filter && !std::regex_search(image.name, *options.filter)) { continue; }
            if(std::ranges::none_of(sets, [&](const BlockSet& set) { return takes(set, image); })) { continue; }
            if(image.category->hdr) {
                auto loaded = load_hdr(image.path);
                if(!loaded) {
                    fmt::println(stderr, "{}: {}", image.name, loaded.error());
                    continue;
                }
                if(options.max_pixels != 0 && loaded->pixel_count() > options.max_pixels) { continue; }
                const ImageRgbaF32 padded = pad_to_4(*loaded);
                for(BlockSet& set : sets) {
                    if(takes(set, image)) {
                        append_blocks(padded, set.is_signed, set.halves);
                        ++set.images;
                    }
                }
                continue;
            }
            auto loaded = load_ldr(image.path);
            if(!loaded) {
                fmt::println(stderr, "{}: {}", image.name, loaded.error());
                continue;
            }
            if(options.max_pixels != 0 && loaded->pixel_count() > options.max_pixels) { continue; }
            const ImageRgba8 padded = pad_to_4(*loaded);
            const bool alpha = has_alpha(*loaded);
            for(BlockSet& set : sets) {
                if(takes(set, image) && (!set.bc7 || set.alpha == alpha)) {
                    append_blocks(padded, image.source_channel, set.pixels);
                    ++set.images;
                }
            }
        }

        std::string header = fmt::format("{:<5} {:<10} {:<10} {:>7} {:<16}", "set", "weighting", "tier", "Mpix", "hash");
        for(const Column& column : columns) { header += fmt::format(" {:>10}", column.name); }
        fmt::println("{}  (Mpix/s)", header);
        bool mismatch = false;
        for(const BlockSet& set : sets) {
            if(set.blocks() == 0) {
                fmt::println("{:<5} no images", set.mode);
                continue;
            }
            const f64 mpix = s_cast<f64>(set.blocks() * 16) / 1e6;
            const bool channel = !set.channels.empty();  // no weighting: one row per tier
            for(const bool perceptual : {false, true}) {
                if(channel ? perceptual : (perceptual ? !options.perceptual : !options.uniform)) { continue; }
                for(const slop::Quality tier : slop::all_qualities) {
                    if(!wants(options.tiers, slop::to_string(tier))) { continue; }
                    slop::detail::Settings settings;
                    settings.tier = tier;
                    if(perceptual) {
                        constexpr std::array<f32, 3> w = {0.2126f * 3.0f, 0.7152f * 3.0f, 0.0722f * 3.0f};
                        for(u32 c = 0; c < 3; ++c) { settings.weights.w[c] = w[c]; }
                    }
                    settings.bc1_alpha_threshold = set.mode == "bc1a" ? 128 : 0;
                    const slop::detail::Bc6hParams hdr{.is_signed = set.is_signed, .tier = tier, .weights = {settings.weights.w[0], settings.weights.w[1], settings.weights.w[2]}};
                    // BC7 without alpha: alpha weight 0, as a run gives it (bench/encoders/slop.cpp).
                    const slop::detail::Bc7Params bc7_params{.tier = tier,
                        .weights = {settings.weights.w[0], settings.weights.w[1], settings.weights.w[2], set.alpha ? 1.0f : 0.0f},
                        .mode_mask = 0xFF};
                    const Job job{.set = &set,
                        .color = bc1::make_params(settings, set.mode == "bc3"),
                        .channel = slop::detail::make_channel_params(tier, false),
                        .hdr = hdr,
                        .bc7 = bc7_params};
                    std::vector<Measurement> results;
                    for(const Column& column : columns) {
                        if(column.scalar && !set.has_scalar()) {
                            results.push_back({});
                            continue;
                        }
                        results.push_back(measure(column, job, options));
                    }
                    const std::string_view weighting = channel ? "-" : (perceptual ? "perceptual" : "uniform");
                    std::string line = fmt::format("{:<5} {:<10} {:<10} {:>7.2f} {:016x}", set.mode, weighting, slop::to_string(tier), mpix, results.front().hash);
                    for(const Measurement& m : results) {
                        if(m.seconds == 0) {
                            line += fmt::format(" {:>10}", "-");
                            continue;
                        }
                        line += fmt::format(" {:>10.2f}", mpix / m.seconds);
                        if(m.hash != results.front().hash) {
                            line += "!";
                            mismatch = true;
                        }
                    }
                    fmt::println("{}", line);
#if defined(SLOP_KERNEL_PROFILE)
                    // Cycles per block of each stage (nested work counts in its stage).
                    const f64 blocks = s_cast<f64>(set.blocks());
                    for(u32 stage = 0; stage < s_cast<u32>(results.front().cycles.size()); ++stage) {
                        bool any = false;
                        std::string row = fmt::format("      {:<34}", profile_stage_name(set, stage));
                        for(const Measurement& m : results) {
                            if(m.runs == 0 || m.cycles.size() <= stage) {
                                row += fmt::format(" {:>10}", "-");
                                continue;
                            }
                            const f64 per_block = s_cast<f64>(m.cycles[stage]) / (blocks * m.runs);
                            any = any || per_block > 0;
                            row += fmt::format(" {:>10.1f}", per_block);
                        }
                        if(any) { fmt::println("{}", row); }
                    }
#endif
                }
            }
        }
        if(mismatch) {
            fmt::println(stderr, "kernels gave different bytes (marked !)");
            return 1;
        }
        return 0;
    }
}
