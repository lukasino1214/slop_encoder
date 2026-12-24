#include <run/kernels.hpp>
#include <image/image.hpp>
#include <platform/platform.hpp>

// The library's internal kernel entry points (src/bc1.hpp, src/bc4.hpp; this file alone has src/ on its include path).
#include "bc1.hpp"
#include "bc4.hpp"

namespace slopbench {
    namespace {
        namespace bc1 = slop::detail::bc1;
        namespace bc4 = slop::detail::bc4;

        using slop::detail::all_isas;
        using slop::detail::Isa;
        using slop::detail::isa_available;
        using slop::detail::isa_name;

        struct BlockSet {
            std::string mode;
            std::vector<u32> pixels;  // 16 per block, R in the low byte
            u32 images = 0;
            std::vector<u32> channels;  // the channels the channel kernel encodes (bc4, bc5, bc3a); empty: the colour kernel
        };

        struct ModeInfo {
            std::string_view mode;
            std::vector<BcFormat> formats;  // the images of categories with one of these
            std::vector<u32> channels;
        };
        const std::array<ModeInfo, 6> modes = {{
            {.mode = "bc1", .formats = {BcFormat::BC1}, .channels = {}},
            {.mode = "bc3", .formats = {BcFormat::BC2, BcFormat::BC3}, .channels = {}},
            {.mode = "bc1a", .formats = {BcFormat::BC2, BcFormat::BC3}, .channels = {}},
            {.mode = "bc4", .formats = {BcFormat::BC4}, .channels = {0}},
            {.mode = "bc5", .formats = {BcFormat::BC5}, .channels = {0, 1}},
            {.mode = "bc3a", .formats = {BcFormat::BC2, BcFormat::BC3}, .channels = {3}},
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
        // halves of each 16-byte block).
        struct Job {
            const BlockSet* set = nullptr;
            bc1::KernelParams color;
            slop::detail::ChannelParams channel;
        };

        void run_job(Isa isa, const Job& job, std::vector<u8>& out) {
            const BlockSet& set = *job.set;
            const auto count = s_cast<u32>(set.pixels.size() / 16);
            if(set.channels.empty()) {
                bc1::encode_color_blocks_with(isa, set.pixels.data(), count, job.color, out.data(), 8);
                return;
            }
            const usize stride = 8 * set.channels.size();
            for(usize c = 0; c < set.channels.size(); ++c) {
                bc4::encode_channel_blocks_with(isa, set.pixels.data(), count, set.channels[c], job.channel, out.data() + 8 * c, stride);
            }
        }

#if defined(SLOP_KERNEL_PROFILE)
        auto profile_counters(const BlockSet& set) -> std::span<u64> {
            if(set.channels.empty()) { return bc1::profile_cycles; }
            return bc4::profile_cycles;
        }

        auto profile_stage_name(const BlockSet& set, u32 stage) -> const char* { return set.channels.empty() ? bc1::stage_name(stage) : bc4::stage_name(stage); }
#endif

        auto measure(Isa isa, const Job& job, const KernelBenchOptions& options) -> Measurement {
            const BlockSet& set = *job.set;
            const usize count = set.pixels.size() / 16;
            std::vector<u8> out(count * 8 * std::max<usize>(1, set.channels.size()));
            Measurement m;
            run_job(isa, job, out);  // warm-up, and the bytes
            m.hash = hash_of(out);
#if defined(SLOP_KERNEL_PROFILE)
            std::ranges::fill(profile_counters(set), u64{0});
#endif
            std::vector<f64> times;
            f64 total = 0;
            while(times.size() < options.min_runs || total < options.min_time) {
                const auto start = std::chrono::steady_clock::now();
                run_job(isa, job, out);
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

        std::vector<Isa> isas;
        for(const Isa isa : all_isas) {
            if(isa_available(isa) && wants(options.isas, isa_name(isa))) { isas.push_back(isa); }
        }
        if(isas.empty()) {
            fmt::println(stderr, "no kernel of this build runs on this CPU (or none matches --isas)");
            return 1;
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
                fmt::println(stderr, "unknown mode '{}' (bc1, bc3, bc1a, bc4, bc5, bc3a)", mode);
                return 1;
            }
            sets.push_back({.mode = mode, .pixels = {}, .images = 0, .channels = info->channels});
        }
        // Whether a set takes an image: a category of its formats; a packed texture's channel only for BC4.
        const auto takes = [](const BlockSet& set, const CorpusImage& image) {
            return has_format(*image.category, find_mode(set.mode)->formats) && (image.source_channel == 0 || set.mode == "bc4");
        };
        for(const CorpusImage& image : *images) {
            if(image.category->hdr || !wants(options.categories, image.category->id)) { continue; }
            if(options.filter && !std::regex_search(image.name, *options.filter)) { continue; }
            if(std::ranges::none_of(sets, [&](const BlockSet& set) { return takes(set, image); })) { continue; }
            auto loaded = load_ldr(image.path);
            if(!loaded) {
                fmt::println(stderr, "{}: {}", image.name, loaded.error());
                continue;
            }
            if(options.max_pixels != 0 && loaded->pixel_count() > options.max_pixels) { continue; }
            const ImageRgba8 padded = pad_to_4(*loaded);
            for(BlockSet& set : sets) {
                if(takes(set, image)) {
                    append_blocks(padded, image.source_channel, set.pixels);
                    ++set.images;
                }
            }
        }

        std::string header = fmt::format("{:<5} {:<10} {:<10} {:>7} {:<16}", "set", "weighting", "tier", "Mpix", "hash");
        for(const Isa isa : isas) { header += fmt::format(" {:>10}", isa_name(isa)); }
        fmt::println("{}  (Mpix/s)", header);
        bool mismatch = false;
        for(const BlockSet& set : sets) {
            if(set.pixels.empty()) {
                fmt::println("{:<5} no images", set.mode);
                continue;
            }
            const f64 mpix = s_cast<f64>(set.pixels.size()) / 1e6;
            const bool channel = !set.channels.empty();  // no weighting: one row per tier
            for(const bool perceptual : {false, true}) {
                if(channel ? perceptual : (perceptual ? !options.perceptual : !options.uniform)) { continue; }
                for(const slop::Tier tier : slop::all_tiers) {
                    if(!wants(options.tiers, slop::tier_name(tier))) { continue; }
                    slop::detail::Settings settings;
                    settings.tier = tier;
                    if(perceptual) {
                        constexpr std::array<f32, 3> w = {0.2126f * 3.0f, 0.7152f * 3.0f, 0.0722f * 3.0f};
                        for(u32 c = 0; c < 3; ++c) { settings.weights.w[c] = w[c]; }
                    }
                    settings.bc1_alpha_threshold = set.mode == "bc1a" ? 128 : 0;
                    const Job job{.set = &set, .color = bc1::make_params(settings, set.mode == "bc3"), .channel = slop::detail::make_channel_params(tier, false)};
                    std::vector<Measurement> results;
                    for(const Isa isa : isas) { results.push_back(measure(isa, job, options)); }
                    const std::string_view weighting = channel ? "-" : (perceptual ? "perceptual" : "uniform");
                    std::string line = fmt::format("{:<5} {:<10} {:<10} {:>7.2f} {:016x}", set.mode, weighting, slop::tier_name(tier), mpix, results.front().hash);
                    for(const Measurement& m : results) {
                        line += fmt::format(" {:>10.2f}", mpix / m.seconds);
                        if(m.hash != results.front().hash) {
                            line += "!";
                            mismatch = true;
                        }
                    }
                    fmt::println("{}", line);
#if defined(SLOP_KERNEL_PROFILE)
                    // Cycles per block of each stage (nested work counts in its stage).
                    const f64 blocks = s_cast<f64>(set.pixels.size() / 16);
                    for(u32 stage = 0; stage < s_cast<u32>(results.front().cycles.size()); ++stage) {
                        bool any = false;
                        std::string row = fmt::format("      {:<34}", profile_stage_name(set, stage));
                        for(const Measurement& m : results) {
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
