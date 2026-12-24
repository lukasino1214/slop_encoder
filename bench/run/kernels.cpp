#include <run/kernels.hpp>
#include <image/image.hpp>
#include <platform/platform.hpp>

// The library's internal colour kernel entry points (src/bc1.hpp; this file alone has src/ on its include path).
#include "bc1.hpp"

namespace slopbench {
    namespace {
        namespace bc1 = slop::detail::bc1;

        constexpr std::array all_isas = {bc1::Isa::Sse42, bc1::Isa::Avx2, bc1::Isa::Avx512, bc1::Isa::Avx512Vnni, bc1::Isa::Default};

        struct BlockSet {
            std::string mode;
            std::vector<u32> pixels;  // 16 per block, R in the low byte
            u32 images = 0;
        };

        auto wants(const std::vector<std::string>& list, std::string_view item) -> bool {
            return list.empty() || std::ranges::find(list, item) != list.end();
        }

        auto has_format(const CategoryInfo& category, std::initializer_list<BcFormat> formats) -> bool {
            for(const BcFormat f : category.formats) {
                if(std::ranges::find(formats, f) != formats.end()) { return true; }
            }
            return false;
        }

        // The blocks of one image, row by row, after padding to whole blocks.
        void append_blocks(const ImageRgba8& image, std::vector<u32>& out) {
            for(u32 by = 0; by < image.height / 4; ++by) {
                for(u32 bx = 0; bx < image.width / 4; ++bx) {
                    for(u32 y = 0; y < 4; ++y) {
                        for(u32 x = 0; x < 4; ++x) {
                            const u8* p = image.at(bx * 4 + x, by * 4 + y);
                            out.push_back(u32{p[0]} | (u32{p[1]} << 8) | (u32{p[2]} << 16) | (u32{p[3]} << 24));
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
            std::array<u64, bc1::stage_count> cycles{};  // summed over the timed runs
            u32 runs = 0;
#endif
        };

        auto measure(bc1::Isa isa, const BlockSet& set, const bc1::KernelParams& params, const KernelBenchOptions& options) -> Measurement {
            const auto count = s_cast<u32>(set.pixels.size() / 16);
            std::vector<u8> out(s_cast<usize>(count) * 8);
            Measurement m;
            bc1::encode_color_blocks_with(isa, set.pixels.data(), count, params, out.data(), 8);  // warm-up, and the bytes
            m.hash = hash_of(out);
#if defined(SLOP_KERNEL_PROFILE)
            std::ranges::fill(bc1::profile_cycles, u64{0});
#endif
            std::vector<f64> times;
            f64 total = 0;
            while(times.size() < options.min_runs || total < options.min_time) {
                const auto start = std::chrono::steady_clock::now();
                bc1::encode_color_blocks_with(isa, set.pixels.data(), count, params, out.data(), 8);
                const f64 t = std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
                times.push_back(t);
                total += t;
                if(times.size() >= 1000) { break; }
            }
#if defined(SLOP_KERNEL_PROFILE)
            std::ranges::copy(bc1::profile_cycles, m.cycles.begin());
            m.runs = s_cast<u32>(times.size());
#endif
            std::ranges::sort(times);
            m.seconds = times[times.size() / 2];
            return m;
        }
    }

    auto command_kernels(const KernelBenchOptions& options) -> i32 {
        if(const std::string pinned = platform::pin_benchmark_thread(options.core); !pinned.empty()) { fmt::println("note: {}", pinned); }

        std::vector<bc1::Isa> isas;
        for(const bc1::Isa isa : all_isas) {
            if(bc1::isa_available(isa) && wants(options.isas, bc1::isa_name(isa))) { isas.push_back(isa); }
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
            if(mode != "bc1" && mode != "bc3" && mode != "bc1a") {
                fmt::println(stderr, "unknown mode '{}' (bc1, bc3, bc1a)", mode);
                return 1;
            }
            sets.push_back({.mode = mode, .pixels = {}, .images = 0});
        }
        for(const CorpusImage& image : *images) {
            if(image.category->hdr || image.source_channel != 0 || !wants(options.categories, image.category->id)) { continue; }
            if(options.filter && !std::regex_search(image.name, *options.filter)) { continue; }
            const bool colour = has_format(*image.category, {BcFormat::BC1});
            const bool alpha = has_format(*image.category, {BcFormat::BC2, BcFormat::BC3});
            if(!colour && !alpha) { continue; }
            auto loaded = load_ldr(image.path);
            if(!loaded) {
                fmt::println(stderr, "{}: {}", image.name, loaded.error());
                continue;
            }
            if(options.max_pixels != 0 && loaded->pixel_count() > options.max_pixels) { continue; }
            const ImageRgba8 padded = pad_to_4(*loaded);
            for(BlockSet& set : sets) {
                if(set.mode == "bc1" ? colour : alpha) {
                    append_blocks(padded, set.pixels);
                    ++set.images;
                }
            }
        }

        std::string header = fmt::format("{:<5} {:<10} {:<10} {:>7} {:<16}", "set", "weighting", "tier", "Mpix", "hash");
        for(const bc1::Isa isa : isas) { header += fmt::format(" {:>10}", bc1::isa_name(isa)); }
        fmt::println("{}  (Mpix/s)", header);
        bool mismatch = false;
        for(const BlockSet& set : sets) {
            if(set.pixels.empty()) {
                fmt::println("{:<5} no images", set.mode);
                continue;
            }
            const f64 mpix = s_cast<f64>(set.pixels.size()) / 1e6;
            for(const bool perceptual : {false, true}) {
                if(perceptual ? !options.perceptual : !options.uniform) { continue; }
                for(const slop::Tier tier : slop::all_tiers) {
                    if(!wants(options.tiers, slop::tier_name(tier))) { continue; }
                    slop::detail::Settings settings;
                    settings.tier = tier;
                    if(perceptual) {
                        constexpr std::array<f32, 3> w = {0.2126f * 3.0f, 0.7152f * 3.0f, 0.0722f * 3.0f};
                        for(u32 c = 0; c < 3; ++c) { settings.weights.w[c] = w[c]; }
                    }
                    settings.bc1_alpha_threshold = set.mode == "bc1a" ? 128 : 0;
                    const bc1::KernelParams params = bc1::make_params(settings, set.mode == "bc3");
                    std::vector<Measurement> results;
                    for(const bc1::Isa isa : isas) { results.push_back(measure(isa, set, params, options)); }
                    std::string line = fmt::format("{:<5} {:<10} {:<10} {:>7.2f} {:016x}", set.mode, perceptual ? "perceptual" : "uniform", slop::tier_name(tier), mpix, results.front().hash);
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
                    for(u32 stage = 0; stage < bc1::stage_count; ++stage) {
                        bool any = false;
                        std::string row = fmt::format("      {:<34}", bc1::stage_name(stage));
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
