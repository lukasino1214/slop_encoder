#include <run/decode_bench.hpp>

#include <bc/bcdec_reference.hpp>
#include <bc/decode.hpp>
#include <image/image.hpp>
#include <platform/platform.hpp>

namespace slopbench {
    namespace {
        // One encoded image.
        struct Encoded {
            u32 width = 0;  // padded to whole blocks
            u32 height = 0;
            std::vector<u8> blocks;
        };

        struct FormatSet {
            BcFormat format = {};
            std::vector<Encoded> images;
            u64 pixels = 0;
            usize largest = 0;  // pixels of the largest image
        };

        auto wants(const std::vector<std::string>& list, std::string_view item) -> bool {
            return list.empty() || std::ranges::find(list, item) != list.end();
        }

        // Median seconds of decoding every image of a set, run until min_runs and min_time are both reached.
        template<typename Decode>
        auto time_runs(const FormatSet& set, const DecodeBenchOptions& options, Decode&& decode) -> f64 {
            for(const Encoded& e : set.images) { decode(e); }  // warm-up
            std::vector<f64> times;
            f64 total = 0;
            while(times.size() < options.min_runs || total < options.min_time) {
                const auto start = std::chrono::steady_clock::now();
                for(const Encoded& e : set.images) { decode(e); }
                const f64 t = std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
                times.push_back(t);
                total += t;
                if(times.size() >= 1000) { break; }
            }
            std::ranges::sort(times);
            return times[times.size() / 2];
        }

        auto slop_decode(BcFormat format, const Encoded& e, void* out) -> bool {
            const slop::PixelType type = format == BcFormat::BC6H ? slop::PixelType::RGBA32_FLOAT : slop::PixelType::RGBA8_UNORM;
            return slop::decode(slop_format_of(format), e.blocks, {.pixels = out, .width = e.width, .height = e.height, .type = type}) == slop::Status::Ok;
        }

        void bcdec_decode(BcFormat format, const Encoded& e, void* out, bool precise_bc3_alpha) {
            if(format == BcFormat::BC6H) {
                bcdec_decode_bc6h(e.blocks, e.width, e.height, s_cast<f32*>(out));
            } else {
                bcdec_decode_ldr(format, e.blocks, e.width, e.height, s_cast<u8*>(out), precise_bc3_alpha);
            }
        }
    }

    auto command_decode(const DecodeBenchOptions& options) -> i32 {
        if(const std::string pinned = platform::pin_benchmark_thread(options.core); !pinned.empty()) { fmt::println("note: {}", pinned); }
        auto images = scan_corpus(options.assets);
        if(!images) {
            fmt::println(stderr, "{}", images.error());
            return 1;
        }
        std::vector<FormatSet> sets;
        for(const BcFormat format : all_formats) {
            if(options.formats.empty() || std::ranges::find(options.formats, format) != options.formats.end()) {
                FormatSet set;
                set.format = format;
                sets.push_back(std::move(set));
            }
        }

        for(const CorpusImage& image : *images) {
            if(!wants(options.categories, image.category->id)) { continue; }
            if(options.filter && !std::regex_search(image.name, *options.filter)) { continue; }
            if(image.source_channel != 0) { continue; }  // another channel of a file already in the set
            const auto takes = [&](const FormatSet& set) { return std::ranges::find(image.category->formats, set.format) != image.category->formats.end(); };
            if(std::ranges::none_of(sets, takes)) { continue; }

            ImageRgba8 ldr;
            ImageRgbaF32 hdr;
            if(image.category->hdr) {
                auto loaded = load_hdr(image.path);
                if(!loaded) {
                    fmt::println(stderr, "{}: {}", image.name, loaded.error());
                    continue;
                }
                if(options.max_pixels != 0 && loaded->pixel_count() > options.max_pixels) { continue; }
                hdr = pad_to_4(*loaded);
            } else {
                auto loaded = load_ldr(image.path);
                if(!loaded) {
                    fmt::println(stderr, "{}: {}", image.name, loaded.error());
                    continue;
                }
                if(options.max_pixels != 0 && loaded->pixel_count() > options.max_pixels) { continue; }
                ldr = pad_to_4(*loaded);
            }
            for(FormatSet& set : sets) {
                if(!takes(set)) { continue; }
                const bool is_hdr = set.format == BcFormat::BC6H;
                const slop::ImageView view = is_hdr ? slop::ImageView{.pixels = hdr.data.data(), .width = hdr.width, .height = hdr.height, .type = slop::PixelType::RGBA32_FLOAT}
                                                    : slop::ImageView{.pixels = ldr.data.data(), .width = ldr.width, .height = ldr.height};
                Encoded e{.width = view.width, .height = view.height, .blocks = std::vector<u8>(compressed_size(set.format, view.width, view.height))};
                const slop::Status status = slop::encode(slop_format_of(set.format), view, e.blocks, {.quality = slop::Quality::Realtime});
                if(status != slop::Status::Ok) {
                    fmt::println(stderr, "{}: slop::encode {}: {}", image.name, format_info(set.format).name, slop::to_string(status));
                    continue;
                }
                const usize pixels = s_cast<usize>(e.width) * e.height;
                set.pixels += pixels;
                set.largest = std::max(set.largest, pixels);
                set.images.push_back(std::move(e));
            }
        }

        fmt::println("{:<5} {:>6} {:>8} {:>12} {:>12} {:>7}  {}", "fmt", "images", "Mpix", "slop Mpix/s", "bcdec Mpix/s", "ratio", "pixels");
        bool mismatch = false;
        for(const FormatSet& set : sets) {
            const std::string_view name = format_info(set.format).name;
            if(set.images.empty()) {
                fmt::println("{:<5} no images", name);
                continue;
            }
            const usize pixel_bytes = set.format == BcFormat::BC6H ? 16 : 4;
            std::vector<u8> a(set.largest * pixel_bytes);
            std::vector<u8> b(set.largest * pixel_bytes);

            // The same pixels, image by image (BC3's alpha from bcdec's precise path).
            bool same = true;
            for(const Encoded& e : set.images) {
                const usize bytes = s_cast<usize>(e.width) * e.height * pixel_bytes;
                same = slop_decode(set.format, e, a.data()) && same;
                bcdec_decode(set.format, e, b.data(), true);
                same = same && std::memcmp(a.data(), b.data(), bytes) == 0;
            }
            mismatch = mismatch || !same;

            const f64 slop_seconds = time_runs(set, options, [&](const Encoded& e) { (void)slop_decode(set.format, e, a.data()); });
            const f64 bcdec_seconds = time_runs(set, options, [&](const Encoded& e) { bcdec_decode(set.format, e, b.data(), false); });
            const f64 mpix = s_cast<f64>(set.pixels) / 1e6;
            fmt::println("{:<5} {:>6} {:>8.2f} {:>12.1f} {:>12.1f} {:>6.2f}x  {}", name, set.images.size(), mpix, mpix / slop_seconds, mpix / bcdec_seconds,
                bcdec_seconds / slop_seconds, same ? "same" : "DIFFERENT");
        }
        if(mismatch) {
            fmt::println(stderr, "slop::decode and bcdec gave different pixels");
            return 1;
        }
        return 0;
    }
}
