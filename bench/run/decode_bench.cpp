#include <run/decode_bench.hpp>

#include <bc/bcdec_reference.hpp>
#include <bc/decode.hpp>
#include <image/image.hpp>
#include <platform/platform.hpp>

// The library's internal decode paths (src/decode.hpp; this file has src/ on its include path, as kernels.cpp).
#include "decode.hpp"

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

        // A slop decoder: the scalar one or a kernel.
        struct Column {
            std::string name;
            slop::detail::DecodePath path;
        };

        auto slop_decode(const slop::detail::DecodePath& path, BcFormat format, const Encoded& e, void* out) -> bool {
            const slop::PixelType type = format == BcFormat::BC6H ? slop::PixelType::RGBA32_FLOAT : slop::PixelType::RGBA8_UNORM;
            return slop::detail::decode_with(path, slop_format_of(format), e.blocks, {.pixels = out, .width = e.width, .height = e.height, .type = type}) == slop::Status::Ok;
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

        // The slop decoders: the scalar one, then the kernel of each instruction set (AVX-VNNI and AVX-512 VNNI CPUs run the
        // AVX2 and AVX-512 kernels, so those are not columns of their own).
        using slop::detail::Isa;
        std::vector<Column> columns;
        if(wants(options.isas, "scalar")) { columns.push_back({.name = "scalar", .path = {}}); }
        for(const Isa isa : {Isa::Sse42, Isa::Avx2, Isa::Avx512}) {
            const std::string name = slop::detail::isa_name(isa);
            if(slop::detail::decode_kernel_available(isa) && wants(options.isas, name)) { columns.push_back({.name = name, .path = {.scalar = false, .isa = isa}}); }
        }
        const slop::detail::DecodePath own = slop::detail::default_decode_path();
        const std::string own_name = own.scalar ? std::string{"scalar"} : std::string{slop::detail::isa_name(own.isa)};
        fmt::println("slop::decode runs {} on this CPU; Mpix/s per decoder, ratio = slop::decode / bcdec", own_name);

        fmt::print("{:<5} {:>6} {:>8}", "fmt", "images", "Mpix");
        for(const Column& c : columns) { fmt::print(" {:>10}", c.name); }
        fmt::println(" {:>10} {:>7}  {}", "bcdec", "ratio", "pixels");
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

            // The same pixels, image by image and decoder by decoder (BC3's alpha from bcdec's precise path).
            bool same = true;
            for(const Encoded& e : set.images) {
                const usize bytes = s_cast<usize>(e.width) * e.height * pixel_bytes;
                bcdec_decode(set.format, e, b.data(), true);
                for(const Column& c : columns) {
                    same = slop_decode(c.path, set.format, e, a.data()) && same;
                    same = same && std::memcmp(a.data(), b.data(), bytes) == 0;
                }
                same = slop_decode(own, set.format, e, a.data()) && same;
                same = same && std::memcmp(a.data(), b.data(), bytes) == 0;
            }
            mismatch = mismatch || !same;

            const f64 mpix = s_cast<f64>(set.pixels) / 1e6;
            fmt::print("{:<5} {:>6} {:>8.2f}", name, set.images.size(), mpix);
            for(const Column& c : columns) {
                const f64 seconds = time_runs(set, options, [&](const Encoded& e) { (void)slop_decode(c.path, set.format, e, a.data()); });
                fmt::print(" {:>10.1f}", mpix / seconds);
            }
            const f64 own_seconds = time_runs(set, options, [&](const Encoded& e) { (void)slop_decode(own, set.format, e, a.data()); });
            const f64 bcdec_seconds = time_runs(set, options, [&](const Encoded& e) { bcdec_decode(set.format, e, b.data(), false); });
            fmt::println(" {:>10.1f} {:>6.2f}x  {}", mpix / bcdec_seconds, bcdec_seconds / own_seconds, same ? "same" : "DIFFERENT");
        }
        if(mismatch) {
            fmt::println(stderr, "slop's decoders and bcdec gave different pixels");
            return 1;
        }
        return 0;
    }
}
