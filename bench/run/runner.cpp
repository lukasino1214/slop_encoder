#include <run/runner.hpp>

#include <bc/dds.hpp>
#include <bc/decode.hpp>
#include <encoders/registry.hpp>
#include <image/image.hpp>
#include <metrics/blocks.hpp>
#include <metrics/deltae.hpp>
#include <metrics/flip.hpp>
#include <metrics/hdr.hpp>
#include <metrics/normal.hpp>
#include <metrics/ssim.hpp>
#include <platform/platform.hpp>

#include <miniz.h>

namespace slopbench {
    // The source of one image, prepared once and shared by all formats and encoders.
    struct Source {
        u32 width = 0;   // original size; metrics look at this region only
        u32 height = 0;
        bool has_alpha = false;
        ImageRgba8 ldr;  // padded to a multiple of 4
        ImageRgbaF32 hdr;
        ImageRgbaF16 hdr_half;
    };

    namespace {
        using Clock = std::chrono::steady_clock;

        template<typename T>
        auto contains(const std::vector<T>& list, const T& value) -> bool {
            return list.empty() || std::ranges::find(list, value) != list.end();
        }

        auto load_source(const CorpusImage& image) -> std::expected<Source, std::string> {
            Source source;
            if(image.category->hdr) {
                auto loaded = load_hdr(image.path);
                if(!loaded) { return std::unexpected{loaded.error()}; }
                sanitize_for_bc6h(*loaded);
                source.width = loaded->width;
                source.height = loaded->height;
                source.hdr = pad_to_4(*loaded);
                source.hdr_half = to_half(source.hdr);
                // The encoder sees half floats, so the reference is the image after that conversion too.
                for(usize i = 0; i < source.hdr.data.size(); ++i) { source.hdr.data[i] = half_to_float(source.hdr_half.data[i]); }
                return source;
            }
            auto loaded = load_ldr(image.path);
            if(!loaded) { return std::unexpected{loaded.error()}; }
            if(image.source_channel != 0) {
                // Packed texture: broadcast the selected channel to RGB, opaque alpha.
                for(usize i = 0; i < loaded->data.size(); i += 4) {
                    const u8 v = loaded->data[i + image.source_channel];
                    loaded->data[i] = v;
                    loaded->data[i + 1] = v;
                    loaded->data[i + 2] = v;
                    loaded->data[i + 3] = 255;
                }
            }
            source.width = loaded->width;
            source.height = loaded->height;
            source.has_alpha = has_alpha(*loaded);
            source.ldr = pad_to_4(*loaded);
            return source;
        }

        auto make_input(const Source& source, BcFormat format, bool srgb) -> EncodeInput {
            EncodeInput input{.format = format, .surface = SurfaceRgba8{}, .srgb = srgb, .has_alpha = source.has_alpha};
            if(format == BcFormat::BC6H) {
                input.surface = SurfaceRgbaF16{
                    .pixels = source.hdr_half.data.data(),
                    .width = source.hdr_half.width,
                    .height = source.hdr_half.height,
                    .row_pitch = source.hdr_half.row_pitch_bytes(),
                };
            } else {
                input.surface = SurfaceRgba8{
                    .pixels = source.ldr.data.data(),
                    .width = source.ldr.width,
                    .height = source.ldr.height,
                    .row_pitch = source.ldr.row_pitch_bytes(),
                };
            }
            return input;
        }

        auto safe_file_name(std::string_view text) -> std::string {
            std::string out;
            for(const char c : text) {
                const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '@';
                out += ok ? c : '_';
            }
            return out;
        }

        auto dump_base(const Result& result) -> std::string {
            return safe_file_name(fmt::format("{}.{}.{}-{}{}", result.image, format_info(result.format).id, result.encoder, result.preset, result.perceptual ? "+p" : ""));
        }

        void dump(const std::filesystem::path& dir, const Result& result, bool srgb, std::span<const u8> blocks, const ImageRgba8* ldr, const ImageRgbaF32* hdr,
            const ImageRgba8* flip_map, const RunCallbacks& callbacks) {
            std::error_code error;
            std::filesystem::create_directories(dir, error);
            const std::string base = dump_base(result);
            const u32 padded_w = (result.width + 3) & ~3u;
            const u32 padded_h = (result.height + 3) & ~3u;
            if(auto written = write_dds(dir / (base + ".dds"), result.format, srgb, padded_w, padded_h, blocks); !written) {
                callbacks.note(written.error());
            }
            // The preview PNG is cropped back to the original size.
            ImageRgba8 preview{result.width, result.height};
            const ImageRgba8 tonemapped = hdr != nullptr ? tonemap(*hdr) : ImageRgba8{};
            const ImageRgba8& full = hdr != nullptr ? tonemapped : *ldr;
            for(u32 y = 0; y < result.height; ++y) { std::memcpy(preview.at(0, y), full.at(0, y), s_cast<usize>(result.width) * 4); }
            if(result.format == BcFormat::BC4) {
                // Single channel: show it as grey instead of red.
                for(usize i = 0; i < preview.data.size(); i += 4) {
                    preview.data[i + 1] = preview.data[i];
                    preview.data[i + 2] = preview.data[i];
                }
            }
            if(auto written = write_png(dir / (base + ".png"), preview); !written) { callbacks.note(written.error()); }
            if(flip_map != nullptr && !flip_map->data.empty()) {
                if(auto written = write_png(dir / (base + ".flip.png"), *flip_map); !written) { callbacks.note(written.error()); }
            }
        }

        // Deflated size of the blocks (outside the timer).
        auto deflate_size(std::span<const u8> blocks) -> u64 {
            mz_ulong size = mz_compressBound(s_cast<mz_ulong>(blocks.size()));
            std::vector<u8> packed(size);
            if(mz_compress2(packed.data(), &size, blocks.data(), s_cast<mz_ulong>(blocks.size()), MZ_BEST_COMPRESSION) != MZ_OK) { return 0; }
            return size;
        }

        struct Timing {
            f64 min = 0;
            f64 median = 0;
            f64 mean = 0;
            u32 runs = 0;
            f64 other_cpu = 0;
        };

        auto time_encoder(Encoder& encoder, const EncodeInput& input, std::string_view preset, std::span<u8> out, const RunOptions& options,
            const RunCallbacks& callbacks) -> std::expected<Timing, std::string> {
            const auto phase = [&callbacks](JobPhase::Kind kind, u32 runs, f64 encode_seconds, f64 timed_seconds) {
                if(callbacks.phase) { callbacks.phase(JobPhase{.kind = kind, .runs = runs, .encode_seconds = encode_seconds, .timed_seconds = timed_seconds}); }
            };
            // Warm-up: faults in the output pages, fills caches and lets lazy library setup happen untimed.
            phase(JobPhase::Kind::warmup, 0, 0.0, 0.0);
            const auto warm_start = Clock::now();
            if(auto warm = encoder.encode(input, preset, out); !warm) { return std::unexpected{warm.error()}; }
            phase(JobPhase::Kind::run, 0, std::chrono::duration<f64>(Clock::now() - warm_start).count(), 0.0);

            std::vector<f64> times;
            times.reserve(options.min_runs);
            f64 total = 0;
            const platform::CpuCounters cpu_before = platform::cpu_counters();
            while(times.size() < options.min_runs || (total < options.min_time && times.size() < options.max_runs)) {
                const auto start = Clock::now();
                auto encoded = encoder.encode(input, preset, out);
                const auto end = Clock::now();
                if(!encoded) { return std::unexpected{encoded.error()}; }
                const f64 seconds = std::chrono::duration<f64>(end - start).count();
                times.push_back(seconds);
                total += seconds;
                phase(JobPhase::Kind::run, s_cast<u32>(times.size()), seconds, total);  // after `end`: not timed
            }
            const platform::CpuCounters cpu_after = platform::cpu_counters();
            const f64 other_cpu = platform::extra_cpu_share(cpu_before, cpu_after);
            std::ranges::sort(times);
            const usize n = times.size();
            const f64 median = n % 2 == 1 ? times[n / 2] : 0.5 * (times[n / 2 - 1] + times[n / 2]);
            return Timing{.min = times.front(), .median = median, .mean = total / s_cast<f64>(n), .runs = s_cast<u32>(n), .other_cpu = other_cpu};
        }
    }

    auto skip_metrics(std::string_view list) -> std::expected<MetricSet, std::string> {
        MetricSet set;
        usize start = 0;
        while(start <= list.size()) {
            usize end = list.find(',', start);
            if(end == std::string_view::npos) { end = list.size(); }
            std::string_view name = list.substr(start, end - start);
            while(!name.empty() && name.front() == ' ') { name.remove_prefix(1); }
            while(!name.empty() && name.back() == ' ') { name.remove_suffix(1); }
            start = end + 1;
            if(name.empty()) { continue; }
            if(name == "ssim") {
                set.ssim = false;
            } else if(name == "msssim") {
                set.msssim = false;
            } else if(name == "blocks") {
                set.blocks = false;
            } else if(name == "flip") {
                set.flip = false;
            } else if(name == "deltae") {
                set.deltae = false;
            } else {
                return std::unexpected{fmt::format("unknown metric '{}' (ssim, msssim, blocks, flip, deltae)", name)};
            }
        }
        return set;
    }

    auto job_key(std::string_view image, std::string_view format_id, std::string_view encoder, std::string_view preset, bool perceptual) -> std::string {
        return fmt::format("{}\x1f{}\x1f{}\x1f{}\x1f{}", image, format_id, encoder, preset, perceptual ? "perceptual" : "uniform");
    }

    auto Job::label() const -> std::string { return fmt::format("{}:{}{}", encoder->name(), preset, perceptual ? "+p" : ""); }

    auto enumerate_jobs(std::span<const CorpusImage> images, const RunOptions& options) -> std::vector<Job> {
        std::vector<Encoder*> encoders;
        for(Encoder* encoder : all_encoders()) {
            if(contains(options.encoders, std::string{encoder->name()})) { encoders.push_back(encoder); }
        }

        std::vector<Job> jobs;
        for(usize index = 0; index < images.size(); ++index) {
            const CorpusImage& image = images[index];
            const CategoryInfo& category = *image.category;
            if(!contains(options.categories, std::string{category.id})) { continue; }
            if(options.filter && !std::regex_search(image.name, *options.filter)) { continue; }
            for(const BcFormat format : category.formats) {
                if(!contains(options.formats, format)) { continue; }
                for(Encoder* encoder : encoders) {
                    if(!encoder->supports(format)) { continue; }
                    for(const std::string_view preset : encoder->presets(format)) {
                        if(!contains(options.presets, std::string{preset})) { continue; }
                        const auto add = [&](bool perceptual) {
                            if(options.completed.contains(job_key(image.name, format_info(format).id, encoder->name(), preset, perceptual))) { return; }
                            jobs.push_back(Job{.image = index, .format = format, .encoder = encoder, .preset = std::string{preset}, .perceptual = perceptual});
                        };
                        if(options.uniform) { add(false); }
                        if(options.perceptual && category.srgb && encoder->supports_perceptual(format)) { add(true); }
                    }
                }
            }
        }
        return jobs;
    }

    struct SourceCache::Impl {
        static constexpr usize capacity = 2;
        std::vector<std::pair<usize, std::shared_ptr<const Source>>> recent;  // most recently used first
        std::vector<usize> skipped;

        auto get(std::span<const CorpusImage> images, usize index, const RunOptions& options, const RunCallbacks& callbacks) -> std::shared_ptr<const Source> {
            if(std::ranges::contains(skipped, index)) { return nullptr; }
            for(usize i = 0; i < recent.size(); ++i) {
                if(recent[i].first == index) {
                    std::rotate(recent.begin(), recent.begin() + s_cast<isize>(i), recent.begin() + s_cast<isize>(i) + 1);
                    return recent.front().second;
                }
            }
            const CorpusImage& image = images[index];
            // Drop the oldest source before loading the next, so at most `capacity` large images are held at once.
            if(recent.size() >= capacity) { recent.pop_back(); }
            auto source = load_source(image);
            if(!source) {
                callbacks.note(fmt::format("skipping {}: {}", image.name, source.error()));
                skipped.push_back(index);
                return nullptr;
            }
            const u64 pixels = s_cast<u64>(source->width) * source->height;
            if(options.max_pixels != 0 && pixels > options.max_pixels) {
                callbacks.note(fmt::format("skipping {}: {}x{} is above --max-pixels", image.name, source->width, source->height));
                skipped.push_back(index);
                return nullptr;
            }
            recent.insert(recent.begin(), {index, std::make_shared<const Source>(std::move(*source))});
            return recent.front().second;
        }
    };

    SourceCache::SourceCache() :
        impl{std::make_unique<Impl>()} {}

    SourceCache::~SourceCache() = default;

    auto probe_pixels(const CorpusImage& image) -> std::expected<u64, std::string> {
        if(image.category->hdr) {
            auto loaded = load_hdr(image.path);
            if(!loaded) { return std::unexpected{loaded.error()}; }
            return loaded->pixel_count();
        }
        auto loaded = load_ldr(image.path);
        if(!loaded) { return std::unexpected{loaded.error()}; }
        return loaded->pixel_count();
    }

    auto run_job(std::span<const CorpusImage> images, const Job& job, SourceCache& cache, const RunOptions& options, const RunCallbacks& callbacks)
        -> std::optional<Result> {
        const CorpusImage& image = images[job.image];
        const CategoryInfo& category = *image.category;
        if(callbacks.phase) { callbacks.phase(JobPhase{.kind = JobPhase::Kind::loading}); }
        const auto source = cache.impl->get(images, job.image, options, callbacks);
        if(source == nullptr) { return std::nullopt; }
        const u64 pixels = s_cast<u64>(source->width) * source->height;

        const BcFormat format = job.format;
        const FormatInfo& info = format_info(format);
        Encoder* encoder = job.encoder;
        const std::string_view preset = job.preset;
        EncodeInput input = make_input(*source, format, category.srgb);
        input.perceptual = job.perceptual;
        std::vector<u8> blocks(compressed_size(format, input.width(), input.height()));

        Result result;
        result.image = image.name;
        result.category = std::string{category.id};
        result.width = source->width;
        result.height = source->height;
        result.format = format;
        result.encoder = std::string{encoder->name()};
        result.preset = std::string{preset};
        result.perceptual = job.perceptual;
        result.cpu = options.cpu;

        encoder->prepare(format, preset);
        const u32 threads_before = platform::process_thread_count();
        auto timing = time_encoder(*encoder, input, preset, blocks, options, callbacks);
        const u32 threads_after = platform::process_thread_count();
        if(!timing) {
            callbacks.note(fmt::format("{} {} {} failed: {}", image.name, info.name, result.label(), timing.error()));
            return std::nullopt;
        }
        result.ms_min = timing->min * 1000.0;
        result.ms_median = timing->median * 1000.0;
        result.ms_mean = timing->mean * 1000.0;
        result.runs = timing->runs;
        result.mpix_s = s_cast<f64>(pixels) / timing->median / 1e6;
        result.other_cpu = timing->other_cpu;
        result.multithreaded = timing->other_cpu > multithreaded_threshold;
        if(result.multithreaded) {
            callbacks.note(fmt::format("warning: {} used other threads ({:.0f}% extra CPU, {} -> {} threads); its timing is not single-threaded", result.label(),
                timing->other_cpu * 100.0, threads_before, threads_after));
        }
        if(callbacks.phase) { callbacks.phase(JobPhase{.kind = JobPhase::Kind::metrics, .runs = timing->runs, .encode_seconds = 0.0, .timed_seconds = timing->mean * timing->runs}); }
        result.deflate_bytes = deflate_size(blocks);
        result.deflate_bpp = s_cast<f64>(result.deflate_bytes) * 8.0 / (s_cast<f64>(input.width()) * input.height());

        const MetricSet& metrics = options.metrics;
        ImageRgba8 flip_map;
        ImageRgba8* flip_map_out = options.dump_dir ? &flip_map : nullptr;
        if(info.hdr) {
            const ImageRgbaF32 decoded = decode_bc6h(blocks, input.width(), input.height());
            const HdrError error = compare_hdr(source->hdr, decoded, source->width, source->height);
            result.mpsnr = error.mpsnr;
            result.log_rmse = error.log_rmse;
            result.hdr_rmse = error.rmse;
            if(metrics.blocks) {
                const BlockError worst = block_error_hdr(source->hdr, decoded, source->width, source->height, options.bad_block_db);
                result.block_psnr_p1 = worst.psnr_p1;
                result.block_psnr_min = worst.psnr_min;
                result.bad_block_share = worst.bad_share;
            }
            if(metrics.flip) {
                const FlipError flip = flip_hdr(source->hdr, decoded, source->width, source->height, options.flip_ppd, flip_map_out);
                result.flip_mean = flip.mean;
                result.flip_p99 = flip.p99;
            }
            if(options.dump_dir) { dump(*options.dump_dir, result, false, blocks, nullptr, &decoded, flip_map_out, callbacks); }
        } else {
            const ImageRgba8 decoded = decode_ldr(format, blocks, input.width(), input.height());
            result.ldr = compare_ldr(source->ldr, decoded, source->width, source->height, info.channels, source->has_alpha);
            if(metrics.msssim) {
                const MultiScaleSsim multi = ssim_multiscale(source->ldr, decoded, source->width, source->height, info.channels);
                result.msssim = multi.msssim;
                if(metrics.ssim) { result.ssim = multi.ssim; }
            } else if(metrics.ssim) {
                result.ssim = ssim(source->ldr, decoded, source->width, source->height, info.channels);
            }
            if(metrics.blocks) {
                const BlockError worst = block_error_ldr(source->ldr, decoded, source->width, source->height, info.channels, options.bad_block_db);
                result.block_psnr_p1 = worst.psnr_p1;
                result.block_psnr_min = worst.psnr_min;
                result.bad_block_share = worst.bad_share;
            }
            // Perceptual colour metrics only mean something for colour the eye sees: sRGB colour textures in RGB formats.
            const bool colour = category.srgb && (info.channels == Channels::RGB || info.channels == Channels::RGBA);
            if(colour && metrics.flip) {
                const FlipError flip = flip_ldr(source->ldr, decoded, source->width, source->height, options.flip_ppd, flip_map_out);
                result.flip_mean = flip.mean;
                result.flip_p99 = flip.p99;
            }
            if(colour && metrics.deltae) {
                const DeltaE de = delta_e_2000(source->ldr, decoded, source->width, source->height);
                result.de00_mean = de.mean;
                result.de00_p99 = de.p99;
            }
            if(category.normal) {
                const AngularError angle = angular_error(source->ldr, decoded, source->width, source->height, format);
                result.ang_mean = angle.mean;
                result.ang_rms = angle.rms;
                result.ang_p99 = angle.p99;
                result.ang_max = angle.max;
            }
            if(options.dump_dir) { dump(*options.dump_dir, result, category.srgb, blocks, &decoded, nullptr, flip_map_out, callbacks); }
        }
        return result;
    }

    auto run_benchmark(std::span<const CorpusImage> images, const RunOptions& options, const RunCallbacks& callbacks) -> std::vector<Result> {
        std::vector<Result> results;
        SourceCache cache;
        const std::vector<Job> jobs = enumerate_jobs(images, options);
        for(usize i = 0; i < jobs.size(); ++i) {
            auto result = run_job(images, jobs[i], cache, options, callbacks);
            if(callbacks.progress) { callbacks.progress(i + 1, jobs.size()); }
            if(!result) { continue; }
            callbacks.result(*result);
            results.push_back(std::move(*result));
        }
        return results;
    }
}
