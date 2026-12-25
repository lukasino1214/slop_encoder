#include <run/measure.hpp>

#include <encoders/registry.hpp>
#include <platform/platform.hpp>

namespace slopbench {
    namespace {
        using Clock = std::chrono::steady_clock;

        template<typename T>
        auto contains(const std::vector<T>& list, const T& value) -> bool {
            return list.empty() || std::ranges::find(list, value) != list.end();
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
        const auto source = cache.impl->get(images, job.image, options, callbacks.note);
        if(source == nullptr) { return std::nullopt; }
        const u64 pixels = s_cast<u64>(source->width) * source->height;

        const BcFormat format = job.format;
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
            callbacks.note(fmt::format("{} {} {} failed: {}", image.name, format_info(format).name, result.label(), timing.error()));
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
        score(*source, format, blocks, options, callbacks.note, result);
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
