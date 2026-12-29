#include <run/corpus.hpp>
#include <run/decode_bench.hpp>
#include <run/gpu_runner.hpp>
#include <run/kernels.hpp>
#include <run/parallel.hpp>
#include <run/report.hpp>
#include <run/runner.hpp>
#include <run/selftest.hpp>
#include <encoders/registry.hpp>
#include <image/image.hpp>
#include <platform/platform.hpp>

#include <slop/slop.hpp>

#include <cxxopts.hpp>
#include <fmt/ranges.h>

#include <charconv>
#include <cmath>
#include <regex>

#if defined(_WIN32)
#include <windows.h>
#include <shellapi.h>
#endif

using namespace slopbench;

namespace {
    // Arguments as UTF-8 strings. On Windows they are read as UTF-16 so non-ASCII paths survive.
    auto arguments(int argc, char** argv) -> std::vector<std::string> {
        std::vector<std::string> result;
#if defined(_WIN32)
        static_cast<void>(argc);
        static_cast<void>(argv);
        int count = 0;
        LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &count);
        if(wide == nullptr) { return result; }
        for(int i = 0; i < count; ++i) { result.push_back(path_to_utf8(std::filesystem::path{wide[i]})); }
        LocalFree(s_cast<HLOCAL>(wide));
#else
        for(int i = 0; i < argc; ++i) { result.emplace_back(argv[i]); }
#endif
        return result;
    }

    auto split_list(const std::string& text) -> std::vector<std::string> {
        std::vector<std::string> items;
        std::string current;
        for(const char c : text) {
            if(c == ',') {
                if(!current.empty()) { items.push_back(current); }
                current.clear();
            } else if(c != ' ') {
                current += c;
            }
        }
        if(!current.empty()) { items.push_back(current); }
        return items;
    }

    // Default assets folder: ./assets, else the one in the source tree (so the binary runs from build/).
    auto default_assets() -> std::filesystem::path {
        std::error_code error;
        if(std::filesystem::is_directory("assets", error)) { return "assets"; }
#if defined(SLOP_SOURCE_DIR)
        return (std::filesystem::path{SLOP_SOURCE_DIR} / "assets").make_preferred();
#else
        return "assets";
#endif
    }

    auto command_list(const std::filesystem::path& assets) -> i32 {
        fmt::println("Formats:");
        for(const BcFormat format : all_formats) {
            const FormatInfo& info = format_info(format);
            std::string encoders;
            for(Encoder* encoder : all_encoders()) {
                if(encoder->supports(format)) { encoders += fmt::format("{}{}", encoders.empty() ? "" : ", ", encoder->name()); }
            }
            fmt::println("  {:<5} {:>2} bpp  {}", info.name, bits_per_pixel(format), encoders.empty() ? "(no encoder yet)" : encoders);
        }

        fmt::println("\nEncoders:");
        for(Encoder* encoder : all_encoders()) {
            fmt::println("  {} {}", encoder->name(), encoder->version());
            for(const BcFormat format : all_formats) {
                if(!encoder->supports(format)) { continue; }
                std::string presets;
                for(const auto preset : encoder->presets(format)) { presets += fmt::format("{}{}", presets.empty() ? "" : ", ", preset); }
                fmt::println("    {:<5} {}{}", format_info(format).name, presets, encoder->supports_perceptual(format) ? "  (+p)" : "");
            }
        }

        fmt::println("  (+p) = also runs with perceptual weighting on sRGB colour textures");

        fmt::println("\nCorpus ({}):", path_to_utf8(assets));
        auto images = scan_corpus(assets);
        if(!images) {
            fmt::println("  {}", images.error());
            return 0;
        }
        for(const auto& category : all_categories()) {
            usize count = 0;
            u64 bytes = 0;
            for(const auto& image : *images) {
                if(image.category == &category) {
                    ++count;
                    bytes += image.file_size;
                }
            }
            std::string formats;
            for(const BcFormat format : category.formats) { formats += fmt::format("{}{}", formats.empty() ? "" : " ", format_info(format).name); }
            fmt::println("  {:<13} {:>4} images {:>8.1f} MB  -> {:<14} {}", category.id, count, s_cast<f64>(bytes) / (1024.0 * 1024.0), formats, category.description);
        }
        return 0;
    }

    // Decodes every corpus image and prints its size, alpha and (HDR) value range: checks that all of them load
    // and shows which are large before a long run.
    auto command_corpus(const std::filesystem::path& assets) -> i32 {
        auto images = scan_corpus(assets);
        if(!images) {
            fmt::println(stderr, "{}", images.error());
            return 1;
        }
        u32 failures = 0;
        f64 total_mpix = 0;
        for(const auto& image : *images) {
            if(image.category->hdr) {
                auto loaded = load_hdr(image.path);
                if(!loaded) {
                    fmt::println("  FAIL  {}", loaded.error());
                    ++failures;
                    continue;
                }
                f32 max = 0;
                usize negative = 0;
                usize invalid = 0;
                for(usize i = 0; i < loaded->data.size(); ++i) {
                    if(i % 4 == 3) { continue; }
                    const f32 v = loaded->data[i];
                    if(std::isnan(v) || std::isinf(v)) {
                        ++invalid;
                    } else {
                        max = std::max(max, v);
                        negative += v < 0.0f ? 1u : 0u;
                    }
                }
                total_mpix += s_cast<f64>(loaded->pixel_count()) / 1e6;
                fmt::println("  {:>5}x{:<5} {:>6.1f} Mpix  max {:>10.2f}{}{}  {}", loaded->width, loaded->height, s_cast<f64>(loaded->pixel_count()) / 1e6, max,
                    negative > 0 ? fmt::format("  {} negative", negative) : std::string{}, invalid > 0 ? fmt::format("  {} NaN/inf", invalid) : std::string{}, image.name);
            } else {
                auto loaded = load_ldr(image.path);
                if(!loaded) {
                    fmt::println("  FAIL  {}", loaded.error());
                    ++failures;
                    continue;
                }
                total_mpix += s_cast<f64>(loaded->pixel_count()) / 1e6;
                fmt::println("  {:>5}x{:<5} {:>6.1f} Mpix  {:<17}  {}", loaded->width, loaded->height, s_cast<f64>(loaded->pixel_count()) / 1e6,
                    has_alpha(*loaded) ? "alpha" : "opaque", image.name);
            }
        }
        fmt::println("\n{} images, {:.1f} Mpix, {} failed to load", images->size(), total_mpix, failures);
        return failures == 0 ? 0 : 1;
    }

    // The options run and gpu share: which images and presets, how long to time, what to measure. False (with a message)
    // when one is wrong.
    auto parse_selection(const cxxopts::ParseResult& args, RunOptions& options) -> bool {
        if(args.count("presets") > 0) { options.presets = split_list(args["presets"].as<std::string>()); }
        if(args.count("categories") > 0) { options.categories = split_list(args["categories"].as<std::string>()); }
        if(args.count("formats") > 0) {
            for(const auto& text : split_list(args["formats"].as<std::string>())) {
                const auto format = parse_format(text);
                if(!format) {
                    fmt::println(stderr, "unknown format '{}' (bc1, bc2, bc3, bc4, bc5, bc6h, bc7)", text);
                    return false;
                }
                options.formats.push_back(*format);
            }
        }
        for(const auto& id : options.categories) {
            if(find_category(id) == nullptr) {
                fmt::println(stderr, "unknown category '{}' (see `slopbench list`)", id);
                return false;
            }
        }
        if(args.count("filter") > 0) {
            try {
                options.filter = std::regex{args["filter"].as<std::string>(), std::regex::icase};
            } catch(const std::regex_error& error) {
                fmt::println(stderr, "bad --filter: {}", error.what());
                return false;
            }
        }
        if(args.count("weighting") > 0) {
            options.uniform = false;
            options.perceptual = false;
            for(const auto& text : split_list(args["weighting"].as<std::string>())) {
                if(text == "uniform") {
                    options.uniform = true;
                } else if(text == "perceptual") {
                    options.perceptual = true;
                } else {
                    fmt::println(stderr, "unknown weighting '{}' (uniform, perceptual)", text);
                    return false;
                }
            }
        }
        options.max_pixels = args["max-pixels"].as<u64>();
        options.min_runs = std::max(1u, args["min-runs"].as<u32>());
        options.min_time = args["min-time"].as<f64>();
        if(args.count("dump-dir") > 0) { options.dump_dir = utf8_to_path(args["dump-dir"].as<std::string>()); }
        if(args.count("skip-metrics") > 0) {
            auto metrics = skip_metrics(args["skip-metrics"].as<std::string>());
            if(!metrics) {
                fmt::println(stderr, "bad --skip-metrics: {}", metrics.error());
                return false;
            }
            options.metrics = *metrics;
        }
        options.flip_ppd = args["flip-ppd"].as<f32>();
        options.bad_block_db = args["bad-block-db"].as<f64>();
        if(!(options.flip_ppd >= 0.0f) || !std::isfinite(options.flip_ppd)) {
            fmt::println(stderr, "bad --flip-ppd: must be >= 0 (0 = FLIP's default)");
            return false;
        }
        return true;
    }

    auto command_run(const cxxopts::ParseResult& args, const std::filesystem::path& assets, std::span<const std::string> argument_list) -> i32 {
        std::string command_line;
        for(const auto& arg : argument_list) { command_line += (command_line.empty() ? "" : " ") + arg; }
        RunOptions options;
        if(args.count("encoders") > 0) { options.encoders = split_list(args["encoders"].as<std::string>()); }
        if(!parse_selection(args, options)) { return 1; }
        for(const auto& name : options.encoders) {
            if(find_encoder(name) == nullptr) {
                fmt::println(stderr, "unknown encoder '{}' (see `slopbench list`)", name);
                return 1;
            }
        }

        auto images = scan_corpus(assets);
        if(!images) {
            fmt::println(stderr, "{}", images.error());
            return 1;
        }

        // Worker process of a parallel run (started by run_parallel, not by hand).
        if(args.count("worker-cpu") > 0) {
            options.cpu = args["worker-cpu"].as<u32>();
            if(const std::string problems = platform::pin_benchmark_thread(options.cpu); !problems.empty()) {
                fmt::println(stderr, "warning: worker on CPU {}: {}", options.cpu, problems);
            }
            return run_worker(*images, options);
        }

        u32 jobs = args["jobs"].as<u32>();
        if(jobs == 0) { jobs = auto_job_count(); }
        std::vector<u32> cpus;
        if(jobs > 1) {
            cpus = worker_cpus(jobs);
            if(cpus.size() < jobs) { fmt::println("warning: --jobs {} is more than the {} logical CPUs; using {}", jobs, cpus.size(), cpus.size()); }
            jobs = s_cast<u32>(cpus.size());
        }
        const bool parallel = jobs > 1;

        const u32 core = args["core"].as<u32>();
        options.cpu = core;
        RunMetadata metadata;
        metadata.started = timestamp_iso();
        metadata.cpu = platform::cpu_name();
        metadata.core = core;
        metadata.logical_cores = platform::logical_core_count();
        metadata.jobs = jobs;
        metadata.worker_cpus = cpus;
        // A parallel run's coordinator only hands out jobs; each worker pins itself.
        if(!parallel) { metadata.pin_problems = platform::pin_benchmark_thread(core); }
        metadata.os = platform::os_name();
        metadata.compiler = std::string{platform::compiler()};
        metadata.flags = platform::compile_flags();
        metadata.build_type = std::string{platform::build_type()};
#if defined(SLOP_SOURCE_DIR)
        metadata.git_revision = platform::git_revision(SLOP_SOURCE_DIR);
#endif
        metadata.command_line = command_line;
        metadata.min_runs = options.min_runs;
        metadata.min_time = options.min_time;
        for(Encoder* encoder : all_encoders()) {
            if(options.encoders.empty() || std::ranges::find(options.encoders, std::string{encoder->name()}) != options.encoders.end()) {
                metadata.encoders.emplace_back(std::string{encoder->name()}, std::string{encoder->version()});
            }
        }

        if(parallel) {
            const usize physical = platform::physical_cores().size();
            fmt::println("slopbench: {}, {} workers on CPUs {}, {} {} ({})", metadata.cpu, jobs, fmt::join(cpus, ","), metadata.compiler, metadata.build_type, metadata.flags);
            if(jobs > physical) {
                fmt::println("warning: {} workers on {} physical cores: some share a core with an SMT sibling, which slows both and skews their timings", jobs, physical);
            }
        } else {
            fmt::println("slopbench: {} on core {}, {} {} ({})", metadata.cpu, core, metadata.compiler, metadata.build_type, metadata.flags);
        }
        if(!metadata.pin_problems.empty()) { fmt::println("warning: {}", metadata.pin_problems); }
        if(metadata.build_type != "Release" && metadata.build_type != "RelWithDebInfo") {
            fmt::println("warning: this is a {} build; timings are not representative", metadata.build_type);
        }

        // How progress is shown: the live dashboard needs a parallel run and an interactive terminal.
        const std::string ui = args["ui"].as<std::string>();
        if(ui != "auto" && ui != "dashboard" && ui != "lines") {
            fmt::println(stderr, "unknown --ui '{}' (auto, dashboard, lines)", ui);
            return 1;
        }
        if(ui == "dashboard" && !parallel) { fmt::println("note: the dashboard needs --jobs above 1; printing lines"); }
        const bool dashboard = parallel && (ui == "dashboard" || (ui == "auto" && platform::stdout_is_terminal()));

        // Output files: new ones, or the CSV of an earlier run to continue (--resume).
        const std::filesystem::path out_dir = utf8_to_path(args["out"].as<std::string>());
        std::filesystem::path csv_path;
        std::vector<Result> previous;
        f64 previous_wall = 0;
        const bool resuming = args.count("resume") > 0;
        if(resuming) {
            const std::string which = args["resume"].as<std::string>();
            if(which == "latest") {
                std::error_code error;
                std::filesystem::file_time_type newest{};
                for(const auto& entry : std::filesystem::directory_iterator(out_dir, error)) {
                    if(entry.path().extension() != ".csv") { continue; }
                    const auto time = entry.last_write_time(error);
                    if(csv_path.empty() || time > newest) {
                        csv_path = entry.path();
                        newest = time;
                    }
                }
                if(csv_path.empty()) {
                    fmt::println(stderr, "--resume latest: no results CSV in {}", path_to_utf8(out_dir));
                    return 1;
                }
            } else {
                csv_path = utf8_to_path(which);
            }
            auto rows = read_results_csv(csv_path);
            if(!rows) {
                fmt::println(stderr, "cannot resume: {}", rows.error());
                return 1;
            }
            previous = std::move(*rows);
            for(const Result& r : previous) { options.completed.insert(job_key(r.image, format_info(r.format).id, r.encoder, r.preset, r.perceptual)); }

            // Carry the metadata over, and warn when this session's timings would not be comparable with the earlier ones.
            auto json = csv_path;
            json.replace_extension(".json");
            const auto old = read_metadata_fields(json);
            if(old.empty()) {
                fmt::println("warning: {} not found; cannot check that the earlier session used the same settings", path_to_utf8(json));
            } else {
                const auto field = [&old](std::string_view key) -> std::string {
                    const auto found = old.find(key);
                    return found == old.end() ? std::string{} : found->second;
                };
                const auto unquote = [](std::string text) {
                    if(text.size() >= 2 && text.front() == '"' && text.back() == '"') { text = text.substr(1, text.size() - 2); }
                    std::string out;
                    for(usize k = 0; k < text.size(); ++k) {
                        if(text[k] == '\\' && k + 1 < text.size()) { ++k; }
                        out += text[k];
                    }
                    return out;
                };
                if(const std::string started = field("started"); !started.empty()) { metadata.started = unquote(started); }
                const std::string resumed = field("resumed");
                static const std::regex quoted{R"re("((?:[^"\\]|\\.)*)")re"};
                for(auto it = std::sregex_iterator(resumed.begin(), resumed.end(), quoted); it != std::sregex_iterator(); ++it) { metadata.resumed.push_back(unquote((*it)[0].str())); }
                metadata.resumed.push_back(timestamp_iso());
                if(const std::string wall = field("wall_time_s"); !wall.empty()) { std::from_chars(wall.data(), wall.data() + wall.size(), previous_wall); }
                const std::array<std::pair<std::string_view, std::string>, 5> same = {{
                    {"min_runs", fmt::format("{}", metadata.min_runs)},
                    {"min_time_s", fmt::format("{}", metadata.min_time)},
                    {"git_revision", json_quote(metadata.git_revision)},
                    {"compiler", json_quote(metadata.compiler)},
                    {"flags", json_quote(metadata.flags)},
                }};
                for(const auto& [key, now] : same) {
                    if(const std::string before = field(key); !before.empty() && before != now) {
                        fmt::println("warning: {} was {} in the earlier session and is {} now; timings of the two sessions may not be comparable", key, before, now);
                    }
                }
            }
            fmt::println("resuming {}: {} results already there", path_to_utf8(csv_path), previous.size());
        } else {
            csv_path = out_dir / (timestamp_for_file_name() + ".csv");
        }
        auto json_path = csv_path;
        json_path.replace_extension(".json");
        CsvReport csv{csv_path, resuming};
        if(!csv.ok()) {
            fmt::println(stderr, "cannot write {}", path_to_utf8(csv_path));
            return 1;
        }
        (void)write_metadata(json_path, metadata, previous.size(), previous_wall);

        // Ctrl+C in a parallel run: stop the workers, tidy the terminal, summarise what finished.
        if(parallel) { platform::install_interrupt_flag(); }

        const auto start = std::chrono::steady_clock::now();
        usize finished = 0;
        usize total = 0;
        const RunCallbacks callbacks{
            .result =
                [&](const Result& result) {
                    csv.add(result);
                    if(dashboard) { return; }  // the dashboard shows it
                    fmt::println("[{}/{}] {}", finished, total, format_progress(result));
                    std::fflush(stdout);
                },
            .progress =
                [&](usize done, usize count) {
                    finished = done;
                    total = count;
                },
            .note =
                [](std::string_view text) {
                    fmt::println("{}", text);
                    std::fflush(stdout);
                },
            .phase = {},
        };
        std::vector<Result> results;
        bool interrupted = false;
        if(parallel) {
            const ParallelOptions parallel_options{
                .cpus = cpus,
                .executable = platform::executable_path(),
                .arguments = std::vector<std::string>(argument_list.begin() + (argument_list.empty() ? 0 : 1), argument_list.end()),
                .dashboard = dashboard,
                .title = fmt::format("slopbench  -j {}  {}", jobs, metadata.cpu),
                .resumed = previous.size(),
            };
            ParallelRun run = run_parallel(*images, options, parallel_options, callbacks);
            results = std::move(run.results);
            interrupted = run.interrupted;
            finished = run.finished;
            total = run.total;
        } else {
            results = run_benchmark(*images, options, callbacks);
        }
        const f64 wall = std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
        const usize new_results = results.size();
        std::vector<Result> all = std::move(previous);
        all.insert(all.end(), std::make_move_iterator(results.begin()), std::make_move_iterator(results.end()));
        if(auto written = write_metadata(json_path, metadata, all.size(), previous_wall + wall); !written) { fmt::println(stderr, "{}", written.error()); }

        if(resuming && total == 0 && !interrupted) { fmt::println("nothing left to do: every job of this selection is already in {}", path_to_utf8(csv_path)); }
        if(all.empty()) {
            fmt::println("No results: no image, format and encoder matched (see `slopbench list`).");
            return 1;
        }
        fmt::print("{}", format_summary(all));
        if(interrupted) {
            fmt::println("\ninterrupted after {} of {} jobs; continue with the same command plus --resume {}", finished, total, path_to_utf8(csv_path));
        }
        fmt::println("\n{} results ({} new) in {:.1f} s -> {}", all.size(), new_results, wall, path_to_utf8(csv_path));
        return interrupted ? 130 : 0;
    }

#if defined(SLOPBENCH_CUDA)
    auto command_gpu(const cxxopts::ParseResult& args, const std::filesystem::path& assets, std::span<const std::string> argument_list) -> i32 {
        for(const char* option : {"encoders", "jobs", "resume", "worker-cpu"}) {
            if(args.count(option) > 0) {
                fmt::println(stderr, "--{} is not an option of slopbench gpu (one encoder, one job at a time)", option);
                return 1;
            }
        }
        RunOptions options;
        if(!parse_selection(args, options)) { return 1; }
        for(const auto& preset : options.presets) {
            if(std::ranges::none_of(slop::all_qualities, [&preset](slop::Quality tier) { return preset == slop::to_string(tier); })) {
                fmt::println(stderr, "unknown preset '{}' (realtime, fast, balanced, high, production)", preset);
                return 1;
            }
        }
        // texbench's settings for GPU runs, and only the metrics its GPU rows have.
        if(args.count("min-runs") == 0) { options.min_runs = 20; }
        options.metrics = MetricSet{.ssim = options.metrics.ssim, .msssim = false, .blocks = false, .flip = false, .deltae = false};

        const auto gpu = open_gpu();
        if(!gpu) {
            fmt::println(stderr, "{}", gpu.error());
            return 1;
        }
        auto images = scan_corpus(assets);
        if(!images) {
            fmt::println(stderr, "{}", images.error());
            return 1;
        }
        options.cpu = args["core"].as<u32>();
        RunMetadata metadata;
        metadata.started = timestamp_iso();
        metadata.cpu = platform::cpu_name();
        metadata.core = options.cpu;
        metadata.logical_cores = platform::logical_core_count();
        metadata.pin_problems = platform::pin_benchmark_thread(options.cpu);
        metadata.os = platform::os_name();
        metadata.compiler = std::string{platform::compiler()};
        metadata.flags = platform::compile_flags();
        metadata.build_type = std::string{platform::build_type()};
#if defined(SLOP_SOURCE_DIR)
        metadata.git_revision = platform::git_revision(SLOP_SOURCE_DIR);
#endif
        for(const auto& arg : argument_list) { metadata.command_line += (metadata.command_line.empty() ? "" : " ") + arg; }
        metadata.min_runs = options.min_runs;
        metadata.min_time = options.min_time;
        metadata.encoders.emplace_back("slop_cuda", slop::version());
        metadata.gpu_json = gpu_json(*gpu);

        fmt::println("slopbench gpu: {} (driver {}, CUDA {}, compute capability {}), host thread on core {} of {}, {} {}", gpu->name, gpu->driver, gpu->cuda, gpu->capability, options.cpu,
            metadata.cpu, metadata.compiler, metadata.build_type);
        if(!metadata.pin_problems.empty()) { fmt::println("warning: {}", metadata.pin_problems); }
        if(metadata.build_type != "Release" && metadata.build_type != "RelWithDebInfo") {
            fmt::println("warning: this is a {} build; timings are not representative", metadata.build_type);
        }
        if(!gpu->load_available) {
            fmt::println("note: cannot read the GPU load");
        } else if(gpu->utilization > gpu_busy_percent) {
            std::string who;
            for(const auto& p : gpu->processes) {
                if(p.sm_percent > 0) { who += fmt::format("{}{} ({}%)", who.empty() ? ": " : ", ", p.name, p.sm_percent); }
            }
            fmt::println("warning: the GPU is {}% busy before the run starts{}; close other GPU programs for stable timings", gpu->utilization, who);
        }

        const std::filesystem::path csv_path = utf8_to_path(args["out"].as<std::string>()) / ("gpu-" + timestamp_for_file_name() + ".csv");
        auto json_path = csv_path;
        json_path.replace_extension(".json");
        GpuCsvReport csv{csv_path};
        if(!csv.ok()) {
            fmt::println(stderr, "cannot write {}", path_to_utf8(csv_path));
            return 1;
        }
        (void)write_metadata(json_path, metadata, 0, 0.0);

        const auto start = std::chrono::steady_clock::now();
        usize finished = 0;
        usize total = 0;
        const GpuRunCallbacks callbacks{
            .result =
                [&](const GpuResult& result) {
                    csv.add(result);
                    fmt::println("[{}/{}] {}", finished, total, format_gpu_progress(result));
                    std::fflush(stdout);
                },
            .progress =
                [&](usize done, usize count) {
                    finished = done;
                    total = count;
                },
            .note =
                [](std::string_view text) {
                    fmt::println("{}", text);
                    std::fflush(stdout);
                },
        };
        const GpuRun run = run_gpu_benchmark(*images, options, *gpu, callbacks);
        const f64 wall = std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
        if(auto written = write_metadata(json_path, metadata, run.results.size(), wall); !written) { fmt::println(stderr, "{}", written.error()); }
        if(run.results.empty()) {
            fmt::println("No results: no image of the CUDA encoders' formats matched (see `slopbench list`).");
            return 1;
        }
        fmt::print("{}", format_gpu_summary(run.results));
        fmt::println("\n{} results in {:.1f} s -> {}", run.results.size(), wall, path_to_utf8(csv_path));
        fmt::println("{}", run.mismatches == 0 ? std::string{"every result has the bytes of the CPU encoder"} : fmt::format("ERROR: {} results differ from the CPU encoder", run.mismatches));
        if(run.failures > 0) { fmt::println("ERROR: {} jobs failed", run.failures); }
        return run.mismatches == 0 && run.failures == 0 ? 0 : 1;
    }
#endif
}

auto main(int argc, char** argv) -> i32 {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        cxxopts::Options parser("slopbench", "Single-threaded CPU benchmark of the slop BCn encoder against reference encoders: speed and quality (PSNR, SSIM, MS-SSIM, worst blocks, FLIP, CIEDE2000, angular error)");
        parser.positional_help("<run|list|corpus|selftest|kernels|gpu>");
        // clang-format off
        parser.add_options()
            ("command", "run, list, corpus (decode and describe every image), selftest, kernels (the BC1-BC3 colour, BC4/BC5 channel, BC6H and BC7 kernels of every instruction set on the corpus blocks), decode (slop::decode against bcdec on the corpus: speed and agreement), or gpu (the CUDA encoders, in builds with SLOP_CUDA)", cxxopts::value<std::string>()->default_value("list"), "<command>")
            ("assets", "Corpus folder with one subfolder per category", cxxopts::value<std::string>(), "<folder>")
            ("encoders", "Comma-separated encoders (default: all)", cxxopts::value<std::string>(), "<list>")
            ("presets", "Comma-separated presets (default: every preset of each encoder)", cxxopts::value<std::string>(), "<list>")
            ("formats", "Comma-separated formats: bc1,bc2,bc3,bc4,bc5,bc6h,bc7 (default: all of each category)", cxxopts::value<std::string>(), "<list>")
            ("categories", "Comma-separated categories (default: all)", cxxopts::value<std::string>(), "<list>")
            ("weighting", "Comma-separated error weightings: uniform,perceptual (default: both; perceptual only for sRGB colour textures and encoders marked +p)", cxxopts::value<std::string>(), "<list>")
            ("filter", "Only images whose name matches this regex (case-insensitive)", cxxopts::value<std::string>(), "<regex>")
            ("max-pixels", "Skip images with more pixels (0: no limit)", cxxopts::value<u64>()->default_value("0"), "<n>")
            ("core", "Logical core the benchmark thread is pinned to (serial runs, --jobs 1)", cxxopts::value<u32>()->default_value("2"), "<n>")
            ("j,jobs", "Worker processes, each single-threaded and pinned to its own physical core; 0 = auto (physical cores - 1, core 0 left free)", cxxopts::value<u32>()->default_value("1"), "<n>")
            ("ui", "Progress display: auto (live dashboard for parallel runs in a terminal), dashboard, lines", cxxopts::value<std::string>()->default_value("auto"), "<mode>")
            ("resume", "Continue an interrupted run: skip the jobs already in this results CSV (or `latest` in --out) and append to it", cxxopts::value<std::string>(), "<csv|latest>")
            ("worker-cpu", "Internal: run as a worker of a parallel run, pinned to this logical CPU", cxxopts::value<u32>(), "<n>")
            ("min-runs", "Timed encodes per result, at least", cxxopts::value<u32>()->default_value("5"), "<n>")
            ("min-time", "Seconds of timed encoding per result, at least", cxxopts::value<f64>()->default_value("1.0"), "<s>")
            ("out", "Folder for the results CSV and JSON", cxxopts::value<std::string>()->default_value("results"), "<folder>")
            ("dump-dir", "Write each result's .dds, decoded .png and FLIP error map here", cxxopts::value<std::string>(), "<folder>")
            ("skip-metrics", "Comma-separated metrics not to compute, for quick runs: ssim,msssim,blocks,flip,deltae", cxxopts::value<std::string>(), "<list>")
            ("flip-ppd", "FLIP observer pixels per degree (0: FLIP's default, about 67)", cxxopts::value<f32>()->default_value("0"), "<ppd>")
            ("bad-block-db", "A 4x4 block below this PSNR counts toward bad_block_share", cxxopts::value<f64>()->default_value("30"), "<dB>")
            ("isas", "kernels: comma-separated instruction sets, and scalar for the BC6H and BC7 scalar encoders; decode: scalar, sse4.2, avx2, avx512 (default: every available one)", cxxopts::value<std::string>(), "<list>")
            ("tiers", "kernels: comma-separated tiers (default: all)", cxxopts::value<std::string>(), "<list>")
            ("modes", "kernels: comma-separated block sets: bc1, bc3, bc1a (BC1 with alpha threshold 128 on the alpha images), bc4, bc5, bc3a (BC3's alpha), bc6h, bc6hs (BC6H UF16 / SF16 on the HDR images), bc7, bc7a (BC7 on the images without / with alpha) (default: bc1,bc3)", cxxopts::value<std::string>(), "<list>")
            ("h,help", "Print usage");
        // clang-format on
        parser.parse_positional({"command"});

        const auto args = arguments(argc, argv);
        std::vector<const char*> raw_args;
        raw_args.reserve(args.size());
        for(const auto& arg : args) { raw_args.push_back(arg.c_str()); }
        cxxopts::ParseResult result;
        try {
            result = parser.parse(s_cast<int>(raw_args.size()), raw_args.data());
        } catch(const cxxopts::exceptions::exception& error) {
            fmt::println(stderr, "{}\n\n{}", error.what(), parser.help());
            return 1;
        }
        if(result.count("help") > 0) {
            fmt::println("{}", parser.help());
            return 0;
        }

        const std::filesystem::path assets = result.count("assets") > 0 ? utf8_to_path(result["assets"].as<std::string>()) : default_assets();
        const auto command = result["command"].as<std::string>();
        if(command == "list") { return command_list(assets); }
        if(command == "selftest") { return run_selftest() == 0 ? 0 : 1; }
        if(command == "corpus") { return command_corpus(assets); }
        if(command == "run") { return command_run(result, assets, args); }
        if(command == "gpu") {
#if defined(SLOPBENCH_CUDA)
            return command_gpu(result, assets, args);
#else
            fmt::println(stderr, "this build has no CUDA encoder (CMake option SLOP_CUDA)");
            return 1;
#endif
        }
        if(command == "decode") {
            DecodeBenchOptions options;
            options.assets = assets;
            if(result.count("categories") > 0) { options.categories = split_list(result["categories"].as<std::string>()); }
            if(result.count("filter") > 0) { options.filter = std::regex{result["filter"].as<std::string>(), std::regex::icase}; }
            options.max_pixels = result["max-pixels"].as<u64>();
            if(result.count("formats") > 0) {
                for(const auto& text : split_list(result["formats"].as<std::string>())) {
                    const auto format = parse_format(text);
                    if(!format) {
                        fmt::println(stderr, "unknown format '{}' (bc1, bc2, bc3, bc4, bc5, bc6h, bc7)", text);
                        return 1;
                    }
                    options.formats.push_back(*format);
                }
            }
            if(result.count("isas") > 0) { options.isas = split_list(result["isas"].as<std::string>()); }
            options.min_runs = result["min-runs"].as<u32>();
            options.min_time = result["min-time"].as<f64>();
            options.core = result["core"].as<u32>();
            return command_decode(options);
        }
        if(command == "kernels") {
            KernelBenchOptions options;
            options.assets = assets;
            if(result.count("categories") > 0) { options.categories = split_list(result["categories"].as<std::string>()); }
            if(result.count("filter") > 0) { options.filter = std::regex{result["filter"].as<std::string>(), std::regex::icase}; }
            options.max_pixels = result["max-pixels"].as<u64>();
            if(result.count("isas") > 0) { options.isas = split_list(result["isas"].as<std::string>()); }
            if(result.count("tiers") > 0) { options.tiers = split_list(result["tiers"].as<std::string>()); }
            if(result.count("modes") > 0) { options.modes = split_list(result["modes"].as<std::string>()); }
            if(result.count("weighting") > 0) {
                const auto weightings = split_list(result["weighting"].as<std::string>());
                options.uniform = std::ranges::find(weightings, "uniform") != weightings.end();
                options.perceptual = std::ranges::find(weightings, "perceptual") != weightings.end();
            }
            if(result.count("min-runs") > 0) { options.min_runs = result["min-runs"].as<u32>(); }
            if(result.count("min-time") > 0) { options.min_time = result["min-time"].as<f64>(); }
            options.core = result["core"].as<u32>();
            return command_kernels(options);
        }
        fmt::println(stderr, "unknown command '{}'\n\n{}", command, parser.help());
        return 1;
    } catch(const std::exception& error) {
        fmt::println(stderr, "Unhandled exception: {}", error.what());
        return 1;
    }
}
