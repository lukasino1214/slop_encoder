#include <run/parallel.hpp>

#include <run/dashboard.hpp>
#include <run/report.hpp>

#include <encoders/registry.hpp>
#include <platform/platform.hpp>

#include <atomic>
#include <charconv>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <queue>
#include <set>
#include <thread>

namespace slopbench {
    namespace {
        using Clock = std::chrono::steady_clock;

        // Below this estimated cost a worker prefers a job on an image it already has loaded over the costliest job.
        constexpr f64 affinity_seconds = 30.0;
        // A CPU whose worker died this often is given up.
        constexpr u32 max_worker_deaths = 3;

        // ---- Line protocol -------------------------------------------------------------------------------------
        // coordinator -> worker:  J <image name> <format id> <encoder> <preset> <0|1 perceptual>
        // worker -> coordinator:  R <result fields>   N <note>   D (job finished, with or without a result)
        // Fields are separated by tabs; tabs, newlines and backslashes inside a field are escaped.

        auto escape(std::string_view text) -> std::string {
            std::string out;
            out.reserve(text.size());
            for(const char c : text) {
                switch(c) {
                case '\\': out += "\\\\"; break;
                case '\t': out += "\\t"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                default: out += c;
                }
            }
            return out;
        }

        auto unescape(std::string_view text) -> std::string {
            std::string out;
            out.reserve(text.size());
            for(usize i = 0; i < text.size(); ++i) {
                if(text[i] != '\\' || i + 1 == text.size()) {
                    out += text[i];
                    continue;
                }
                switch(text[++i]) {
                case 't': out += '\t'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                default: out += text[i];
                }
            }
            return out;
        }

        auto split_fields(std::string_view line) -> std::vector<std::string> {
            std::vector<std::string> fields;
            usize start = 0;
            while(true) {
                const usize end = line.find('\t', start);
                fields.push_back(unescape(line.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start)));
                if(end == std::string_view::npos) { break; }
                start = end + 1;
            }
            return fields;
        }

        template<typename T>
        auto parse_number(const std::string& text, T& value) -> bool {
            const char* first = text.data();
            const char* last = text.data() + text.size();
            const auto [end, error] = std::from_chars(first, last, value);
            return error == std::errc{} && end == last;
        }

        auto job_line(std::span<const CorpusImage> images, const Job& job) -> std::string {
            return fmt::format("J\t{}\t{}\t{}\t{}\t{}", escape(images[job.image].name), format_info(job.format).id, escape(job.encoder->name()), escape(job.preset),
                job.perceptual ? 1 : 0);
        }

        auto job_description(std::span<const CorpusImage> images, const Job& job) -> std::string {
            return fmt::format("{} {} {}", images[job.image].name, format_info(job.format).name, job.label());
        }
    }

    auto auto_job_count() -> u32 {
        const usize cores = platform::physical_cores().size();
        return s_cast<u32>(std::max<usize>(1, cores - 1));
    }

    auto worker_cpus(u32 jobs) -> std::vector<u32> {
        const auto cores = platform::physical_cores();
        std::vector<u32> order;
        usize siblings = 0;
        for(const auto& cpus : cores) { siblings = std::max(siblings, cpus.size()); }
        for(usize sibling = 0; sibling < siblings; ++sibling) {
            // Core 0 last within each round: it takes the OS's interrupts and runs the coordinator.
            for(usize core = 1; core <= cores.size(); ++core) {
                const auto& cpus = cores[core % cores.size()];
                if(sibling < cpus.size()) { order.push_back(cpus[sibling]); }
            }
        }
        if(order.size() > jobs) { order.resize(jobs); }
        return order;
    }

    auto serialize_result(const Result& r) -> std::string {
        std::string out;
        const auto add = [&out](const auto& value) {
            if(!out.empty()) { out += '\t'; }
            using T = std::decay_t<decltype(value)>;
            if constexpr(std::is_same_v<T, std::string>) {
                out += escape(value);
            } else if constexpr(std::is_same_v<T, bool>) {
                out += value ? '1' : '0';
            } else {
                out += fmt::format("{}", value);  // shortest representation that reads back to the same double
            }
        };
        add(r.image);
        add(r.category);
        add(r.width);
        add(r.height);
        add(std::string{format_info(r.format).id});
        add(r.encoder);
        add(r.preset);
        add(r.perceptual);
        add(r.ms_min);
        add(r.ms_median);
        add(r.ms_mean);
        add(r.mpix_s);
        add(r.runs);
        add(r.other_cpu);
        add(r.multithreaded);
        add(r.ldr.mse);
        add(r.ldr.psnr);
        add(r.ldr.rmse);
        add(r.ldr.psnr_y);
        for(const f64 v : r.ldr.channel_mse) { add(v); }
        for(const f64 v : r.ldr.channel_psnr) { add(v); }
        add(r.ssim);
        add(r.ang_mean);
        add(r.ang_rms);
        add(r.ang_p99);
        add(r.ang_max);
        add(r.mpsnr);
        add(r.log_rmse);
        add(r.hdr_rmse);
        add(r.block_psnr_p1);
        add(r.block_psnr_min);
        add(r.bad_block_share);
        add(r.msssim);
        add(r.flip_mean);
        add(r.flip_p99);
        add(r.de00_mean);
        add(r.de00_p99);
        add(r.deflate_bytes);
        add(r.deflate_bpp);
        add(r.cpu);
        return out;
    }

    auto parse_result(std::string_view line) -> std::optional<Result> {
        const auto fields = split_fields(line);
        usize next = 0;
        bool ok = true;
        const auto take = [&](auto& value) {
            if(next >= fields.size()) {
                ok = false;
                return;
            }
            const std::string& text = fields[next++];
            using T = std::decay_t<decltype(value)>;
            if constexpr(std::is_same_v<T, std::string>) {
                value = text;
            } else if constexpr(std::is_same_v<T, bool>) {
                value = text == "1";
            } else {
                ok = ok && parse_number(text, value);
            }
        };
        Result r;
        std::string format;
        take(r.image);
        take(r.category);
        take(r.width);
        take(r.height);
        take(format);
        take(r.encoder);
        take(r.preset);
        take(r.perceptual);
        take(r.ms_min);
        take(r.ms_median);
        take(r.ms_mean);
        take(r.mpix_s);
        take(r.runs);
        take(r.other_cpu);
        take(r.multithreaded);
        take(r.ldr.mse);
        take(r.ldr.psnr);
        take(r.ldr.rmse);
        take(r.ldr.psnr_y);
        for(f64& v : r.ldr.channel_mse) { take(v); }
        for(f64& v : r.ldr.channel_psnr) { take(v); }
        take(r.ssim);
        take(r.ang_mean);
        take(r.ang_rms);
        take(r.ang_p99);
        take(r.ang_max);
        take(r.mpsnr);
        take(r.log_rmse);
        take(r.hdr_rmse);
        take(r.block_psnr_p1);
        take(r.block_psnr_min);
        take(r.bad_block_share);
        take(r.msssim);
        take(r.flip_mean);
        take(r.flip_p99);
        take(r.de00_mean);
        take(r.de00_p99);
        take(r.deflate_bytes);
        take(r.deflate_bpp);
        take(r.cpu);
        const auto parsed_format = parse_format(format);
        if(!ok || next != fields.size() || !parsed_format) { return std::nullopt; }
        r.format = *parsed_format;
        return r;
    }

    // ---- Worker ------------------------------------------------------------------------------------------------

    auto run_worker(std::span<const CorpusImage> images, const RunOptions& options) -> i32 {
        const platform::ProtocolOutput out = platform::isolate_protocol_stdout();
        std::map<std::string, usize, std::less<>> by_name;
        for(usize i = 0; i < images.size(); ++i) { by_name.emplace(images[i].name, i); }

        // Phases go to the coordinator at most 4 times a second, except the ones its estimates need: a new phase and the
        // end of the warm-up (the first encode time).
        auto last_phase_sent = Clock::now() - std::chrono::hours{1};
        auto last_kind = JobPhase::Kind::metrics;
        const RunCallbacks callbacks{
            .result = {},
            .progress = {},
            .note = [&out](std::string_view text) { out.write_line("N\t" + escape(text)); },
            .phase =
                [&](const JobPhase& phase) {
                    const auto now = Clock::now();
                    const bool important = phase.kind != last_kind || (phase.kind == JobPhase::Kind::run && phase.runs == 0);
                    if(!important && now - last_phase_sent < std::chrono::milliseconds{250}) { return; }
                    last_phase_sent = now;
                    last_kind = phase.kind;
                    out.write_line(fmt::format("P\t{}\t{}\t{}\t{}", s_cast<u32>(phase.kind), phase.runs, phase.encode_seconds, phase.timed_seconds));
                },
        };
        SourceCache cache;
        std::string line;
        while(std::getline(std::cin, line)) {
            if(!line.empty() && line.back() == '\r') { line.pop_back(); }
            if(line.empty()) { continue; }
            const auto fields = split_fields(line);
            if(fields.size() != 6 || fields[0] != "J") {
                callbacks.note(fmt::format("worker on CPU {}: bad request '{}'", options.cpu, line));
                out.write_line("D");
                continue;
            }
            Job job;
            const auto image = by_name.find(fields[1]);
            const auto format = parse_format(fields[2]);
            job.encoder = find_encoder(fields[3]);
            job.preset = fields[4];
            job.perceptual = fields[5] == "1";
            if(image == by_name.end() || !format || job.encoder == nullptr) {
                callbacks.note(fmt::format("worker on CPU {}: unknown image, format or encoder in '{}'", options.cpu, line));
                out.write_line("D");
                continue;
            }
            job.image = image->second;
            job.format = *format;
            try {
                if(auto result = run_job(images, job, cache, options, callbacks)) { out.write_line("R\t" + serialize_result(*result)); }
            } catch(const std::exception& error) {
                callbacks.note(fmt::format("{} failed: {}", job_description(images, job), error.what()));
            }
            out.write_line("D");
        }
        return 0;
    }


    // ---- Coordinator -------------------------------------------------------------------------------------------

    namespace {
        struct Event {
            usize worker = 0;
            bool eof = false;
            std::string line;
        };

        struct EventQueue {
            std::mutex mutex;
            std::condition_variable ready;
            std::deque<Event> events;

            void push(Event event) {
                {
                    const std::scoped_lock lock{mutex};
                    events.push_back(std::move(event));
                }
                ready.notify_one();
            }

            // The next event, or nothing after `timeout` (so the dashboard can tick).
            auto pop_for(std::chrono::milliseconds timeout) -> std::optional<Event> {
                std::unique_lock lock{mutex};
                if(!ready.wait_for(lock, timeout, [this] { return !events.empty(); })) { return std::nullopt; }
                Event event = std::move(events.front());
                events.pop_front();
                return event;
            }
        };

        struct Worker {
            u32 cpu = 0;
            std::unique_ptr<platform::ChildProcess> process;
            std::thread reader;
            u32 deaths = 0;
            u32 jobs_done = 0;
            bool alive = false;
            std::optional<usize> job;      // in flight
            std::optional<Result> result;  // of the job in flight, passed on when the job is done
            Clock::time_point started;
            std::deque<usize> recent_images;  // images of the last jobs, which its SourceCache probably still holds
            // Progress of the job in flight, from the worker's P messages.
            std::optional<JobPhase> phase;
            Clock::time_point phase_since;
            f64 last_encode = 0;    // seconds of the latest encode (warm-up or timed run)
            f64 warmup_seconds = 0;

            void reset_job() {
                job.reset();
                phase.reset();
                last_encode = 0;
                warmup_seconds = 0;
            }
        };

        // A job in flight, for the scheduler's estimates: seconds so far and the expected rest (negative: unknown).
        struct RunningJob {
            usize job = 0;
            f64 elapsed = 0;
            f64 left = -1;
        };

        // Online longest-processing-time-first scheduling over the pending jobs.
        struct Scheduler {
            std::span<const Job> jobs;
            std::vector<usize> selected;
            std::vector<u64> pixels;                    // per job (its image's pixel count)
            std::vector<usize> combo;                   // per job
            std::vector<std::vector<usize>> by_combo;   // pending jobs per combination, most pixels first
            std::vector<usize> combo_head;
            std::map<usize, std::vector<usize>> by_image;
            std::vector<bool> taken;
            std::vector<f64> seconds;                   // finished jobs' wall time, summed per combination
            std::vector<f64> measured_pixels;           // their pixels
            std::vector<u32> running;                   // jobs in flight per combination
            std::vector<f64> running_lower;             // seconds per pixel spent so far by its slowest job in flight (a lower bound)
            std::vector<f64> running_projected;         // seconds per pixel projected from jobs in flight whose encode time is known; 0: none
            usize pending = 0;

            Scheduler(std::span<const Job> all, std::span<const usize> chosen, std::span<const u64> image_pixels) :
                jobs{all},
                selected(chosen.begin(), chosen.end()),
                pixels(all.size(), 0),
                combo(all.size(), 0),
                taken(all.size(), true) {
                std::map<std::tuple<std::string_view, u8, std::string_view, bool>, usize> ids;
                for(const usize j : selected) {
                    const Job& job = all[j];
                    const auto key = std::tuple{job.encoder->name(), s_cast<u8>(job.format), std::string_view{job.preset}, job.perceptual};
                    const auto [it, inserted] = ids.try_emplace(key, ids.size());
                    if(inserted) { by_combo.emplace_back(); }
                    combo[j] = it->second;
                    pixels[j] = image_pixels[job.image];
                    by_combo[it->second].push_back(j);
                    by_image[job.image].push_back(j);
                    taken[j] = false;
                    ++pending;
                }
                for(auto& list : by_combo) {
                    std::ranges::stable_sort(list, [this](usize a, usize b) { return pixels[a] > pixels[b]; });
                }
                combo_head.assign(by_combo.size(), 0);
                seconds.assign(by_combo.size(), 0.0);
                measured_pixels.assign(by_combo.size(), 0.0);
                running.assign(by_combo.size(), 0);
                running_lower.assign(by_combo.size(), 0.0);
                running_projected.assign(by_combo.size(), 0.0);
            }

            auto head(usize c) -> std::optional<usize> {
                auto& list = by_combo[c];
                auto& index = combo_head[c];
                while(index < list.size() && taken[list[index]]) { ++index; }
                if(index == list.size()) { return std::nullopt; }
                return list[index];
            }

            auto rated(usize c) const -> bool { return measured_pixels[c] > 0.0; }
            // Something is known about the combination's speed: a finished job, or a job in flight whose encode time is known.
            auto measured(usize c) const -> bool { return rated(c) || running_projected[c] > 0.0; }

            // Estimated seconds for job j; negative when nothing is known about its combination yet.
            auto estimate(usize j) const -> f64 {
                const usize c = combo[j];
                f64 rate = rated(c) ? seconds[c] / measured_pixels[c] : (running_projected[c] > 0.0 ? running_projected[c] : -1.0);
                if(running[c] > 0) { rate = std::max(rate, running_lower[c]); }
                return rate <= 0.0 ? -1.0 : rate * s_cast<f64>(std::max<u64>(1, pixels[j]));
            }

            // Like estimate, but only from real knowledge (finished jobs, or projections from a known encode time), without
            // the "time spent so far" lower bound.
            auto estimate_known(usize j) const -> f64 {
                const usize c = combo[j];
                const f64 rate = rated(c) ? seconds[c] / measured_pixels[c] : running_projected[c];
                return rate <= 0.0 ? -1.0 : rate * s_cast<f64>(std::max<u64>(1, pixels[j]));
            }

            auto pick(const std::deque<usize>& recent_images) -> std::optional<usize> {
                if(pending == 0) { return std::nullopt; }
                const auto cached = [&recent_images, this](usize j) { return std::ranges::contains(recent_images, jobs[j].image); };

                // Unknown combinations first, each on its largest image: its costliest job, and its rate is learnt early.
                std::optional<usize> unknown;
                for(usize c = 0; c < by_combo.size(); ++c) {
                    if(rated(c) || running[c] > 0) { continue; }
                    const auto j = head(c);
                    if(!j) { continue; }
                    if(!unknown || pixels[*j] > pixels[*unknown] || (pixels[*j] == pixels[*unknown] && cached(*j) && !cached(*unknown))) { unknown = j; }
                }
                if(unknown) { return take(*unknown); }

                std::optional<usize> best;
                f64 best_cost = -1.0;
                for(usize c = 0; c < by_combo.size(); ++c) {
                    const auto j = head(c);
                    if(!j) { continue; }
                    const f64 cost = estimate(*j);
                    if(!best || cost > best_cost) {
                        best = j;
                        best_cost = cost;
                    }
                }
                if(best && best_cost < affinity_seconds) {
                    // Everything left is short: stay on an image this worker has loaded, if it has jobs left.
                    std::optional<usize> local;
                    f64 local_cost = -1.0;
                    for(const usize image : recent_images) {
                        const auto found = by_image.find(image);
                        if(found == by_image.end()) { continue; }
                        for(const usize j : found->second) {
                            if(taken[j]) { continue; }
                            const f64 cost = estimate(j);
                            if(!local || cost > local_cost) {
                                local = j;
                                local_cost = cost;
                            }
                        }
                    }
                    if(local) { return take(*local); }
                }
                if(best) { return take(*best); }
                return std::nullopt;
            }

            auto take(usize j) -> usize {
                taken[j] = true;
                --pending;
                ++running[combo[j]];
                return j;
            }

            void finished(usize j, f64 wall_seconds) {
                const usize c = combo[j];
                --running[c];
                seconds[c] += wall_seconds;
                measured_pixels[c] += s_cast<f64>(std::max<u64>(1, pixels[j]));
            }

            void failed(usize j) { --running[combo[j]]; }

            void update_running(std::span<const RunningJob> in_flight) {
                std::ranges::fill(running_lower, 0.0);
                std::ranges::fill(running_projected, 0.0);
                for(const RunningJob& r : in_flight) {
                    const usize c = combo[r.job];
                    const auto px = s_cast<f64>(std::max<u64>(1, pixels[r.job]));
                    running_lower[c] = std::max(running_lower[c], r.elapsed / px);
                    if(r.left >= 0.0) { running_projected[c] = std::max(running_projected[c], (r.elapsed + r.left) / px); }
                }
            }

            auto unmeasured_combos() -> usize {
                usize count = 0;
                for(usize c = 0; c < by_combo.size(); ++c) {
                    if(!measured(c) && (running[c] > 0 || head(c))) { ++count; }
                }
                return count;
            }
        };

        // Decodes every image that has jobs, on a few threads, for its pixel count. Empty optional = skipped.
        auto probe_images(std::span<const CorpusImage> images, std::span<const Job> jobs, const RunOptions& options, const RunCallbacks& callbacks)
            -> std::vector<std::optional<u64>> {
            std::vector<usize> wanted;
            for(const Job& job : jobs) {
                if(wanted.empty() || wanted.back() != job.image) { wanted.push_back(job.image); }
            }
            std::ranges::sort(wanted);
            const auto [first, last] = std::ranges::unique(wanted);
            wanted.erase(first, last);

            std::vector<std::expected<u64, std::string>> probed(wanted.size(), std::unexpected{std::string{"not probed"}});
            std::atomic<usize> next{0};
            const usize thread_count = std::min<usize>({16, std::max(1u, std::thread::hardware_concurrency()), wanted.size()});
            std::vector<std::thread> threads;
            for(usize t = 0; t < thread_count; ++t) {
                threads.emplace_back([&] {
                    for(usize i = next++; i < wanted.size(); i = next++) {
                        try {
                            probed[i] = probe_pixels(images[wanted[i]]);
                        } catch(const std::exception& error) { probed[i] = std::unexpected{std::string{error.what()}}; }
                    }
                });
            }
            for(auto& thread : threads) { thread.join(); }

            std::vector<std::optional<u64>> pixels(images.size());
            for(usize i = 0; i < wanted.size(); ++i) {
                const CorpusImage& image = images[wanted[i]];
                if(!probed[i]) {
                    callbacks.note(fmt::format("skipping {}: {}", image.name, probed[i].error()));
                } else if(options.max_pixels != 0 && *probed[i] > options.max_pixels) {
                    callbacks.note(fmt::format("skipping {}: {} pixels is above --max-pixels", image.name, *probed[i]));
                } else {
                    pixels[wanted[i]] = *probed[i];
                }
            }
            return pixels;
        }

        auto seconds_between(Clock::time_point from, Clock::time_point to) -> f64 { return std::chrono::duration<f64>(to - from).count(); }
    }

    auto run_parallel(std::span<const CorpusImage> images, const RunOptions& options, const ParallelOptions& parallel, const RunCallbacks& callbacks)
        -> ParallelRun {
        ParallelRun run;
        const auto run_started = Clock::now();
        const std::vector<Job> jobs = enumerate_jobs(images, options);
        if(jobs.empty()) { return run; }

        callbacks.note(fmt::format("probing the images of {} jobs...", jobs.size()));
        const auto image_pixels = probe_images(images, jobs, options, callbacks);
        std::vector<usize> selected;
        std::vector<u64> pixels(images.size(), 0);
        usize skipped_images = 0;
        for(usize i = 0; i < images.size(); ++i) {
            const bool has_jobs = std::ranges::any_of(jobs, [i](const Job& job) { return job.image == i; });
            skipped_images += has_jobs && !image_pixels[i] ? 1u : 0u;
        }
        for(usize j = 0; j < jobs.size(); ++j) {
            if(image_pixels[jobs[j].image]) {
                selected.push_back(j);
                pixels[jobs[j].image] = *image_pixels[jobs[j].image];
            }
        }
        run.total = selected.size();
        if(selected.empty() || platform::interrupted()) {
            run.interrupted = platform::interrupted();
            return run;
        }
        Scheduler scheduler{jobs, selected, pixels};

        // ---- Bookkeeping for the display.
        DashboardScreen screen;
        if(parallel.dashboard && !screen.open()) { callbacks.note("the terminal cannot show the dashboard; printing lines instead"); }
        std::vector<std::string> notes;            // every note, in order (shown live, and replayed after the dashboard closes)
        std::vector<std::string> recent_results;   // newest last
        std::set<std::string, std::less<>> notes_seen;
        auto last_output = Clock::now();
        usize failed = 0;
        f64 finished_wall = 0;                     // wall time of the finished jobs
        f64 overhead_seconds = 0;                  // loading, metrics and file output of finished jobs (wall time - encode time)
        f64 overhead_pixels = 0;

        const auto note = [&](std::string_view text) {
            if(!notes_seen.emplace(text).second) { return; }
            notes.emplace_back(text);
            if(!screen.is_open()) {
                callbacks.note(text);
                last_output = Clock::now();
            }
        };
        const auto deliver = [&](Result& result) {
            recent_results.push_back(format_progress(result));
            if(recent_results.size() > 200) { recent_results.erase(recent_results.begin(), recent_results.begin() + 100); }
            callbacks.result(result);
            run.results.push_back(std::move(result));
            last_output = Clock::now();
        };

        EventQueue queue;
        std::vector<Worker> workers(parallel.cpus.size());
        bool stopping = false;

        // Time left of the job in flight on a worker; negative when unknown.
        const auto job_left = [&](const Worker& worker, Clock::time_point now) -> f64 {
            const usize j = *worker.job;
            const f64 allowance = overhead_pixels > 0 ? overhead_seconds / overhead_pixels * s_cast<f64>(std::max<u64>(1, pixels[jobs[j].image])) : 0.0;
            const f64 in_phase = seconds_between(worker.phase_since, now);
            if(worker.phase && worker.phase->kind == JobPhase::Kind::run && worker.last_encode > 0) {
                // timing loop: at least min_runs runs and min_time seconds of timed encoding, at most max_runs runs
                const auto done_runs = s_cast<i64>(worker.phase->runs);
                const i64 by_runs = s_cast<i64>(options.min_runs) - done_runs;
                const i64 by_time = worker.phase->timed_seconds < options.min_time ? s_cast<i64>(std::ceil((options.min_time - worker.phase->timed_seconds) / worker.last_encode)) : 0;
                const i64 runs_left = std::clamp<i64>(std::max(by_runs, by_time), 0, s_cast<i64>(options.max_runs) - done_runs);
                return std::max(0.0, s_cast<f64>(runs_left) * worker.last_encode - in_phase) + allowance;
            }
            if(worker.phase && worker.phase->kind == JobPhase::Kind::metrics) { return std::max(0.0, allowance - in_phase); }
            // Loading or warm-up: only an estimate from real knowledge, and none once the job runs past it.
            const f64 estimate = scheduler.estimate_known(j);
            const f64 left = estimate - seconds_between(worker.started, now);
            return estimate < 0 || left < 0 ? -1.0 : left;
        };

        const auto refresh_estimates = [&](Clock::time_point now) {
            std::vector<RunningJob> in_flight;
            for(const Worker& worker : workers) {
                if(worker.job) { in_flight.push_back(RunningJob{.job = *worker.job, .elapsed = seconds_between(worker.started, now), .left = job_left(worker, now)}); }
            }
            scheduler.update_running(in_flight);
        };

        const auto phase_text = [&](const Worker& worker) -> std::string {
            if(!worker.phase) { return "starting"; }
            switch(worker.phase->kind) {
            case JobPhase::Kind::loading: return "loading image";
            case JobPhase::Kind::warmup: return "warm-up";
            case JobPhase::Kind::metrics: return "metrics";
            case JobPhase::Kind::run: break;
            }
            const u32 next = worker.phase->runs + 1;
            if(worker.last_encode <= 0) { return fmt::format("run {}", next); }
            const f64 timed = worker.phase->timed_seconds;
            const u32 by_time = timed < options.min_time ? worker.phase->runs + s_cast<u32>(std::ceil((options.min_time - timed) / worker.last_encode)) : 0;
            const u32 needed = std::min(options.max_runs, std::max({options.min_runs, by_time, next}));
            return fmt::format("run {}/{}", next, needed);
        };

        const auto make_view = [&](Clock::time_point now) {
            refresh_estimates(now);
            DashboardView view;
            view.title = parallel.title;
            view.elapsed = seconds_between(run_started, now);
            view.done = run.finished;
            view.total = run.total;
            view.results = run.results.size();
            view.failed = failed;
            view.skipped_images = skipped_images;
            view.resumed = parallel.resumed;
            view.interrupted = stopping;
            view.recent_results = recent_results;
            view.notes = notes;

            // ETA: the jobs in flight, then the pending ones longest first, each onto the least loaded worker.
            std::vector<f64> loads;
            f64 running_elapsed = 0;
            f64 running_left = 0;
            for(const Worker& worker : workers) {
                WorkerView w;
                w.cpu = worker.cpu;
                w.jobs_done = worker.jobs_done;
                w.deaths = worker.deaths;
                if(!worker.alive) {
                    w.state = worker.deaths >= max_worker_deaths ? WorkerView::State::crashed : WorkerView::State::finished;
                } else if(!worker.job) {
                    w.state = WorkerView::State::idle;
                    loads.push_back(0.0);
                } else {
                    const Job& job = jobs[*worker.job];
                    w.state = WorkerView::State::busy;
                    w.format = std::string{format_info(job.format).name};
                    w.label = job.label();
                    w.image = images[job.image].name;
                    w.pixels = pixels[job.image];
                    w.phase = phase_text(worker);
                    w.elapsed = seconds_between(worker.started, now);
                    w.left = job_left(worker, now);
                    loads.push_back(std::max(0.0, w.left));
                    running_elapsed += w.elapsed;
                    running_left += std::max(0.0, w.left);
                }
                view.workers.push_back(std::move(w));
            }
            std::vector<f64> pending;
            for(const usize j : scheduler.selected) {
                if(scheduler.taken[j]) { continue; }
                if(const f64 e = scheduler.estimate(j); e >= 0) { pending.push_back(e); }
            }
            view.unmeasured_combos = scheduler.unmeasured_combos();
            if(!loads.empty()) {
                std::ranges::sort(pending, std::greater<>{});
                std::priority_queue<f64, std::vector<f64>, std::greater<>> heap(loads.begin(), loads.end());
                f64 pending_total = 0;
                for(const f64 e : pending) {
                    const f64 least = heap.top();
                    heap.pop();
                    heap.push(least + e);
                    pending_total += e;
                }
                f64 eta = 0;
                while(!heap.empty()) {
                    eta = heap.top();
                    heap.pop();
                }
                view.eta = eta;
                const f64 total_work = finished_wall + running_elapsed + running_left + pending_total;
                view.work_done = total_work > 0 ? (finished_wall + running_elapsed) / total_work : -1.0;
            }
            return view;
        };

        const auto start_worker = [&](usize index) -> bool {
            Worker& worker = workers[index];
            std::vector<std::string> arguments = parallel.arguments;
            arguments.emplace_back("--worker-cpu");
            arguments.push_back(std::to_string(worker.cpu));
            auto process = platform::ChildProcess::spawn(parallel.executable, arguments);
            if(!process) {
                note(fmt::format("cannot start the worker for CPU {}: {}", worker.cpu, process.error()));
                return false;
            }
            worker.process = std::move(*process);
            worker.alive = true;
            worker.recent_images.clear();
            worker.reader = std::thread([&queue, index, child = worker.process.get()] {
                std::string line;
                while(child->read_line(line)) { queue.push(Event{.worker = index, .eof = false, .line = line}); }
                queue.push(Event{.worker = index, .eof = true, .line = {}});
            });
            return true;
        };

        const auto dispatch = [&](usize index) {
            Worker& worker = workers[index];
            if(!worker.alive || worker.job || stopping) { return; }
            const auto now = Clock::now();
            refresh_estimates(now);
            const auto j = scheduler.pick(worker.recent_images);
            if(!j) {
                worker.process->close_input();  // nothing left: let it exit
                return;
            }
            worker.job = j;
            worker.started = now;
            worker.phase_since = now;
            const usize image = jobs[*j].image;
            std::erase(worker.recent_images, image);
            worker.recent_images.push_front(image);
            if(worker.recent_images.size() > 2) { worker.recent_images.pop_back(); }
            worker.process->write_line(job_line(images, jobs[*j]));  // a dead worker shows up as EOF on its stdout
        };

        const auto finish_job = [&](Worker& worker, bool crashed) {
            const usize j = *worker.job;
            const auto now = Clock::now();
            const f64 wall = seconds_between(worker.started, now);
            if(crashed) {
                scheduler.failed(j);
            } else {
                scheduler.finished(j, wall);
                finished_wall += wall;
                if(worker.phase && worker.phase->kind == JobPhase::Kind::metrics) {
                    overhead_seconds += std::max(0.0, wall - worker.warmup_seconds - worker.phase->timed_seconds);
                    overhead_pixels += s_cast<f64>(std::max<u64>(1, pixels[jobs[j].image]));
                }
            }
            worker.reset_job();
            ++worker.jobs_done;
            ++run.finished;
            if(callbacks.progress) { callbacks.progress(run.finished, run.total); }
            if(worker.result) {
                deliver(*worker.result);
                worker.result.reset();
            } else {
                ++failed;
            }
        };

        for(usize i = 0; i < workers.size(); ++i) {
            workers[i].cpu = parallel.cpus[i];
            start_worker(i);
        }
        for(usize i = 0; i < workers.size(); ++i) { dispatch(i); }

        const auto running_workers = [&] { return std::ranges::count_if(workers, [](const Worker& w) { return w.alive; }); };
        auto last_draw = Clock::now() - std::chrono::seconds{1};
        while(running_workers() > 0) {
            if(platform::interrupted() && !stopping) {
                stopping = true;
                for(Worker& worker : workers) {
                    if(worker.alive) { worker.process->kill(); }
                }
            }

            auto event = queue.pop_for(std::chrono::milliseconds{250});
            const auto now = Clock::now();
            if(screen.is_open() && now - last_draw >= std::chrono::milliseconds{250}) {
                screen.draw(make_view(now));
                last_draw = now;
            }
            if(!screen.is_open() && now - last_output >= std::chrono::minutes{5}) {
                callbacks.note(render_status(make_view(now)));
                last_output = now;
            }
            if(!event) { continue; }

            Worker& worker = workers[event->worker];
            if(event->eof) {
                worker.reader.join();
                const i32 code = worker.process->wait();
                worker.process.reset();
                worker.alive = false;
                if(!worker.job) { continue; }  // normal exit after its stdin was closed
                if(stopping) {
                    // Interrupted: the job did not finish; it simply has no row (a resumed run picks it up again).
                    scheduler.failed(*worker.job);
                    worker.reset_job();
                    worker.result.reset();
                    continue;
                }
                const std::string description = job_description(images, jobs[*worker.job]);
                finish_job(worker, true);
                ++worker.deaths;
                note(fmt::format("{} crashed the worker on CPU {} (exit code {:#x}); no result", description, worker.cpu, s_cast<u32>(code)));
                if(worker.deaths >= max_worker_deaths) {
                    note(fmt::format("giving up on CPU {} after {} worker crashes", worker.cpu, worker.deaths));
                } else if(scheduler.pending > 0 && start_worker(event->worker)) {
                    dispatch(event->worker);
                }
                if(running_workers() == 0 && scheduler.pending > 0) { note(fmt::format("no workers left; {} jobs not run", scheduler.pending)); }
                continue;
            }

            const std::string_view line = event->line;
            if(line.starts_with("P\t")) {
                const auto fields = split_fields(line.substr(2));
                u32 kind = 0;
                JobPhase phase;
                if(fields.size() == 4 && parse_number(fields[0], kind) && kind <= s_cast<u32>(JobPhase::Kind::metrics) && parse_number(fields[1], phase.runs)
                    && parse_number(fields[2], phase.encode_seconds) && parse_number(fields[3], phase.timed_seconds) && worker.job) {
                    phase.kind = s_cast<JobPhase::Kind>(kind);
                    if(phase.encode_seconds > 0) { worker.last_encode = phase.encode_seconds; }
                    if(phase.kind == JobPhase::Kind::run && phase.runs == 0) { worker.warmup_seconds = phase.encode_seconds; }
                    worker.phase = phase;
                    worker.phase_since = now;
                }
            } else if(line.starts_with("R\t")) {
                if(auto result = parse_result(line.substr(2))) {
                    worker.result = std::move(result);
                } else {
                    note(fmt::format("worker on CPU {} sent an unreadable result", worker.cpu));
                }
            } else if(line.starts_with("N\t")) {
                note(unescape(line.substr(2)));
            } else if(line == "D") {
                if(worker.job) { finish_job(worker, false); }
                dispatch(event->worker);
            } else {
                note(fmt::format("worker on CPU {}: {}", worker.cpu, line));
            }
        }

        if(screen.is_open()) {
            screen.close();
            // Everything the dashboard showed only briefly, now on the normal screen.
            for(const auto& text : notes) { callbacks.note(text); }
        }
        run.interrupted = stopping;
        return run;
    }
}
