#pragma once

#include <run/corpus.hpp>
#include <metrics/psnr.hpp>

#include <regex>
#include <set>

namespace slopbench {
    struct Encoder;

    // Above this share of extra CPU (see platform::extra_cpu_share) a result is flagged as multithreaded.
    inline constexpr f64 multithreaded_threshold = 0.05;

    // Quality metrics beyond PSNR / RMSE (which are always computed). --skip-metrics turns them off for quick runs.
    struct MetricSet {
        bool ssim = true;     // SSIM
        bool msssim = true;   // MS-SSIM (also gives SSIM in the same pass)
        bool blocks = true;   // worst-block PSNR
        bool flip = true;     // FLIP (sRGB colour categories and HDR)
        bool deltae = true;   // CIEDE2000 (sRGB colour categories, RGB formats)
    };

    // Parses "flip,msssim" into a MetricSet with those turned off; the error names an unknown metric.
    auto skip_metrics(std::string_view list) -> std::expected<MetricSet, std::string>;

    struct RunOptions {
        std::vector<std::string> encoders;           // empty: all
        std::vector<std::string> presets;            // empty: all presets of each encoder
        std::vector<BcFormat> formats;               // empty: every format of each image's category
        std::vector<std::string> categories;         // empty: all
        bool uniform = true;                         // run the uniform (plain RGB error) weighting
        bool perceptual = true;                      // also run perceptual weighting where an encoder supports it (sRGB colour only)
        std::optional<std::regex> filter;            // matched against CorpusImage::name
        u64 max_pixels = 0;                          // 0: no limit
        u32 min_runs = 5;
        f64 min_time = 1.0;                          // seconds of timed encoding per result, at least
        u32 max_runs = 1000;
        std::optional<std::filesystem::path> dump_dir;
        u32 cpu = 0;                                 // logical CPU the benchmark thread is pinned to (recorded per result)
        std::set<std::string, std::less<>> completed;  // job_key()s already measured (--resume): enumerate_jobs skips them
        MetricSet metrics;
        f32 flip_ppd = 0;         // FLIP pixels per degree; 0 = FLIP's default (about 67)
        f64 bad_block_db = 30.0;  // a block below this PSNR counts as bad (bad_block_share)
    };

    // Identifies one result row: image, format, encoder, preset and weighting.
    auto job_key(std::string_view image, std::string_view format_id, std::string_view encoder, std::string_view preset, bool perceptual) -> std::string;

    struct Result {
        std::string image;
        std::string category;
        u32 width = 0;
        u32 height = 0;
        BcFormat format = {};
        std::string encoder;
        std::string preset;
        bool perceptual = false;  // the encoder weighted its error perceptually (labelled "encoder:preset+p")

        // Timing of encode() only.
        f64 ms_min = 0;
        f64 ms_median = 0;
        f64 ms_mean = 0;
        f64 mpix_s = 0;  // megapixels per second from the median
        u32 runs = 0;
        // CPU spent during the timed loop beyond the busiest thread of the process, as a fraction of that thread's
        // CPU time (platform::extra_cpu_share). Near 0 when the work ran on one thread at a time.
        f64 other_cpu = 0;
        bool multithreaded = false;  // other_cpu above multithreaded_threshold

        // Quality. NaN where a metric does not apply.
        LdrError ldr;
        f64 ssim = not_measured;
        f64 ang_mean = not_measured;
        f64 ang_rms = not_measured;
        f64 ang_p99 = not_measured;
        f64 ang_max = not_measured;
        f64 mpsnr = not_measured;
        f64 log_rmse = not_measured;
        f64 hdr_rmse = not_measured;
        // Worst blocks: per-4x4-block PSNR (mPSNR for BC6H) over the channels of `psnr`.
        f64 block_psnr_p1 = not_measured;    // 1st percentile
        f64 block_psnr_min = not_measured;
        f64 bad_block_share = not_measured;  // share of blocks below RunOptions::bad_block_db
        f64 msssim = not_measured;           // multi-scale SSIM, same channels as ssim
        f64 flip_mean = not_measured;        // FLIP (LDR-FLIP on sRGB colour, HDR-FLIP on BC6H), lower is better
        f64 flip_p99 = not_measured;
        f64 de00_mean = not_measured;        // CIEDE2000 (sRGB colour, RGB formats)
        f64 de00_p99 = not_measured;

        // Size of the blocks after deflate (miniz, level 9), the usual proxy for how well a texture compresses in a
        // package. RDO encoders trade quality for a smaller value here.
        u64 deflate_bytes = 0;
        f64 deflate_bpp = not_measured;  // bits per pixel of the padded image

        u32 cpu = 0;  // logical CPU the encode ran on

        [[nodiscard]] auto label() const -> std::string { return fmt::format("{}:{}{}", encoder, preset, perceptual ? "+p" : ""); }
        [[nodiscard]] auto weighting() const -> std::string_view { return perceptual ? "perceptual" : "uniform"; }
    };

    // Where a job is, reported between encodes (never inside the timed region) so a parallel run can show it live.
    struct JobPhase {
        enum class Kind : u8 { loading, warmup, run, metrics };
        Kind kind = Kind::loading;
        u32 runs = 0;            // timed runs finished so far
        f64 encode_seconds = 0;  // the encode that just finished (warm-up or timed run); 0 when none just finished
        f64 timed_seconds = 0;   // timed encoding so far
    };

    struct RunCallbacks {
        std::function<void(const Result&)> result;
        std::function<void(usize finished, usize total)> progress;  // optional; after each job (with or without a result), before its result
        std::function<void(std::string_view)> note;  // skipped images, warnings
        std::function<void(const JobPhase&)> phase;   // optional; see JobPhase
    };

    // One result to measure: an image (index into the corpus list), a format, an encoder preset and a weighting.
    struct Job {
        usize image = 0;
        BcFormat format = {};
        Encoder* encoder = nullptr;
        std::string preset;
        bool perceptual = false;

        [[nodiscard]] auto label() const -> std::string;
    };

    // Every selected (image, format, encoder, preset, weighting) combination, image by image in corpus order. Needs no
    // image data: --max-pixels and unreadable images are handled when a job runs.
    auto enumerate_jobs(std::span<const CorpusImage> images, const RunOptions& options) -> std::vector<Job>;

    // Prepared sources of the most recently used images, so jobs on the same image load it once. Remembers images
    // that were skipped (unreadable, above --max-pixels) so the note is given once.
    struct SourceCache {
        SourceCache();
        ~SourceCache();
        SourceCache(const SourceCache&) = delete;
        SourceCache(SourceCache&&) = delete;
        auto operator=(const SourceCache&) -> SourceCache& = delete;
        auto operator=(SourceCache&&) -> SourceCache& = delete;

        struct Impl;
        std::unique_ptr<Impl> impl;
    };

    // Measures one job on the calling thread (which is expected to be pinned already, see
    // platform::pin_benchmark_thread). Empty when the image was skipped or the encoder failed; the reason goes to
    // callbacks.note. callbacks.result is not called: the caller decides what to do with the result.
    auto run_job(std::span<const CorpusImage> images, const Job& job, SourceCache& cache, const RunOptions& options, const RunCallbacks& callbacks)
        -> std::optional<Result>;

    // Decodes the image and returns its width x height (the parallel scheduler uses it to estimate job costs).
    auto probe_pixels(const CorpusImage& image) -> std::expected<u64, std::string>;

    // Runs every selected job on the calling thread, in enumerate_jobs order. The thread is expected to be pinned
    // already (platform::pin_benchmark_thread).
    auto run_benchmark(std::span<const CorpusImage> images, const RunOptions& options, const RunCallbacks& callbacks) -> std::vector<Result>;
}
