#pragma once

#include <run/gpu_runner.hpp>
#include <run/runner.hpp>

#include <fstream>
#include <map>

namespace slopbench {
    struct RunMetadata {
        std::string started;  // local time, ISO 8601
        std::string cpu;
        u32 core = 0;
        u32 logical_cores = 0;
        std::string pin_problems;
        std::string os;
        std::string compiler;
        std::string flags;
        std::string build_type;
        std::string git_revision;
        std::string command_line;
        u32 min_runs = 0;
        f64 min_time = 0;
        std::vector<std::string> resumed;  // start times of the sessions that continued this run (--resume)
        u32 jobs = 1;                   // worker processes (1: serial run on `core`)
        std::vector<u32> worker_cpus;   // logical CPU of each worker when jobs > 1
        std::vector<std::pair<std::string, std::string>> encoders;  // name, version
        std::string gpu_json;           // slopbench gpu: gpu_json()
    };

    // Writes rows as they arrive (so an interrupted run keeps what it measured) and the metadata next to them.
    struct CsvReport {
        // append: keep the rows already in the file (--resume) instead of starting it with a header.
        explicit CsvReport(const std::filesystem::path& csv_path, bool append = false);
        ~CsvReport();
        CsvReport(const CsvReport&) = delete;
        CsvReport(CsvReport&&) = delete;
        auto operator=(const CsvReport&) -> CsvReport& = delete;
        auto operator=(CsvReport&&) -> CsvReport& = delete;

        [[nodiscard]] auto ok() const -> bool;
        void add(const Result& result);

      private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

    // The rows of a results CSV written by this version (the header must match), for --resume. A last line cut off by an
    // interrupted write is removed from the file.
    auto read_results_csv(const std::filesystem::path& csv_path) -> std::expected<std::vector<Result>, std::string>;

    // Top-level "key": value pairs of a metadata .json as written by write_metadata, values as raw JSON text (strings
    // keep their quotes and escapes). Empty when the file is missing.
    auto read_metadata_fields(const std::filesystem::path& json_path) -> std::map<std::string, std::string, std::less<>>;
    // Converts text the same way write_metadata quotes it, to compare with read_metadata_fields.
    auto json_quote(std::string_view text) -> std::string;

    auto write_metadata(const std::filesystem::path& json_path, const RunMetadata& metadata, usize result_count, f64 wall_seconds) -> std::expected<void, std::string>;

    // One line per result while the benchmark runs.
    auto format_progress(const Result& result) -> std::string;
    // Averages per format and encoder:preset.
    auto format_summary(std::span<const Result> results) -> std::string;

    // slopbench gpu: the same for its rows. The columns are texbench's GPU columns, then event_ms_median.
    struct GpuCsvReport {
        explicit GpuCsvReport(const std::filesystem::path& csv_path);
        [[nodiscard]] auto ok() const -> bool { return s_cast<bool>(file); }
        void add(const GpuResult& result);

      private:
        std::ofstream file;
    };
    auto gpu_json(const GpuInfo& gpu) -> std::string;  // for RunMetadata::gpu_json
    auto format_gpu_progress(const GpuResult& result) -> std::string;
    auto format_gpu_summary(std::span<const GpuResult> results) -> std::string;

    // "20261222-153012"
    auto timestamp_for_file_name() -> std::string;
    auto timestamp_iso() -> std::string;
}
