#pragma once

#include <run/runner.hpp>

namespace slopbench {
    // Parallel runs: the coordinator (run_parallel) starts one worker process per physical core and hands each one job
    // at a time. A worker is this executable started with --worker-cpu: it pins its only benchmark thread to that CPU
    // and runs run_job exactly as a serial run does, so every measurement stays a single-thread one (and the thread
    // guard, which looks at the whole process, keeps working).

    // Worker count for --jobs 0: one per physical core, minus core 0 (left to the OS, the desktop and the coordinator).
    auto auto_job_count() -> u32;

    // Logical CPUs for `jobs` workers: the first logical CPU of every physical core except core 0, then core 0, then the
    // SMT siblings (only when jobs exceeds the number of physical cores). Never more than the logical CPU count.
    auto worker_cpus(u32 jobs) -> std::vector<u32>;

    // A Result as one line of tab-separated fields (doubles in shortest round-trip form), and back.
    auto serialize_result(const Result& result) -> std::string;
    auto parse_result(std::string_view line) -> std::optional<Result>;

    struct ParallelOptions {
        std::vector<u32> cpus;                   // one worker per entry
        std::filesystem::path executable;        // this program
        std::vector<std::string> arguments;      // the command line of the run (without the program); --worker-cpu is appended
        bool dashboard = false;                  // full-screen live view (else lines, plus a status block every 5 quiet minutes)
        std::string title;                       // first line of the dashboard
        usize resumed = 0;                       // rows already in the CSV from an earlier session (shown in the dashboard)
    };

    struct ParallelRun {
        std::vector<Result> results;  // of this session
        usize finished = 0;           // jobs finished (with or without a result)
        usize total = 0;              // jobs this session had to run
        bool interrupted = false;     // stopped by Ctrl+C
    };

    // Runs every job of enumerate_jobs on the worker processes. Jobs are scheduled longest first, using a time per pixel
    // learnt per encoder, format, preset and weighting as results come in. callbacks are called on the calling thread;
    // while the dashboard is shown, notes are collected and passed to callbacks.note after it closes. Ctrl+C stops the
    // workers (platform::install_interrupt_flag must have been called).
    auto run_parallel(std::span<const CorpusImage> images, const RunOptions& options, const ParallelOptions& parallel, const RunCallbacks& callbacks)
        -> ParallelRun;

    // The worker side: reads jobs from stdin until it closes, answers on stdout. The calling thread must already be
    // pinned to options.cpu. Returns the process exit code.
    auto run_worker(std::span<const CorpusImage> images, const RunOptions& options) -> i32;
}
