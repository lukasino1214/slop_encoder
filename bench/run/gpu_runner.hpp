#pragma once

#include <run/runner.hpp>

namespace slopbench {
    // `slopbench gpu`: the CUDA encoders (include/slop/bc1_cuda.hpp, bc45_cuda.hpp, bc6h_cuda.hpp, bc7_cuda.hpp) on the corpus images of their
    // formats, timed the way texbench times NVTT 3 on the GPU, so the rows of both can be compared (tools/summarize.py merges their
    // CSVs). Only in builds with SLOP_CUDA.

    // The formats with a CUDA encoder.
    inline constexpr std::array gpu_formats = {BcFormat::BC1, BcFormat::BC4, BcFormat::BC5, BcFormat::BC6H, BcFormat::BC7};

    // Untimed encodes before each timed loop: allocations, the CUDA context and the GPU clocks ramping up.
    inline constexpr u32 gpu_warmup_encodes = 3;
    // Above this GPU utilisation (percent) other programs count as competing with the benchmark.
    inline constexpr u32 gpu_busy_percent = 5;

    struct GpuResult : Result {
        std::string device;
        // GPU: device memory to device memory, the host clock from one device sync to the next ("host-sync"), so it includes
        // the launch overhead.
        f64 gpu_ms_min = 0;
        f64 gpu_ms_median = 0;
        f64 gpu_ms_mean = 0;
        f64 mpix_s_gpu = 0;
        u32 gpu_runs = 0;
        // Wall: host memory to host memory, one blocking call.
        f64 wall_ms_min = 0;
        f64 wall_ms_median = 0;
        f64 wall_ms_mean = 0;
        f64 mpix_s_wall = 0;
        u32 wall_runs = 0;
        f64 host_cpu = 0;  // CPU used by other threads of the process during the wall loop (platform::extra_cpu_share)
        // CUDA events right before and after the encode's kernels on its stream: without the launch overhead of the first
        // kernel, the closest match to the kernel timestamps of the OpenCL rows of texbench.
        f64 event_ms_median = 0;
    };

    // The GPU, and the load other programs put on it (NVML).
    struct GpuInfo {
        std::string name;
        std::string driver;        // e.g. "621.40"
        std::string cuda;          // CUDA versions of the driver and the runtime
        std::string capability;    // e.g. "8.9"
        u64 vram_bytes = 0;
        bool load_available = false;
        u32 utilization = 0;       // highest whole-GPU utilisation over about a second, percent
        struct Process {
            u32 pid = 0;
            std::string name;
            u32 sm_percent = 0;
        };
        std::vector<Process> processes;  // that used the GPU meanwhile, busiest first
    };
    // Selects the CUDA device (the first) and samples its load for about a second. An error text when there is none.
    auto open_gpu() -> std::expected<GpuInfo, std::string>;

    struct GpuRunCallbacks {
        std::function<void(const GpuResult&)> result;
        std::function<void(usize finished, usize total)> progress;  // after each job, before its result
        std::function<void(std::string_view)> note;
    };
    struct GpuRun {
        std::vector<GpuResult> results;
        usize mismatches = 0;  // jobs whose bytes differ from the CPU encoder's
        usize failures = 0;    // jobs that failed for another reason
    };
    // Every selected (image, format, tier, weighting) in corpus order, one encode in flight at a time. RunOptions::presets are
    // the tiers; the images' own formats without a CUDA encoder are left out. Each result's bytes are compared with the CPU
    // encoder's.
    auto run_gpu_benchmark(std::span<const CorpusImage> images, const RunOptions& options, const GpuInfo& gpu, const GpuRunCallbacks& callbacks) -> GpuRun;
}
