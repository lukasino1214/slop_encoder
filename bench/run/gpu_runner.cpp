#include <run/gpu_runner.hpp>

#include <platform/platform.hpp>
#include <run/measure.hpp>

#include <slop/bc1_cuda.hpp>
#include <slop/bc23_cuda.hpp>
#include <slop/bc45_cuda.hpp>
#include <slop/bc6h_cuda.hpp>
#include <slop/bc7_cuda.hpp>

#include <cuda_runtime_api.h>
#include <nvml.h>

#include <atomic>
#include <map>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace slopbench {
    namespace {
        using Clock = std::chrono::steady_clock;

        // ---- NVML: from the driver, loaded at run time ----------------------------------------------------------------
        struct Nvml {
            decltype(&nvmlInit_v2) init = nullptr;
            decltype(&nvmlSystemGetDriverVersion) driver_version = nullptr;
            decltype(&nvmlDeviceGetHandleByPciBusId_v2) by_bus_id = nullptr;
            decltype(&nvmlDeviceGetUtilizationRates) utilization = nullptr;
            decltype(&nvmlDeviceGetProcessUtilization) process_utilization = nullptr;
            bool ok = false;

            Nvml() {
#if defined(_WIN32)
                const HMODULE module = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
                const auto find = [module](const char* symbol) { return r_cast<void*>(GetProcAddress(module, symbol)); };
#else
                void* module = dlopen("libnvidia-ml.so.1", RTLD_NOW);
                const auto find = [module](const char* symbol) { return dlsym(module, symbol); };
#endif
                if(module == nullptr) { return; }
                const auto load = [&find](auto& fn, const char* symbol) {
                    fn = r_cast<std::remove_reference_t<decltype(fn)>>(find(symbol));
                    return fn != nullptr;
                };
                ok = load(init, "nvmlInit_v2") && load(driver_version, "nvmlSystemGetDriverVersion") && load(by_bus_id, "nvmlDeviceGetHandleByPciBusId_v2") &&
                    load(utilization, "nvmlDeviceGetUtilizationRates") && load(process_utilization, "nvmlDeviceGetProcessUtilization") && init() == NVML_SUCCESS;
            }
        };

        auto own_pid() -> u32 {
#if defined(_WIN32)
            return GetCurrentProcessId();
#else
            return s_cast<u32>(getpid());
#endif
        }

        auto process_name(u32 pid) -> std::string {
            std::string name = fmt::format("pid {}", pid);
#if defined(_WIN32)
            if(HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid); process != nullptr) {
                std::array<wchar_t, 1024> path = {};
                DWORD size = s_cast<DWORD>(path.size());
                if(QueryFullProcessImageNameW(process, 0, path.data(), &size) != FALSE) { name = path_to_utf8(std::filesystem::path{path.data()}.filename()); }
                CloseHandle(process);
            }
#endif
            return name;
        }

        void sample_load(GpuInfo& info, int device) {
            const Nvml nvml;
            if(!nvml.ok) { return; }
            std::array<char, NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE> version = {};
            if(nvml.driver_version(version.data(), s_cast<unsigned>(version.size())) == NVML_SUCCESS) { info.driver = version.data(); }
            std::array<char, 64> bus = {};
            nvmlDevice_t handle = nullptr;
            if(cudaDeviceGetPCIBusId(bus.data(), s_cast<int>(bus.size()), device) != cudaSuccess || nvml.by_bus_id(bus.data(), &handle) != NVML_SUCCESS) { return; }
            info.load_available = true;
            const auto since = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
            for(u32 i = 0; i < 10; ++i) {
                nvmlUtilization_t rates = {};
                if(nvml.utilization(handle, &rates) == NVML_SUCCESS) { info.utilization = std::max(info.utilization, rates.gpu); }
                std::this_thread::sleep_for(std::chrono::milliseconds{100});
            }
            std::array<nvmlProcessUtilizationSample_t, 256> samples = {};
            auto count = s_cast<unsigned>(samples.size());
            if(nvml.process_utilization(handle, samples.data(), &count, s_cast<unsigned long long>(since)) != NVML_SUCCESS) { return; }
            std::map<u32, u32> busiest;
            for(const auto& sample : std::span{samples}.first(count)) {
                if(sample.pid != own_pid()) { busiest[sample.pid] = std::max(busiest[sample.pid], sample.smUtil); }
            }
            for(const auto& [pid, sm] : busiest) { info.processes.push_back({.pid = pid, .name = process_name(pid), .sm_percent = sm}); }
            std::ranges::stable_sort(info.processes, std::greater{}, &GpuInfo::Process::sm_percent);
        }

        // ---- Timing --------------------------------------------------------------------------------------------------------
        struct Stats {
            f64 min = 0;
            f64 median = 0;
            f64 mean = 0;
        };
        auto stats(std::vector<f64> times) -> Stats {
            std::ranges::sort(times);
            const usize n = times.size();
            f64 total = 0;
            for(const f64 t : times) { total += t; }
            return {.min = times.front(), .median = n % 2 == 1 ? times[n / 2] : 0.5 * (times[n / 2 - 1] + times[n / 2]), .mean = total / s_cast<f64>(n)};
        }

        auto keep_going(usize runs, f64 total, const RunOptions& options) -> bool {
            return runs < options.min_runs || (total < options.min_time && runs < options.max_runs);
        }

        // The device memory, stream and events of one job.
        struct DeviceJob {
            void* pixels = nullptr;
            void* blocks = nullptr;
            cudaStream_t stream = nullptr;
            cudaEvent_t before = nullptr;
            cudaEvent_t after = nullptr;
            cudaError_t error = cudaSuccess;

            DeviceJob(const slop::Surface& surface, usize block_bytes) {
                const usize bytes = surface.row_pitch * surface.height;
                check(cudaMalloc(&pixels, bytes)) && check(cudaMalloc(&blocks, block_bytes)) && check(cudaMemcpy(pixels, surface.pixels, bytes, cudaMemcpyHostToDevice)) &&
                    check(cudaStreamCreate(&stream)) && check(cudaEventCreate(&before)) && check(cudaEventCreate(&after));
            }
            ~DeviceJob() {
                if(before != nullptr) { cudaEventDestroy(before); }
                if(after != nullptr) { cudaEventDestroy(after); }
                if(stream != nullptr) { cudaStreamDestroy(stream); }
                cudaFree(blocks);
                cudaFree(pixels);
            }
            DeviceJob(const DeviceJob&) = delete;
            DeviceJob(DeviceJob&&) = delete;
            auto operator=(const DeviceJob&) -> DeviceJob& = delete;
            auto operator=(DeviceJob&&) -> DeviceJob& = delete;

            auto check(cudaError_t status) -> bool {
                if(error == cudaSuccess) { error = status; }
                return status == cudaSuccess;
            }
        };

        // The CUDA encoder of each format.
        struct Encoders {
            slop::gpu::Bc1Encoder bc1;
            slop::gpu::Bc23Encoder bc23;
            slop::gpu::Bc45Encoder bc45;
            slop::gpu::Bc6hEncoder bc6h;
            slop::gpu::Bc7Encoder bc7;

            auto encode(slop::Format format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
                switch(format) {
                case slop::Format::BC1: return bc1.encode(surface, out, options);
                case slop::Format::BC2:
                case slop::Format::BC3: return bc23.encode(format, surface, out, options);
                case slop::Format::BC6H_UF16: return bc6h.encode(format, surface, out, options);
                case slop::Format::BC7: return bc7.encode(surface, out, options);
                default: return bc45.encode(format, surface, out, options);
                }
            }
            auto encode_device(slop::Format format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options, cudaStream_t stream) -> slop::Status {
                switch(format) {
                case slop::Format::BC1: return bc1.encode_device(surface, out, options, stream);
                case slop::Format::BC2:
                case slop::Format::BC3: return bc23.encode_device(format, surface, out, options, stream);
                case slop::Format::BC6H_UF16: return bc6h.encode_device(format, surface, out, options, stream);
                case slop::Format::BC7: return bc7.encode_device(surface, out, options, stream);
                default: return bc45.encode_device(format, surface, out, options, stream);
                }
            }
            [[nodiscard]] auto last_error_text(slop::Format format) const -> std::string {
                switch(format) {
                case slop::Format::BC1: return bc1.last_error_text();
                case slop::Format::BC2:
                case slop::Format::BC3: return bc23.last_error_text();
                case slop::Format::BC6H_UF16: return bc6h.last_error_text();
                case slop::Format::BC7: return bc7.last_error_text();
                default: return bc45.last_error_text();
                }
            }
        };
        auto slop_format(BcFormat format) -> slop::Format {
            switch(format) {
            case BcFormat::BC2: return slop::Format::BC2;
            case BcFormat::BC3: return slop::Format::BC3;
            case BcFormat::BC4: return slop::Format::BC4_UNORM;
            case BcFormat::BC5: return slop::Format::BC5_UNORM;
            case BcFormat::BC6H: return slop::Format::BC6H_UF16;
            case BcFormat::BC7: return slop::Format::BC7;
            default: return slop::Format::BC1;
            }
        }

        // The blocks of the CPU encoder, on every core.
        auto cpu_blocks(slop::Format format, const slop::Surface& surface, const slop::EncodeOptions& options) -> std::vector<u8> {
            std::vector<u8> out(slop::compressed_size(format, surface.width, surface.height));
            const u32 rows = slop::blocks_for(surface.height);
            const usize row_bytes = out.size() / rows;
            constexpr u32 band = 8;
            std::atomic<u32> next = 0;
            {
                std::vector<std::jthread> threads;
                for(u32 i = 0; i < std::max(1u, std::thread::hardware_concurrency() / 2); ++i) {
                    threads.emplace_back([&] {
                        for(u32 row = next.fetch_add(band); row < rows; row = next.fetch_add(band)) {
                            const u32 count = std::min(band, rows - row);
                            (void)slop::encode_rows(format, surface, row, count, std::span{out}.subspan(row * row_bytes, count * row_bytes), options);
                        }
                    });
                }
            }
            return out;
        }

        auto run_gpu_job(const CorpusImage& image, const Source& source, BcFormat bc_format, slop::Tier tier, bool perceptual, Encoders& encoder, const RunOptions& options, const GpuInfo& gpu,
            const GpuRunCallbacks& callbacks, bool& matches) -> std::expected<GpuResult, std::string> {
            const slop::Format format = slop_format(bc_format);
            GpuResult result;
            result.image = image.name;
            result.category = std::string{image.category->id};
            result.width = source.width;
            result.height = source.height;
            result.format = bc_format;
            result.encoder = "slop_cuda";
            result.preset = slop::tier_name(tier);
            result.perceptual = perceptual;
            result.device = gpu.name;
            result.cpu = options.cpu;

            const slop::Surface surface = bc_format == BcFormat::BC6H ?
                slop::Surface{.pixels = source.hdr_half.data.data(), .width = source.hdr_half.width, .height = source.hdr_half.height, .row_pitch = source.hdr_half.row_pitch_bytes(), .type = slop::PixelType::RGBA16_FLOAT} :
                slop::Surface{.pixels = source.ldr.data.data(), .width = source.ldr.width, .height = source.ldr.height, .row_pitch = source.ldr.row_pitch_bytes()};
            slop::EncodeOptions encode_options;
            encode_options.tier = tier;
            encode_options.metric = perceptual ? slop::ErrorMetric::Perceptual : slop::ErrorMetric::Uniform;
            // As for the CPU encoder (bench/encoders/slop.cpp): the alpha of a source without any does not count.
            if(bc_format == BcFormat::BC7 && !source.has_alpha) { encode_options.channel_weights[3] = 0.0f; }
            const f64 mpix = s_cast<f64>(source.width) * source.height / 1e6;
            const auto cuda = [](cudaError_t status) { return std::unexpected{fmt::format("CUDA: {}", cudaGetErrorString(status))}; };
            const auto failed = [&encoder, format](slop::Status status) { return std::unexpected{fmt::format("{} ({})", slop::status_text(status), encoder.last_error_text(format))}; };

            // Wall: host to host, one blocking call at a time.
            std::vector<u8> blocks(slop::compressed_size(format, surface.width, surface.height));
            for(u32 i = 0; i < gpu_warmup_encodes; ++i) {
                if(const auto status = encoder.encode(format, surface, blocks, encode_options); status != slop::Status::Ok) { return failed(status); }
            }
            std::vector<f64> wall;
            f64 total = 0;
            const platform::CpuCounters cpu_before = platform::cpu_counters();
            while(keep_going(wall.size(), total, options)) {
                const auto start = Clock::now();
                const auto status = encoder.encode(format, surface, blocks, encode_options);
                const f64 seconds = std::chrono::duration<f64>(Clock::now() - start).count();
                if(status != slop::Status::Ok) { return failed(status); }
                wall.push_back(seconds);
                total += seconds;
            }
            result.host_cpu = platform::extra_cpu_share(cpu_before, platform::cpu_counters());

            // GPU: device to device, a device sync before and after.
            DeviceJob job{surface, blocks.size()};
            if(job.error != cudaSuccess) { return cuda(job.error); }
            slop::Surface device_surface = surface;
            device_surface.pixels = job.pixels;
            const std::span device_blocks{s_cast<u8*>(job.blocks), blocks.size()};
            for(u32 i = 0; i < gpu_warmup_encodes; ++i) {
                if(const auto status = encoder.encode_device(format, device_surface, device_blocks, encode_options, job.stream); status != slop::Status::Ok) { return failed(status); }
            }
            std::vector<f64> times;
            total = 0;
            while(keep_going(times.size(), total, options)) {
                if(const auto status = cudaDeviceSynchronize(); status != cudaSuccess) { return cuda(status); }
                const auto start = Clock::now();
                const auto encoded = encoder.encode_device(format, device_surface, device_blocks, encode_options, job.stream);
                const auto synced = cudaDeviceSynchronize();
                const f64 seconds = std::chrono::duration<f64>(Clock::now() - start).count();
                if(encoded != slop::Status::Ok) { return failed(encoded); }
                if(synced != cudaSuccess) { return cuda(synced); }
                times.push_back(seconds);
                total += seconds;
            }
            std::vector<u8> device_result(blocks.size());
            if(const auto status = cudaMemcpy(device_result.data(), job.blocks, blocks.size(), cudaMemcpyDeviceToHost); status != cudaSuccess) { return cuda(status); }

            // The kernels alone, between two events.
            std::vector<f64> events;
            for(u32 i = 0; i < options.min_runs; ++i) {
                f32 ms = 0;
                job.check(cudaEventRecord(job.before, job.stream));
                const auto status = encoder.encode_device(format, device_surface, device_blocks, encode_options, job.stream);
                if(status != slop::Status::Ok) { return failed(status); }
                if(!(job.check(cudaEventRecord(job.after, job.stream)) && job.check(cudaEventSynchronize(job.after)) && job.check(cudaEventElapsedTime(&ms, job.before, job.after)))) {
                    return cuda(job.error);
                }
                events.push_back(s_cast<f64>(ms));
            }

            const Stats w = stats(wall);
            result.wall_ms_min = w.min * 1000.0;
            result.wall_ms_median = w.median * 1000.0;
            result.wall_ms_mean = w.mean * 1000.0;
            result.wall_runs = s_cast<u32>(wall.size());
            result.mpix_s_wall = mpix / w.median;
            const Stats g = stats(times);
            result.gpu_ms_min = g.min * 1000.0;
            result.gpu_ms_median = g.median * 1000.0;
            result.gpu_ms_mean = g.mean * 1000.0;
            result.gpu_runs = s_cast<u32>(times.size());
            result.mpix_s_gpu = mpix / g.median;
            result.event_ms_median = stats(events).median;

            const std::vector<u8> expected = cpu_blocks(format, surface, encode_options);
            matches = blocks == expected && device_result == expected;
            if(!matches) {
                const usize block_bytes = format_info(bc_format).block_bytes;
                usize differing = 0;
                for(usize i = 0; i < expected.size(); i += block_bytes) { differing += std::memcmp(&device_result[i], &expected[i], block_bytes) != 0 ? 1u : 0u; }
                callbacks.note(fmt::format("MISMATCH: {} {} {}: {} of {} blocks differ from the CPU encoder's{}", image.name, format_info(bc_format).name, result.label(), differing, expected.size() / block_bytes,
                    blocks == device_result ? "" : ", and the host path differs from the device path"));
            }
            score(source, bc_format, blocks, options, callbacks.note, result);
            return result;
        }

        template<typename T>
        auto selected(const std::vector<T>& list, const T& value) -> bool {
            return list.empty() || std::ranges::contains(list, value);
        }
    }

    auto open_gpu() -> std::expected<GpuInfo, std::string> {
        constexpr int device = 0;
        cudaDeviceProp props = {};
        if(!slop::gpu::available() || cudaGetDeviceProperties(&props, device) != cudaSuccess) { return std::unexpected{std::string{"no CUDA device"}}; }
        GpuInfo info;
        info.name = props.name;
        info.capability = fmt::format("{}.{}", props.major, props.minor);
        info.vram_bytes = props.totalGlobalMem;
        int driver = 0;
        int runtime = 0;
        cudaDriverGetVersion(&driver);
        cudaRuntimeGetVersion(&runtime);
        info.cuda = fmt::format("driver {}.{}, runtime {}.{}", driver / 1000, driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10);
        sample_load(info, device);  // before this process gives the GPU work
        if(const auto status = cudaSetDevice(device); status != cudaSuccess) { return std::unexpected{std::string{cudaGetErrorString(status)}}; }
        return info;
    }

    auto run_gpu_benchmark(std::span<const CorpusImage> images, const RunOptions& options, const GpuInfo& gpu, const GpuRunCallbacks& callbacks) -> GpuRun {
        struct GpuJob {
            usize image = 0;
            BcFormat format = {};
            slop::Tier tier = {};
            bool perceptual = false;
        };
        std::vector<GpuJob> jobs;
        for(usize index = 0; index < images.size(); ++index) {
            const CategoryInfo& category = *images[index].category;
            if(!selected(options.categories, std::string{category.id})) { continue; }
            if(options.filter && !std::regex_search(images[index].name, *options.filter)) { continue; }
            for(const BcFormat format : category.formats) {
                if(!selected(options.formats, format)) { continue; }
                const bool has_colours = format == BcFormat::BC1 || format == BcFormat::BC2 || format == BcFormat::BC3 || format == BcFormat::BC7;
                for(const slop::Tier tier : slop::all_tiers) {
                    if(!selected(options.presets, std::string{slop::tier_name(tier)})) { continue; }
                    if(options.uniform) { jobs.push_back({.image = index, .format = format, .tier = tier, .perceptual = false}); }
                    if(options.perceptual && category.srgb && has_colours) { jobs.push_back({.image = index, .format = format, .tier = tier, .perceptual = true}); }
                }
            }
        }

        GpuRun run;
        SourceCache cache;
        Encoders encoders;
        for(usize i = 0; i < jobs.size(); ++i) {
            const GpuJob& job = jobs[i];
            const CorpusImage& image = images[job.image];
            const auto source = cache.impl->get(images, job.image, options, callbacks.note);
            if(callbacks.progress) { callbacks.progress(i + 1, jobs.size()); }
            if(source == nullptr) { continue; }
            bool matches = true;
            auto result = run_gpu_job(image, *source, job.format, job.tier, job.perceptual, encoders, options, gpu, callbacks, matches);
            if(!result) {
                callbacks.note(fmt::format("{} {} {} failed: {}", image.name, format_info(job.format).name, slop::tier_name(job.tier), result.error()));
                ++run.failures;
                continue;
            }
            if(!matches) { ++run.mismatches; }
            callbacks.result(*result);
            run.results.push_back(std::move(*result));
        }
        return run;
    }
}
