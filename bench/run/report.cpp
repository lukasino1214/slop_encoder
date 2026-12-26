#include <run/report.hpp>

#include <charconv>
#include <ctime>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>

namespace slopbench {
    namespace {
        // Empty for NaN (metric does not apply), "inf" for a lossless result.
        auto number(f64 value, int precision = 4) -> std::string {
            if(std::isnan(value)) { return {}; }
            if(std::isinf(value)) { return value > 0 ? "inf" : "-inf"; }
            return fmt::format("{:.{}f}", value, precision);
        }

        auto csv_field(std::string_view text) -> std::string {
            if(text.find_first_of(",\"\n") == std::string_view::npos) { return std::string{text}; }
            std::string out = "\"";
            for(const char c : text) {
                if(c == '"') { out += '"'; }
                out += c;
            }
            out += '"';
            return out;
        }

        auto json_string(std::string_view text) -> std::string {
            std::string out = "\"";
            for(const char c : text) {
                switch(c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if(s_cast<unsigned char>(c) < 0x20) {
                        out += fmt::format("\\u{:04x}", s_cast<unsigned>(c));
                    } else {
                        out += c;
                    }
                }
            }
            out += '"';
            return out;
        }

        auto local_time() -> std::tm {
            const std::time_t now = std::time(nullptr);
            std::tm local = {};
#if defined(_WIN32)
            localtime_s(&local, &now);
#else
            localtime_r(&now, &local);
#endif
            return local;
        }

        constexpr std::string_view csv_header =
            "image,category,width,height,format,encoder,preset,weighting,"
            "ms_min,ms_median,ms_mean,mpix_s,runs,other_cpu,multithreaded,"
            "psnr,psnr_r,psnr_g,psnr_b,psnr_a,psnr_y,mse,rmse,ssim,"
            "ang_mean,ang_rms,ang_p99,ang_max,"
            "mpsnr,log_rmse,hdr_rmse,"
            "block_psnr_p1,block_psnr_min,bad_block_share,msssim,flip_mean,flip_p99,de00_mean,de00_p99,"
            "deflate_bytes,deflate_bpp,cpu";

        constexpr std::string_view gpu_csv_header =
            "image,category,width,height,format,encoder,preset,weighting,backend,device,gpu_timer,"
            "gpu_ms_min,gpu_ms_median,gpu_ms_mean,mpix_s_gpu,gpu_runs,wall_ms_min,wall_ms_median,wall_ms_mean,mpix_s_wall,wall_runs,host_cpu,"
            "psnr,psnr_r,psnr_g,psnr_b,psnr_a,psnr_y,mse,rmse,ssim,ang_mean,ang_rms,ang_p99,ang_max,mpsnr,log_rmse,hdr_rmse,"
            "deflate_bytes,deflate_bpp,event_ms_median";
    }

    struct CsvReport::Impl {
        std::ofstream file;
    };

    CsvReport::CsvReport(const std::filesystem::path& csv_path, bool append) :
        impl{std::make_unique<Impl>()} {
        std::error_code error;
        std::filesystem::create_directories(csv_path.parent_path(), error);
        if(append) {
            impl->file.open(csv_path, std::ios::app);
            return;
        }
        impl->file.open(csv_path, std::ios::trunc);
        if(impl->file) { impl->file << csv_header << '\n' << std::flush; }
    }

    namespace {
        // One CSV line into fields (quotes as csv_field writes them).
        auto csv_fields(std::string_view line) -> std::vector<std::string> {
            std::vector<std::string> fields(1);
            bool quoted = false;
            for(usize i = 0; i < line.size(); ++i) {
                const char c = line[i];
                if(quoted) {
                    if(c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
                        fields.back() += '"';
                        ++i;
                    } else if(c == '"') {
                        quoted = false;
                    } else {
                        fields.back() += c;
                    }
                } else if(c == '"') {
                    quoted = true;
                } else if(c == ',') {
                    fields.emplace_back();
                } else {
                    fields.back() += c;
                }
            }
            return fields;
        }

        template<typename T>
        auto parse_field(const std::string& text, T& value) -> bool {
            if constexpr(std::is_floating_point_v<T>) {
                if(text.empty()) {
                    value = not_measured;
                    return true;
                }
            }
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
            return error == std::errc{} && end == text.data() + text.size();
        }
    }

    auto read_results_csv(const std::filesystem::path& csv_path) -> std::expected<std::vector<Result>, std::string> {
        std::string text;
        {
            std::ifstream file{csv_path, std::ios::binary};
            if(!file) { return std::unexpected{fmt::format("cannot read {}", path_to_utf8(csv_path))}; }
            std::ostringstream buffer;
            buffer << file.rdbuf();
            text = std::move(buffer).str();
        }
        if(!text.empty() && text.back() != '\n') {
            // The last row was cut off mid-write (the run was killed): drop it, so appended rows start on a new line.
            const usize end = text.rfind('\n');
            if(end == std::string::npos) { return std::unexpected{fmt::format("{} has no complete header line", path_to_utf8(csv_path))}; }
            text.resize(end + 1);
            std::error_code error;
            std::filesystem::resize_file(csv_path, text.size(), error);
            if(error) { return std::unexpected{fmt::format("cannot repair the cut-off last line of {}: {}", path_to_utf8(csv_path), error.message())}; }
        }

        std::vector<Result> results;
        usize start = 0;
        usize line_number = 0;
        while(start < text.size()) {
            usize end = text.find('\n', start);
            if(end == std::string::npos) { end = text.size(); }
            std::string_view line{text.data() + start, end - start};
            start = end + 1;
            ++line_number;
            if(!line.empty() && line.back() == '\r') { line.remove_suffix(1); }
            if(line_number == 1) {
                if(line != csv_header) { return std::unexpected{fmt::format("{} was written by a different slopbench version (its columns differ)", path_to_utf8(csv_path))}; }
                continue;
            }
            if(line.empty()) { continue; }
            const auto f = csv_fields(line);
            Result r;
            std::string_view bad;
            usize i = 0;
            const auto take = [&](auto& value) {
                if(i >= f.size()) {
                    bad = "too few fields";
                    return;
                }
                using T = std::decay_t<decltype(value)>;
                if constexpr(std::is_same_v<T, std::string>) {
                    value = f[i];
                } else if(!parse_field(f[i], value) && bad.empty()) {
                    bad = "bad number";
                }
                ++i;
            };
            std::string format;
            std::string weighting;
            u32 multithreaded = 0;
            take(r.image);
            take(r.category);
            take(r.width);
            take(r.height);
            take(format);
            take(r.encoder);
            take(r.preset);
            take(weighting);
            take(r.ms_min);
            take(r.ms_median);
            take(r.ms_mean);
            take(r.mpix_s);
            take(r.runs);
            take(r.other_cpu);
            take(multithreaded);
            take(r.ldr.psnr);
            take(r.ldr.channel_psnr[0]);
            take(r.ldr.channel_psnr[1]);
            take(r.ldr.channel_psnr[2]);
            take(r.ldr.channel_psnr[3]);
            take(r.ldr.psnr_y);
            take(r.ldr.mse);
            take(r.ldr.rmse);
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
            const auto parsed = parse_format(format);
            if(bad.empty() && i != f.size()) { bad = "too many fields"; }
            if(bad.empty() && !parsed) { bad = "unknown format"; }
            if(!bad.empty()) { return std::unexpected{fmt::format("{} line {}: {}", path_to_utf8(csv_path), line_number, bad)}; }
            r.format = *parsed;
            r.perceptual = weighting == "perceptual";
            r.multithreaded = multithreaded != 0;
            results.push_back(std::move(r));
        }
        return results;
    }

    auto read_metadata_fields(const std::filesystem::path& json_path) -> std::map<std::string, std::string, std::less<>> {
        std::map<std::string, std::string, std::less<>> fields;
        std::ifstream file{json_path, std::ios::binary};
        std::string line;
        static const std::regex pair{R"re(^  "(\w+)": (.*?),?\r?$)re"};
        while(std::getline(file, line)) {
            std::smatch match;
            if(std::regex_match(line, match, pair)) { fields.emplace(match[1].str(), match[2].str()); }
        }
        return fields;
    }

    auto json_quote(std::string_view text) -> std::string { return json_string(text); }

    CsvReport::~CsvReport() = default;

    auto CsvReport::ok() const -> bool { return static_cast<bool>(impl->file); }

    void CsvReport::add(const Result& r) {
        const auto& q = r.ldr;
        impl->file << fmt::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            csv_field(r.image), csv_field(r.category), r.width, r.height, format_info(r.format).id, csv_field(r.encoder), csv_field(r.preset), r.weighting(),
            number(r.ms_min), number(r.ms_median), number(r.ms_mean), number(r.mpix_s, 3), r.runs, number(r.other_cpu, 4), r.multithreaded ? 1 : 0,
            number(q.psnr), number(q.channel_psnr[0]), number(q.channel_psnr[1]), number(q.channel_psnr[2]), number(q.channel_psnr[3]), number(q.psnr_y),
            number(q.mse), number(q.rmse), number(r.ssim, 6),
            number(r.ang_mean), number(r.ang_rms), number(r.ang_p99), number(r.ang_max),
            number(r.mpsnr), number(r.log_rmse, 6), number(r.hdr_rmse, 6),
            number(r.block_psnr_p1), number(r.block_psnr_min), number(r.bad_block_share, 6), number(r.msssim, 6), number(r.flip_mean, 6), number(r.flip_p99, 6),
            number(r.de00_mean, 4), number(r.de00_p99, 4),
            r.deflate_bytes, number(r.deflate_bpp, 4), r.cpu);
        impl->file.flush();
    }

    auto write_metadata(const std::filesystem::path& json_path, const RunMetadata& m, usize result_count, f64 wall_seconds) -> std::expected<void, std::string> {
        std::string encoders;
        for(usize i = 0; i < m.encoders.size(); ++i) {
            encoders += fmt::format("{}\n    {{\"name\": {}, \"version\": {}}}", i == 0 ? "" : ",", json_string(m.encoders[i].first), json_string(m.encoders[i].second));
        }
        std::string resumed;
        for(usize i = 0; i < m.resumed.size(); ++i) { resumed += fmt::format("{}{}", i == 0 ? "" : ", ", json_string(m.resumed[i])); }
        std::string worker_cpus;
        for(usize i = 0; i < m.worker_cpus.size(); ++i) { worker_cpus += fmt::format("{}{}", i == 0 ? "" : ", ", m.worker_cpus[i]); }
        const std::string text = fmt::format(
            "{{\n"
            "  \"started\": {},\n"
            "  \"cpu\": {},\n"
            "  \"core\": {},\n"
            "  \"logical_cores\": {},\n"
            "  \"pin_problems\": {},\n"
            "  \"os\": {},\n"
            "  \"compiler\": {},\n"
            "  \"flags\": {},\n"
            "  \"build_type\": {},\n"
            "  \"git_revision\": {},\n"
            "  \"command_line\": {},\n"
            "  \"min_runs\": {},\n"
            "  \"min_time_s\": {},\n"
            "  \"resumed\": [{}],\n"
            "  \"jobs\": {},\n"
            "  \"worker_cpus\": [{}],\n"
            "  \"encoders\": [{}\n  ],\n"
            "{}"
            "  \"results\": {},\n"
            "  \"wall_time_s\": {:.1f}\n"
            "}}\n",
            json_string(m.started), json_string(m.cpu), m.core, m.logical_cores, json_string(m.pin_problems), json_string(m.os), json_string(m.compiler),
            json_string(m.flags), json_string(m.build_type), json_string(m.git_revision), json_string(m.command_line), m.min_runs, m.min_time, resumed, m.jobs, worker_cpus, encoders,
            m.gpu_json.empty() ? std::string{} : fmt::format("  \"gpu\": {},\n", m.gpu_json), result_count, wall_seconds);
        std::ofstream file{json_path, std::ios::trunc};
        file << text;
        if(!file) { return std::unexpected{fmt::format("cannot write {}", path_to_utf8(json_path))}; }
        return {};
    }

    auto format_progress(const Result& r) -> std::string {
        const FormatInfo& info = format_info(r.format);
        std::string quality;
        if(info.hdr) {
            quality = fmt::format("mPSNR {:>6} dB  logRMSE {}", number(r.mpsnr, 2), number(r.log_rmse, 4));
        } else {
            quality = fmt::format("PSNR {:>6} dB  SSIM {}", number(r.ldr.psnr, 2), number(r.ssim, 4));
            if(!std::isnan(r.ldr.channel_psnr[3])) { quality += fmt::format("  A {} dB", number(r.ldr.channel_psnr[3], 2)); }
            if(!std::isnan(r.ang_mean)) { quality += fmt::format("  angle {}°", number(r.ang_mean, 2)); }
        }
        return fmt::format("{:<5} {:<24} {:>10.3f} ms {:>9.2f} Mpix/s  {}  {:.2f} bpp deflated{}  {}", info.name, r.label(), r.ms_median, r.mpix_s, quality,
            r.deflate_bpp, r.multithreaded ? "  [MULTITHREADED]" : "", r.image);
    }

    auto format_summary(std::span<const Result> results) -> std::string {
        // Mean over the results where a metric was measured.
        struct Mean {
            f64 sum = 0;
            usize count = 0;
            void add(f64 value) {
                if(std::isfinite(value)) {
                    sum += value;
                    count += 1;
                }
            }
            [[nodiscard]] auto text(i32 digits) const -> std::string { return count > 0 ? number(sum / s_cast<f64>(count), digits) : std::string{}; }
        };
        struct Group {
            usize images = 0;
            f64 pixels = 0;
            f64 seconds = 0;
            f64 psnr_sum = 0;   // mean of per-image PSNR (finite values)
            usize psnr_count = 0;
            f64 mse_pixels = 0; // pooled MSE, weighted by pixels
            f64 ssim_sum = 0;
            usize ssim_count = 0;
            f64 psnr_y_sum = 0;
            usize psnr_y_count = 0;
            f64 deflate_bits = 0;
            f64 angle_sum = 0;
            usize angle_count = 0;
            Mean block_p1;
            Mean flip;
            Mean de00;
            bool multithreaded = false;
        };
        // Keyed by format, encoder, then the order the presets ran in (fastest first), then weighting.
        std::map<std::string, usize> preset_order;
        for(const auto& r : results) { preset_order.try_emplace(r.encoder + ":" + r.preset, preset_order.size()); }
        std::map<std::tuple<u8, std::string, usize, bool>, Group> groups;
        std::map<std::tuple<u8, std::string, usize, bool>, std::string> labels;
        for(const auto& r : results) {
            const auto key = std::tuple{s_cast<u8>(r.format), r.encoder, preset_order[r.encoder + ":" + r.preset], r.perceptual};
            Group& g = groups[key];
            labels[key] = r.label();
            const f64 pixels = s_cast<f64>(r.width) * r.height;
            g.images += 1;
            g.pixels += pixels;
            g.seconds += r.ms_median / 1000.0;
            g.deflate_bits += s_cast<f64>(r.deflate_bytes) * 8.0;
            if(std::isfinite(r.ldr.psnr_y)) {
                g.psnr_y_sum += r.ldr.psnr_y;
                g.psnr_y_count += 1;
            }
            g.multithreaded = g.multithreaded || r.multithreaded;
            const f64 psnr = format_info(r.format).hdr ? r.mpsnr : r.ldr.psnr;
            if(std::isfinite(psnr)) {
                g.psnr_sum += psnr;
                g.psnr_count += 1;
            }
            if(!format_info(r.format).hdr && !std::isnan(r.ldr.mse)) { g.mse_pixels += r.ldr.mse * pixels; }
            if(!std::isnan(r.ssim)) {
                g.ssim_sum += r.ssim;
                g.ssim_count += 1;
            }
            if(!std::isnan(r.ang_mean)) {
                g.angle_sum += r.ang_mean;
                g.angle_count += 1;
            }
            g.block_p1.add(r.block_psnr_p1);
            g.flip.add(r.flip_mean);
            g.de00.add(r.de00_mean);
        }

        std::string out = fmt::format("\n{:<5} {:<24} {:>6} {:>10} {:>12} {:>12} {:>8} {:>8} {:>8} {:>7} {:>6} {:>9} {:>8}\n", "fmt", "encoder:preset", "images", "Mpix/s",
            "PSNR mean", "PSNR pooled", "PSNR-Y", "SSIM", "block p1", "FLIP", "dE00", "angle°", "deflate");
        out += std::string(136, '-') + "\n";
        for(const auto& [key, g] : groups) {
            const auto format = s_cast<BcFormat>(std::get<0>(key));
            const bool hdr = format_info(format).hdr;
            const f64 mean_psnr = g.psnr_count > 0 ? g.psnr_sum / s_cast<f64>(g.psnr_count) : not_measured;
            const f64 pooled = hdr ? not_measured : psnr_from_mse(g.mse_pixels / g.pixels);
            out += fmt::format("{:<5} {:<24} {:>6} {:>10.2f} {:>12} {:>12} {:>8} {:>8} {:>8} {:>7} {:>6} {:>9} {:>8.3f}{}\n", format_info(format).name, labels[key],
                g.images, g.pixels / g.seconds / 1e6, number(mean_psnr, 2) + (hdr ? " m" : ""), number(pooled, 2),
                g.psnr_y_count > 0 ? number(g.psnr_y_sum / s_cast<f64>(g.psnr_y_count), 2) : std::string{},
                g.ssim_count > 0 ? number(g.ssim_sum / s_cast<f64>(g.ssim_count), 4) : std::string{}, g.block_p1.text(2), g.flip.text(4), g.de00.text(2),
                g.angle_count > 0 ? number(g.angle_sum / s_cast<f64>(g.angle_count), 2) : std::string{}, g.deflate_bits / g.pixels,
                g.multithreaded ? "  [MULTITHREADED]" : "");
        }
        out += "Mpix/s = total pixels / total median encode time. PSNR in dB (BC6H: mPSNR, marked m). Pooled = PSNR of the pixel-weighted mean MSE.\n"
               "PSNR-Y = mean luma PSNR (RGB formats). block p1 = mean of each image's 1st-percentile 4x4-block PSNR. FLIP (lower is better) and\n"
               "dE00 (CIEDE2000) = means over sRGB colour images. deflate = bits per pixel after deflate (pooled). +p = perceptual weighting.\n";
        return out;
    }

    GpuCsvReport::GpuCsvReport(const std::filesystem::path& csv_path) {
        std::error_code error;
        std::filesystem::create_directories(csv_path.parent_path(), error);
        file.open(csv_path, std::ios::trunc);
        if(file) { file << gpu_csv_header << '\n' << std::flush; }
    }

    void GpuCsvReport::add(const GpuResult& r) {
        const auto& q = r.ldr;
        file << fmt::format("{},{},{},{},{},{},{},{},CUDA,{},host-sync,", csv_field(r.image), csv_field(r.category), r.width, r.height, format_info(r.format).id, csv_field(r.encoder),
            csv_field(r.preset), r.weighting(), csv_field(r.device));
        file << fmt::format("{},{},{},{},{},{},{},{},{},{},{},", number(r.gpu_ms_min), number(r.gpu_ms_median), number(r.gpu_ms_mean), number(r.mpix_s_gpu, 3), r.gpu_runs,
            number(r.wall_ms_min), number(r.wall_ms_median), number(r.wall_ms_mean), number(r.mpix_s_wall, 3), r.wall_runs, number(r.host_cpu, 4));
        file << fmt::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", number(q.psnr), number(q.channel_psnr[0]), number(q.channel_psnr[1]), number(q.channel_psnr[2]),
            number(q.channel_psnr[3]), number(q.psnr_y), number(q.mse), number(q.rmse), number(r.ssim, 6), number(r.ang_mean), number(r.ang_rms), number(r.ang_p99), number(r.ang_max),
            number(r.mpsnr), number(r.log_rmse, 6), number(r.hdr_rmse, 6), r.deflate_bytes, number(r.deflate_bpp, 4), number(r.event_ms_median));
        file.flush();
    }

    auto gpu_json(const GpuInfo& gpu) -> std::string {
        std::string processes;
        for(const auto& p : gpu.processes) {
            processes += fmt::format("{}{{\"pid\": {}, \"name\": {}, \"sm_percent\": {}}}", processes.empty() ? "" : ", ", p.pid, json_string(p.name), p.sm_percent);
        }
        return fmt::format("{{\"name\": {}, \"nvml_driver\": {}, \"cuda\": {}, \"compute_capability\": {}, \"vram_mb\": {}, \"load_at_start\": {}}}", json_string(gpu.name),
            json_string(gpu.driver), json_string(gpu.cuda), json_string(gpu.capability), gpu.vram_bytes / (1024 * 1024),
            gpu.load_available ? fmt::format("{{\"utilization_percent\": {}, \"processes\": [{}]}}", gpu.utilization, processes) : std::string{"null"});
    }

    auto format_gpu_progress(const GpuResult& r) -> std::string {
        return fmt::format("{:<5} {:<24} gpu {:>8.3f} ms {:>8.0f} Mpix/s  events {:>8.3f} ms  wall {:>8.3f} ms {:>7.0f} Mpix/s  {} {} dB  {}", format_info(r.format).name, r.label(), r.gpu_ms_median,
            r.mpix_s_gpu, r.event_ms_median, r.wall_ms_median, r.mpix_s_wall, format_info(r.format).hdr ? "mPSNR" : "PSNR", number(format_info(r.format).hdr ? r.mpsnr : r.ldr.psnr, 2), r.image);
    }

    auto format_gpu_summary(std::span<const GpuResult> results) -> std::string {
        struct Group {
            std::string label;
            usize images = 0;
            f64 mpix = 0;
            f64 gpu_seconds = 0;
            f64 event_seconds = 0;
            f64 wall_seconds = 0;
            f64 psnr = 0;
            usize psnr_count = 0;
            f64 psnr_y = 0;
            usize psnr_y_count = 0;
            f64 mse_mpix = 0;
        };
        std::map<std::tuple<u8, bool, usize>, Group> groups;  // format, weighting, then the order the presets ran in
        std::map<std::string, usize> order;
        for(const auto& r : results) {
            Group& g = groups[{s_cast<u8>(r.format), r.perceptual, order.try_emplace(r.preset, order.size()).first->second}];
            const f64 mpix = s_cast<f64>(r.width) * r.height / 1e6;
            g.label = r.label();
            g.images += 1;
            g.mpix += mpix;
            g.gpu_seconds += r.gpu_ms_median / 1000.0;
            g.event_seconds += r.event_ms_median / 1000.0;
            g.wall_seconds += r.wall_ms_median / 1000.0;
            g.mse_mpix += r.ldr.mse * mpix;
            const f64 psnr = format_info(r.format).hdr ? r.mpsnr : r.ldr.psnr;
            if(std::isfinite(psnr)) {
                g.psnr += psnr;
                g.psnr_count += 1;
            }
            if(std::isfinite(r.ldr.psnr_y)) {
                g.psnr_y += r.ldr.psnr_y;
                g.psnr_y_count += 1;
            }
        }
        std::string out = fmt::format("\n{:<6} {:<26} {:>6} {:>12} {:>12} {:>12} {:>10} {:>12} {:>8}\n", "format", "encoder:preset", "images", "GPU Mpix/s", "event Mpix/s", "wall Mpix/s",
            "PSNR mean", "PSNR pooled", "PSNR-Y");
        out += std::string(112, '-') + "\n";
        for(const auto& [key, g] : groups) {
            const FormatInfo& format = format_info(s_cast<BcFormat>(std::get<0>(key)));
            out += fmt::format("{:<6} {:<26} {:>6} {:>12.0f} {:>12.0f} {:>12.0f} {:>10} {:>12} {:>8}\n", format.name, g.label, g.images, g.mpix / g.gpu_seconds, g.mpix / g.event_seconds, g.mpix / g.wall_seconds,
                g.psnr_count > 0 ? number(g.psnr / s_cast<f64>(g.psnr_count), 3) : std::string{}, format.hdr ? std::string{} : number(psnr_from_mse(g.mse_mpix / g.mpix), 3),
                g.psnr_y_count > 0 ? number(g.psnr_y / s_cast<f64>(g.psnr_y_count), 3) : std::string{});
        }
        out += "Mpix/s = total pixels / total median time. GPU: device to device, the host clock between two device syncs. event: the kernels\n"
               "between two CUDA events. wall: host to host (upload, encode, readback). +p = perceptual weighting.\n"
               "PSNR of BC6H: mPSNR.\n";
        return out;
    }

    auto timestamp_for_file_name() -> std::string {
        const std::tm t = local_time();
        return fmt::format("{:04}{:02}{:02}-{:02}{:02}{:02}", t.tm_year + 1900, t.tm_mon + 1, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec);
    }

    auto timestamp_iso() -> std::string {
        const std::tm t = local_time();
        return fmt::format("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}", t.tm_year + 1900, t.tm_mon + 1, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec);
    }
}
