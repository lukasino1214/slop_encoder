#include <run/dashboard.hpp>

#include <platform/platform.hpp>

#include <cstdio>

namespace slopbench {
    namespace {
        constexpr std::string_view reset = "\x1b[0m";
        constexpr std::string_view bold = "\x1b[1m";
        constexpr std::string_view green = "\x1b[32m";
        constexpr std::string_view grey = "\x1b[90m";
        constexpr std::string_view red = "\x1b[31m";
        constexpr std::string_view yellow = "\x1b[33m";
        constexpr std::string_view cyan = "\x1b[36m";

        struct Line {
            std::string text;
            std::string_view colour;
        };

        // Number of code points (every character used here is one column wide).
        auto columns_of(std::string_view text) -> usize {
            usize count = 0;
            for(const char c : text) { count += (s_cast<unsigned char>(c) & 0xC0u) != 0x80u ? 1u : 0u; }
            return count;
        }

        // The first `width` code points.
        auto fit(std::string_view text, usize width) -> std::string {
            usize count = 0;
            for(usize i = 0; i < text.size(); ++i) {
                if((s_cast<unsigned char>(text[i]) & 0xC0u) != 0x80u) {
                    if(count == width) { return std::string{text.substr(0, i)}; }
                    ++count;
                }
            }
            return std::string{text};
        }

        // Exactly `width` columns: cut, or padded with spaces.
        auto pad(std::string_view text, usize width) -> std::string {
            std::string out = fit(text, width);
            out.append(width - columns_of(out), ' ');
            return out;
        }

        auto pad_left(std::string_view text, usize width) -> std::string {
            std::string out = fit(text, width);
            return std::string(width - columns_of(out), ' ') + out;
        }

        // Keeps the end of a long name ("…ramble_normal.png"): the file name matters more than the folder.
        auto fit_left(std::string_view text, usize width) -> std::string {
            const usize n = columns_of(text);
            if(n <= width) { return pad(text, width); }
            if(width == 0) { return {}; }
            usize skip = n - (width - 1);
            usize i = 0;
            while(i < text.size() && skip > 0) {
                ++i;
                while(i < text.size() && (s_cast<unsigned char>(text[i]) & 0xC0u) == 0x80u) { ++i; }
                --skip;
            }
            return "…" + std::string{text.substr(i)};
        }

        auto bar(f64 fraction, usize width) -> std::string {
            fraction = std::clamp(fraction, 0.0, 1.0);
            const auto filled = s_cast<usize>(std::lround(fraction * s_cast<f64>(width)));
            std::string out;
            for(usize i = 0; i < width; ++i) { out += i < filled ? "█" : "░"; }
            return out;
        }

        auto megapixels(u64 pixels) -> std::string { return pixels == 0 ? std::string{} : fmt::format("{:.1f}M", s_cast<f64>(pixels) / 1e6); }

        auto eta_text(const DashboardView& v) -> std::string {
            if(v.eta < 0) { return v.unmeasured_combos > 0 ? fmt::format("ETA unknown ({} combos not yet measured)", v.unmeasured_combos) : "ETA unknown"; }
            if(v.unmeasured_combos > 0) { return fmt::format("ETA ≥ {} ({} combos not yet measured)", format_duration(v.eta), v.unmeasured_combos); }
            return fmt::format("ETA ~{}", format_duration(v.eta));
        }

        auto overview(const DashboardView& v) -> std::array<std::string, 3> {
            const f64 fraction = v.total > 0 ? s_cast<f64>(v.done) / s_cast<f64>(v.total) : 0.0;
            std::string jobs = fmt::format("jobs {}/{}  {:.0f}%", v.done, v.total, fraction * 100.0);
            std::string work = v.work_done >= 0 ? fmt::format("work done {}{:.0f}% (by estimated time)", v.unmeasured_combos > 0 ? "≤" : "~", v.work_done * 100.0)
                                                : std::string{};
            std::string resumed = v.resumed > 0 ? fmt::format("  resumed: {} already done", v.resumed) : std::string{};
            usize busy = 0;
            usize idle = 0;
            usize crashed = 0;
            for(const auto& w : v.workers) {
                busy += w.state == WorkerView::State::busy ? 1u : 0u;
                idle += w.state == WorkerView::State::idle ? 1u : 0u;
                crashed += w.state == WorkerView::State::crashed ? 1u : 0u;
            }
            return {
                fmt::format("{}   elapsed {}   {}", v.title, format_duration(v.elapsed), v.interrupted ? std::string{"INTERRUPTED: stopping workers"} : eta_text(v)),
                fmt::format("{}  {}  {}{}", jobs, bar(fraction, 30), work, resumed),
                fmt::format("results {}  failed {}  skipped images {}  workers {} busy / {} idle / {} crashed", v.results, v.failed, v.skipped_images, busy, idle,
                    crashed),
            };
        }

        auto worker_text(const WorkerView& w) -> std::string {
            switch(w.state) {
            case WorkerView::State::idle: return "idle (waiting for a job)";
            case WorkerView::State::finished: return fmt::format("finished ({} jobs)", w.jobs_done);
            case WorkerView::State::crashed: return fmt::format("gave up after {} crashes ({} jobs)", w.deaths, w.jobs_done);
            case WorkerView::State::busy: break;
            }
            return {};
        }

        auto left_text(f64 left) -> std::string { return left < 0 ? std::string{"?"} : "~" + format_duration(left); }
    }

    auto format_duration(f64 seconds) -> std::string {
        if(seconds < 0 || !std::isfinite(seconds)) { return "?"; }
        const auto s = s_cast<u64>(std::llround(seconds));
        if(s < 60) { return fmt::format("{}s", s); }
        if(s < 3600) { return fmt::format("{}m{:02}s", s / 60, s % 60); }
        if(s < 86400) { return fmt::format("{}h{:02}m", s / 3600, (s % 3600) / 60); }
        return fmt::format("{}d{:02}h", s / 86400, (s % 86400) / 3600);
    }

    auto render_dashboard(const DashboardView& v, u32 columns, u32 rows) -> std::string {
        // One column short of the width, so a full line never wraps.
        const usize width = columns > 1 ? columns - 1 : 1;
        std::vector<Line> lines;
        const auto head = overview(v);
        lines.push_back({head[0], v.interrupted ? red : bold});
        lines.push_back({head[1], cyan});
        lines.push_back({head[2], v.failed > 0 ? yellow : std::string_view{}});
        lines.push_back({});

        // Worker table. The image column takes what the fixed columns leave.
        constexpr usize label_width = 24;
        constexpr usize fixed = 3 + 2 + 5 + label_width + 2 + 2 + 6 + 2 + 14 + 2 + 8 + 2 + 8 + 2 + 5;
        const usize image_width = std::min<usize>(width > fixed + 16 ? width - fixed : 16, 56);
        lines.push_back({fmt::format("CPU  {}{}  {}  {}  {}  {}  {}  {}", pad("job", 5), pad("", label_width), pad("image", image_width), pad_left("size", 6),
                             pad("phase", 14), pad_left("elapsed", 8), pad_left("left", 8), pad_left("jobs", 5)),
            bold});
        for(const auto& w : v.workers) {
            if(w.state != WorkerView::State::busy) {
                lines.push_back({fmt::format("{}  {}{}", pad_left(std::to_string(w.cpu), 3), pad("—", 5), worker_text(w)),
                    w.state == WorkerView::State::crashed ? red : grey});
                continue;
            }
            lines.push_back({fmt::format("{}  {}{}  {}  {}  {}  {}  {}  {}", pad_left(std::to_string(w.cpu), 3), pad(w.format, 5), pad(w.label, label_width),
                                 fit_left(w.image, image_width), pad_left(megapixels(w.pixels), 6), pad(w.phase, 14), pad_left(format_duration(w.elapsed), 8),
                                 pad_left(left_text(w.left), 8), pad_left(std::to_string(w.jobs_done), 5)),
                green});
        }

        // Recent results and notes share what is left of the height.
        const usize used = lines.size();
        const usize available = rows > used ? rows - used : 0;
        usize note_lines = 0;
        if(!v.notes.empty() && available >= 4) { note_lines = std::min({v.notes.size(), std::max<usize>(1, available / 3), usize{6}}); }
        const usize note_block = note_lines > 0 ? note_lines + 2 : 0;
        const usize result_lines = available > note_block + 2 ? available - note_block - 2 : 0;
        if(result_lines > 0) {
            lines.push_back({});
            lines.push_back({"Recent results", bold});
            const usize count = std::min(result_lines, v.recent_results.size());
            for(usize i = v.recent_results.size() - count; i < v.recent_results.size(); ++i) { lines.push_back({"  " + v.recent_results[i], {}}); }
        }
        if(note_lines > 0) {
            lines.push_back({});
            lines.push_back({"Notes", bold});
            for(usize i = v.notes.size() - note_lines; i < v.notes.size(); ++i) {
                const std::string& note = v.notes[i];
                const bool bad = note.find("crash") != std::string::npos || note.find("failed") != std::string::npos;
                lines.push_back({"  " + note, bad ? red : yellow});
            }
        }

        if(lines.size() > rows) { lines.resize(rows); }
        std::string frame;
        for(usize i = 0; i < lines.size(); ++i) {
            if(i > 0) { frame += '\n'; }
            frame += lines[i].colour;
            frame += fit(lines[i].text, width);
            if(!lines[i].colour.empty()) { frame += reset; }
        }
        return frame;
    }

    auto render_status(const DashboardView& v) -> std::string {
        const auto head = overview(v);
        std::string out = fmt::format("--- status: {}\n    {}\n    {}\n", head[0], head[1], head[2]);
        for(const auto& w : v.workers) {
            if(w.state != WorkerView::State::busy) {
                out += fmt::format("    cpu {:>2}  {}\n", w.cpu, worker_text(w));
                continue;
            }
            out += fmt::format("    cpu {:>2}  {:<5} {:<24} {}  {}  {}  elapsed {}  left {}\n", w.cpu, w.format, w.label, w.image, megapixels(w.pixels), w.phase,
                format_duration(w.elapsed), left_text(w.left));
        }
        out += "---";
        return out;
    }

    DashboardScreen::~DashboardScreen() { close(); }

    auto DashboardScreen::open() -> bool {
        if(active) { return true; }
        if(!platform::enable_vt()) { return false; }
        std::fputs("\x1b[?1049h\x1b[?25l\x1b[H\x1b[2J", stdout);  // alternate screen, hide cursor, clear
        std::fflush(stdout);
        active = true;
        return true;
    }

    void DashboardScreen::draw(const DashboardView& view) {
        if(!active) { return; }
        const auto size = platform::terminal_size();
        std::string frame = "\x1b[H";
        const std::string body = render_dashboard(view, size.columns, size.rows);
        // Clear the rest of every line, then everything below the last one.
        for(const char c : body) {
            if(c == '\n') { frame += "\x1b[K"; }
            frame += c;
        }
        frame += "\x1b[K\x1b[J";
        std::fwrite(frame.data(), 1, frame.size(), stdout);
        std::fflush(stdout);
    }

    void DashboardScreen::close() {
        if(!active) { return; }
        std::fputs("\x1b[0m\x1b[?25h\x1b[?1049l", stdout);  // reset colours, show cursor, back to the normal screen
        std::fflush(stdout);
        platform::restore_terminal_mode();
        active = false;
    }
}
