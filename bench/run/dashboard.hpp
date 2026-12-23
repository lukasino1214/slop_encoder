#pragma once

namespace slopbench {
    // A snapshot of a parallel run, rendered either as the full-screen live dashboard or as a plain status block (when
    // output is redirected). Durations in seconds; negative means unknown.
    struct WorkerView {
        enum class State : u8 { busy, idle, finished, crashed };
        u32 cpu = 0;
        State state = State::idle;
        std::string format;   // "BC7"
        std::string label;    // "cvtt:best+p"
        std::string image;    // "normal/forest_bramble_normal.png"
        u64 pixels = 0;
        std::string phase;    // "run 3/5", "metrics", ...
        f64 elapsed = -1;
        f64 left = -1;
        u32 jobs_done = 0;
        u32 deaths = 0;
    };

    struct DashboardView {
        std::string title;             // "slopbench  -j 8  AMD Ryzen 9 7950X ..."
        f64 elapsed = 0;
        f64 eta = -1;                  // seconds until the last job ends
        usize unmeasured_combos = 0;   // combinations without a measured rate: the ETA is a lower bound
        f64 work_done = -1;            // fraction of the estimated total work
        usize done = 0;
        usize total = 0;
        usize results = 0;
        usize failed = 0;
        usize skipped_images = 0;
        usize resumed = 0;             // rows already in the CSV from an earlier session
        bool interrupted = false;
        std::vector<WorkerView> workers;
        std::span<const std::string> recent_results;  // oldest first
        std::span<const std::string> notes;           // oldest first
    };

    auto format_duration(f64 seconds) -> std::string;  // "42s", "5m12s", "1h52m", "2d03h"

    // The full-screen frame: lines separated by '\n', each at most `columns` wide, at most `rows` lines, with ANSI colours.
    auto render_dashboard(const DashboardView& view, u32 columns, u32 rows) -> std::string;
    // A plain-text status block for logs (no escapes).
    auto render_status(const DashboardView& view) -> std::string;

    // Owns the terminal while the dashboard is shown: alternate screen, hidden cursor, VT mode; restored by close() or
    // the destructor.
    struct DashboardScreen {
        DashboardScreen() = default;
        ~DashboardScreen();
        DashboardScreen(const DashboardScreen&) = delete;
        DashboardScreen(DashboardScreen&&) = delete;
        auto operator=(const DashboardScreen&) -> DashboardScreen& = delete;
        auto operator=(DashboardScreen&&) -> DashboardScreen& = delete;

        auto open() -> bool;  // false when the terminal cannot show it
        void draw(const DashboardView& view);
        void close();
        [[nodiscard]] auto is_open() const -> bool { return active; }

      private:
        bool active = false;
    };
}
