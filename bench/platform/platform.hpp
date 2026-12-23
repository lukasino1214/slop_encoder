#pragma once

namespace slopbench::platform {
    // Prepares the calling thread for timing: the process gets high priority, the thread highest priority, and the
    // thread is pinned to one logical core. Returns a description of what could not be applied (empty when all worked).
    auto pin_benchmark_thread(u32 core) -> std::string;

    // CPU time used so far by the whole process and by the calling thread, plus a wall clock in the same unit
    // (Windows x86-64: cycle counts from QueryProcessCycleTime / QueryThreadCycleTime, which advance at the TSC rate,
    // and __rdtsc; elsewhere: nanoseconds of CPU time and CLOCK_MONOTONIC). wall is 0 where no comparable clock exists.
    struct CpuCounters {
        u64 process = 0;
        u64 thread = 0;
        u64 wall = 0;
    };
    auto cpu_counters() -> CpuCounters;

    // The single-thread check, over the interval between two samples: CPU time the process used beyond one core,
    // relative to the elapsed time, i.e. (process CPU - wall) / wall. A single-threaded encoder stays near 0, N
    // threads working in parallel give about N - 1. A library that hands the work to helper threads confined to the
    // benchmark thread's core (NVTT 3, see its adapter) also stays near 0: only one thread runs at a time. Idle
    // system threads (loader, thread pool workers waiting for work) cost almost nothing. Without a wall clock in CPU
    // units it falls back to (process CPU - benchmark thread CPU) / benchmark thread CPU.
    auto extra_cpu_share(const CpuCounters& before, const CpuCounters& after) -> f64;

    // Number of threads the process has right now, or 0 if it cannot be read. Reported next to the CPU check.
    auto process_thread_count() -> u32;

    // CPU brand string from cpuid, e.g. "AMD Ryzen 9 7950X 16-Core Processor".
    auto cpu_name() -> std::string;
    auto logical_core_count() -> u32;
    auto os_name() -> std::string;

    // Compiler, flags and configuration this binary was built with.
    auto compiler() -> std::string_view;
    auto compile_flags() -> std::string;
    auto build_type() -> std::string_view;

    // Short hash of HEAD in the source tree, or empty when it is not a git checkout.
    auto git_revision(const std::filesystem::path& source_dir) -> std::string;
    // Logical CPUs grouped by physical core: one entry per core, each with its logical CPUs in ascending order (two on
    // an SMT machine such as the 7950X: 0/1, 2/3, ...). Cores are ordered by their first logical CPU. Falls back to
    // one core per logical CPU when the topology cannot be read. Windows: processor group 0 only.
    auto physical_cores() -> std::vector<std::vector<u32>>;

    // Full path of the running executable.
    auto executable_path() -> std::filesystem::path;

    // A child process with pipes on its stdin and stdout; stderr is shared with this process. Children are tied to
    // this process: they are killed when it exits (job object on Windows, PR_SET_PDEATHSIG on Linux).
    struct ChildProcess {
        static auto spawn(const std::filesystem::path& executable, std::span<const std::string> arguments) -> std::expected<std::unique_ptr<ChildProcess>, std::string>;

        ChildProcess();
        ~ChildProcess();  // closes the pipes and waits for the child
        ChildProcess(const ChildProcess&) = delete;
        ChildProcess(ChildProcess&&) = delete;
        auto operator=(const ChildProcess&) -> ChildProcess& = delete;
        auto operator=(ChildProcess&&) -> ChildProcess& = delete;

        // Writes text plus a newline to the child's stdin. False when the child is gone.
        auto write_line(std::string_view text) -> bool;
        // Blocks until the child writes a full line (returned without the newline) or closes its stdout (false).
        auto read_line(std::string& line) -> bool;
        // Closes the child's stdin, which tells a worker to exit.
        void close_input();
        void kill();
        // Waits for the child to exit and returns its exit code.
        auto wait() -> i32;

        struct Impl;
        std::unique_ptr<Impl> impl;
    };

    // For worker processes: keeps the real stdout for the parent's protocol and sends everything else written to
    // stdout (printf in a library, fmt::println) to stderr instead, so it cannot corrupt the protocol.
    struct ProtocolOutput {
        // Writes text plus a newline to the real stdout, unbuffered.
        void write_line(std::string_view text) const;
        int fd = -1;
    };
    auto isolate_protocol_stdout() -> ProtocolOutput;

    // ---- Terminal ----
    // True when stdout is an interactive console/terminal (not redirected to a file or pipe).
    auto stdout_is_terminal() -> bool;
    // Turns on ANSI/VT escape processing for stdout (Windows console); true when escapes will work.
    auto enable_vt() -> bool;
    // Puts the console mode enable_vt changed back.
    void restore_terminal_mode();
    // Visible size of the terminal window in characters; {80, 25} when unknown.
    struct TerminalSize {
        u32 columns = 80;
        u32 rows = 25;
    };
    auto terminal_size() -> TerminalSize;

    // Ctrl+C (and Ctrl+Break) only set a flag from now on instead of ending the process, so a parallel run can stop
    // its workers and leave the terminal tidy. Child processes still get Ctrl+C from the console and exit.
    void install_interrupt_flag();
    auto interrupted() -> bool;
}
