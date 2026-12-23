#include <platform/platform.hpp>

#include <fstream>
#include <thread>

#include <atomic>
#include <map>

#if defined(_WIN32)
#include <windows.h>
#include <tlhelp32.h>
#include <intrin.h>
#include <fcntl.h>
#include <io.h>
#else
#include <cpuid.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

#ifndef SLOP_COMPILER
#define SLOP_COMPILER "unknown"
#endif
#ifndef SLOP_CXX_FLAGS
#define SLOP_CXX_FLAGS ""
#endif
#ifndef SLOP_CXX_FLAGS_CONFIG
#define SLOP_CXX_FLAGS_CONFIG ""
#endif
#ifndef SLOP_BUILD_TYPE
#define SLOP_BUILD_TYPE "unknown"
#endif

namespace slopbench::platform {
    auto pin_benchmark_thread(u32 core) -> std::string {
        std::string problems;
        const auto note = [&problems](std::string_view what) {
            if(!problems.empty()) { problems += "; "; }
            problems += what;
        };
        if(core >= logical_core_count()) {
            note(fmt::format("core {} does not exist ({} logical cores)", core, logical_core_count()));
            return problems;
        }
#if defined(_WIN32)
        if(SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) == FALSE) { note("cannot raise process priority"); }
        if(SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) == FALSE) { note("cannot raise thread priority"); }
        if(core >= 64) {
            note("cores above 63 need processor groups, which are not supported");
        } else if(SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << core) == 0) {
            note(fmt::format("cannot pin to core {} (error {})", core, GetLastError()));
        }
        // Keep the core from parking or the timer from being coarsened while the benchmark runs.
        SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
#else
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(core, &set);
        if(pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) { note(fmt::format("cannot pin to core {}", core)); }
#endif
        // Let the scheduler move the thread onto its core before the first measurement.
        std::this_thread::yield();
        return problems;
    }

    auto cpu_counters() -> CpuCounters {
        CpuCounters counters;
#if defined(_WIN32)
        ULONG64 process = 0;
        ULONG64 thread = 0;
        QueryProcessCycleTime(GetCurrentProcess(), &process);
        QueryThreadCycleTime(GetCurrentThread(), &thread);
        counters.process = process;
        counters.thread = thread;
#if defined(_M_X64) || defined(__x86_64__)
        counters.wall = __rdtsc();
#endif
#else
        timespec ts = {};
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
        counters.process = s_cast<u64>(ts.tv_sec) * 1'000'000'000ull + s_cast<u64>(ts.tv_nsec);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
        counters.thread = s_cast<u64>(ts.tv_sec) * 1'000'000'000ull + s_cast<u64>(ts.tv_nsec);
        clock_gettime(CLOCK_MONOTONIC, &ts);
        counters.wall = s_cast<u64>(ts.tv_sec) * 1'000'000'000ull + s_cast<u64>(ts.tv_nsec);
#endif
        return counters;
    }

    auto extra_cpu_share(const CpuCounters& before, const CpuCounters& after) -> f64 {
        const auto all = s_cast<f64>(after.process - before.process);
        if(before.wall != 0 && after.wall > before.wall) {
            const auto wall = s_cast<f64>(after.wall - before.wall);
            return std::max(0.0, all - wall) / wall;
        }
        const auto own = s_cast<f64>(after.thread - before.thread);
        return own > 0.0 ? std::max(0.0, all - own) / own : 0.0;
    }

    auto process_thread_count() -> u32 {
#if defined(_WIN32)
        HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if(snapshot == INVALID_HANDLE_VALUE) { return 0; }
        const DWORD pid = GetCurrentProcessId();
        u32 count = 0;
        THREADENTRY32 entry = {};
        entry.dwSize = sizeof(entry);
        if(Thread32First(snapshot, &entry) != FALSE) {
            do {
                if(entry.th32OwnerProcessID == pid) { ++count; }
                entry.dwSize = sizeof(entry);
            } while(Thread32Next(snapshot, &entry) != FALSE);
        }
        CloseHandle(snapshot);
        return count;
#else
        std::ifstream status{"/proc/self/status"};
        std::string line;
        while(std::getline(status, line)) {
            if(line.starts_with("Threads:")) { return s_cast<u32>(std::stoul(line.substr(8))); }
        }
        return 0;
#endif
    }

    auto cpu_name() -> std::string {
        std::array<u32, 12> brand = {};
#if defined(_WIN32)
        std::array<int, 4> regs = {};
        __cpuid(regs.data(), s_cast<int>(0x80000000u));
        if(s_cast<u32>(regs[0]) < 0x80000004u) { return "unknown"; }
        for(u32 i = 0; i < 3; ++i) {
            __cpuid(regs.data(), s_cast<int>(0x80000002u + i));
            for(u32 j = 0; j < 4; ++j) { brand[i * 4 + j] = s_cast<u32>(regs[j]); }
        }
#else
        if(__get_cpuid_max(0x80000000u, nullptr) < 0x80000004u) { return "unknown"; }
        for(u32 i = 0; i < 3; ++i) { __get_cpuid(0x80000002u + i, &brand[i * 4], &brand[i * 4 + 1], &brand[i * 4 + 2], &brand[i * 4 + 3]); }
#endif
        std::string name(r_cast<const char*>(brand.data()), sizeof(brand));
        name.resize(std::strlen(name.c_str()));
        const auto first = name.find_first_not_of(' ');
        const auto last = name.find_last_not_of(' ');
        return first == std::string::npos ? std::string{"unknown"} : name.substr(first, last - first + 1);
    }

    auto logical_core_count() -> u32 {
        return std::max(1u, std::thread::hardware_concurrency());
    }

    auto os_name() -> std::string {
#if defined(_WIN32)
        // RtlGetVersion reports the real version; GetVersionEx is capped by the manifest.
        using RtlGetVersionFn = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
        if(HMODULE ntdll = GetModuleHandleW(L"ntdll.dll"); ntdll != nullptr) {
            if(auto fn = r_cast<RtlGetVersionFn>(r_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion"))); fn != nullptr) {
                RTL_OSVERSIONINFOW info = {};
                info.dwOSVersionInfoSize = sizeof(info);
                if(fn(&info) == 0) { return fmt::format("Windows {}.{}.{}", info.dwMajorVersion, info.dwMinorVersion, info.dwBuildNumber); }
            }
        }
        return "Windows";
#else
        utsname name = {};
        if(uname(&name) != 0) { return "unknown"; }
        return fmt::format("{} {}", name.sysname, name.release);
#endif
    }

    auto compiler() -> std::string_view { return SLOP_COMPILER; }

    auto compile_flags() -> std::string {
        std::string flags = fmt::format("{} {}", SLOP_CXX_FLAGS, SLOP_CXX_FLAGS_CONFIG);
        const auto first = flags.find_first_not_of(' ');
        const auto last = flags.find_last_not_of(' ');
        return first == std::string::npos ? std::string{} : flags.substr(first, last - first + 1);
    }

    auto build_type() -> std::string_view { return SLOP_BUILD_TYPE; }

    auto git_revision(const std::filesystem::path& source_dir) -> std::string {
        // Read .git/HEAD directly instead of running git: no child process, works without git on PATH.
        const auto git_dir = source_dir / ".git";
        std::ifstream head_file{git_dir / "HEAD"};
        std::string head;
        if(!std::getline(head_file, head)) { return {}; }
        if(head.starts_with("ref: ")) {
            const std::string ref = head.substr(5);
            std::ifstream ref_file{git_dir / ref};
            std::string hash;
            if(std::getline(ref_file, hash)) { return hash.substr(0, 12); }
            // Packed refs.
            std::ifstream packed{git_dir / "packed-refs"};
            std::string line;
            while(std::getline(packed, line)) {
                if(line.size() > 41 && line.substr(41) == ref) { return line.substr(0, 12); }
            }
            return {};
        }
        return head.substr(0, 12);
    }
    auto physical_cores() -> std::vector<std::vector<u32>> {
        std::vector<std::vector<u32>> cores;
#if defined(_WIN32)
        DWORD length = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
        std::vector<u8> buffer(length);
        if(length > 0 && GetLogicalProcessorInformationEx(RelationProcessorCore, r_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &length) != FALSE) {
            for(DWORD offset = 0; offset < length;) {
                const auto* info = r_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + offset);
                offset += info->Size;
                if(info->Relationship != RelationProcessorCore || info->Processor.GroupCount == 0 || info->Processor.GroupMask[0].Group != 0) { continue; }
                std::vector<u32> cpus;
                const KAFFINITY mask = info->Processor.GroupMask[0].Mask;
                for(u32 bit = 0; bit < 64; ++bit) {
                    if(((mask >> bit) & 1u) != 0) { cpus.push_back(bit); }
                }
                if(!cpus.empty()) { cores.push_back(std::move(cpus)); }
            }
        }
#else
        std::map<std::pair<i64, i64>, std::vector<u32>> by_core;
        for(u32 cpu = 0; cpu < logical_core_count(); ++cpu) {
            const std::string base = fmt::format("/sys/devices/system/cpu/cpu{}/topology/", cpu);
            std::ifstream core_file{base + "core_id"};
            std::ifstream package_file{base + "physical_package_id"};
            i64 core = -1;
            i64 package = -1;
            if(!(core_file >> core) || !(package_file >> package)) {
                by_core.clear();
                break;
            }
            by_core[{package, core}].push_back(cpu);
        }
        for(auto& [key, cpus] : by_core) { cores.push_back(std::move(cpus)); }
#endif
        if(cores.empty()) {
            for(u32 cpu = 0; cpu < logical_core_count(); ++cpu) { cores.push_back({cpu}); }
        }
        std::ranges::sort(cores, {}, [](const std::vector<u32>& cpus) { return cpus.front(); });
        return cores;
    }

    auto executable_path() -> std::filesystem::path {
#if defined(_WIN32)
        std::wstring buffer(MAX_PATH, L'\0');
        while(true) {
            const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), s_cast<DWORD>(buffer.size()));
            if(length == 0) { return {}; }
            if(length < buffer.size()) {
                buffer.resize(length);
                return std::filesystem::path{buffer};
            }
            buffer.resize(buffer.size() * 2);
        }
#else
        std::error_code error;
        return std::filesystem::read_symlink("/proc/self/exe", error);
#endif
    }

#if defined(_WIN32)
    namespace {
        // Quotes one argument the way CommandLineToArgvW and the C runtime split them.
        auto quote_argument(const std::wstring& argument) -> std::wstring {
            if(!argument.empty() && argument.find_first_of(L" \t\n\v\"") == std::wstring::npos) { return argument; }
            std::wstring out = L"\"";
            usize backslashes = 0;
            for(const wchar_t c : argument) {
                if(c == L'\\') {
                    ++backslashes;
                    continue;
                }
                if(c == L'"') {
                    out.append(backslashes * 2 + 1, L'\\');
                } else {
                    out.append(backslashes, L'\\');
                }
                backslashes = 0;
                out += c;
            }
            out.append(backslashes * 2, L'\\');
            out += L'"';
            return out;
        }

        // Every child is put in this job, which kills them when the last handle (this process) goes away.
        auto child_job() -> HANDLE {
            static const HANDLE job = [] {
                HANDLE created = CreateJobObjectW(nullptr, nullptr);
                if(created != nullptr) {
                    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
                    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                    SetInformationJobObject(created, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
                }
                return created;
            }();
            return job;
        }
    }

    struct ChildProcess::Impl {
        HANDLE process = nullptr;
        HANDLE input = nullptr;   // our end of the child's stdin
        HANDLE output = nullptr;  // our end of the child's stdout
        std::string buffer;
    };

    auto ChildProcess::spawn(const std::filesystem::path& executable, std::span<const std::string> arguments) -> std::expected<std::unique_ptr<ChildProcess>, std::string> {
        SECURITY_ATTRIBUTES inherit = {.nLength = sizeof(SECURITY_ATTRIBUTES), .lpSecurityDescriptor = nullptr, .bInheritHandle = TRUE};
        HANDLE stdin_read = nullptr;
        HANDLE stdin_write = nullptr;
        HANDLE stdout_read = nullptr;
        HANDLE stdout_write = nullptr;
        if(CreatePipe(&stdin_read, &stdin_write, &inherit, 0) == FALSE) { return std::unexpected{fmt::format("CreatePipe failed (error {})", GetLastError())}; }
        if(CreatePipe(&stdout_read, &stdout_write, &inherit, 0) == FALSE) {
            CloseHandle(stdin_read);
            CloseHandle(stdin_write);
            return std::unexpected{fmt::format("CreatePipe failed (error {})", GetLastError())};
        }
        // Our ends must not be inherited, or the child (and later children) would keep its own pipes open.
        SetHandleInformation(stdin_write, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(stdout_read, HANDLE_FLAG_INHERIT, 0);

        std::wstring command_line = quote_argument(executable.wstring());
        for(const auto& argument : arguments) { command_line += L" " + quote_argument(utf8_to_path(argument).wstring()); }

        STARTUPINFOW startup = {};
        startup.cb = sizeof(startup);
        startup.dwFlags = STARTF_USESTDHANDLES;
        startup.hStdInput = stdin_read;
        startup.hStdOutput = stdout_write;
        startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
        PROCESS_INFORMATION info = {};
        const BOOL created = CreateProcessW(executable.wstring().c_str(), command_line.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED, nullptr, nullptr, &startup, &info);
        const DWORD error = GetLastError();
        CloseHandle(stdin_read);
        CloseHandle(stdout_write);
        if(created == FALSE) {
            CloseHandle(stdin_write);
            CloseHandle(stdout_read);
            return std::unexpected{fmt::format("CreateProcess failed (error {})", error)};
        }
        if(HANDLE job = child_job(); job != nullptr) { AssignProcessToJobObject(job, info.hProcess); }
        ResumeThread(info.hThread);
        CloseHandle(info.hThread);

        auto child = std::make_unique<ChildProcess>();
        child->impl->process = info.hProcess;
        child->impl->input = stdin_write;
        child->impl->output = stdout_read;
        return child;
    }

    ChildProcess::ChildProcess() :
        impl{std::make_unique<Impl>()} {}

    ChildProcess::~ChildProcess() {
        close_input();
        if(impl->output != nullptr) { CloseHandle(impl->output); }
        if(impl->process != nullptr) {
            WaitForSingleObject(impl->process, INFINITE);
            CloseHandle(impl->process);
        }
    }

    auto ChildProcess::write_line(std::string_view text) -> bool {
        if(impl->input == nullptr) { return false; }
        std::string data{text};
        data += '\n';
        usize done = 0;
        while(done < data.size()) {
            DWORD written = 0;
            if(WriteFile(impl->input, data.data() + done, s_cast<DWORD>(data.size() - done), &written, nullptr) == FALSE) { return false; }
            done += written;
        }
        return true;
    }

    auto ChildProcess::read_line(std::string& line) -> bool {
        while(true) {
            if(const auto end = impl->buffer.find('\n'); end != std::string::npos) {
                line.assign(impl->buffer, 0, end);
                impl->buffer.erase(0, end + 1);
                if(!line.empty() && line.back() == '\r') { line.pop_back(); }
                return true;
            }
            std::array<char, 4096> chunk = {};
            DWORD read = 0;
            if(ReadFile(impl->output, chunk.data(), s_cast<DWORD>(chunk.size()), &read, nullptr) == FALSE || read == 0) { return false; }
            impl->buffer.append(chunk.data(), read);
        }
    }

    void ChildProcess::close_input() {
        if(impl->input != nullptr) {
            CloseHandle(impl->input);
            impl->input = nullptr;
        }
    }

    void ChildProcess::kill() {
        if(impl->process != nullptr) { TerminateProcess(impl->process, 1); }
    }

    auto ChildProcess::wait() -> i32 {
        if(impl->process == nullptr) { return -1; }
        WaitForSingleObject(impl->process, INFINITE);
        DWORD code = 0;
        GetExitCodeProcess(impl->process, &code);
        return s_cast<i32>(code);
    }

    auto isolate_protocol_stdout() -> ProtocolOutput {
        std::fflush(stdout);
        ProtocolOutput out;
        out.fd = _dup(_fileno(stdout));
        if(out.fd >= 0) { _setmode(out.fd, _O_BINARY); }
        _dup2(_fileno(stderr), _fileno(stdout));
        SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE));
        return out;
    }

    void ProtocolOutput::write_line(std::string_view text) const {
        std::string data{text};
        data += '\n';
        usize done = 0;
        while(done < data.size()) {
            const int written = _write(fd, data.data() + done, s_cast<unsigned>(data.size() - done));
            if(written <= 0) { return; }
            done += s_cast<usize>(written);
        }
    }
#else
    struct ChildProcess::Impl {
        pid_t pid = -1;
        int input = -1;
        int output = -1;
        std::string buffer;
        bool waited = false;
        i32 code = -1;
    };

    auto ChildProcess::spawn(const std::filesystem::path& executable, std::span<const std::string> arguments) -> std::expected<std::unique_ptr<ChildProcess>, std::string> {
        // A worker that dies while we write to it must not kill us with SIGPIPE.
        signal(SIGPIPE, SIG_IGN);
        int to_child[2] = {-1, -1};
        int from_child[2] = {-1, -1};
        if(pipe2(to_child, O_CLOEXEC) != 0) { return std::unexpected{std::string{"pipe failed"}}; }
        if(pipe2(from_child, O_CLOEXEC) != 0) {
            close(to_child[0]);
            close(to_child[1]);
            return std::unexpected{std::string{"pipe failed"}};
        }
        std::vector<std::string> args;
        args.push_back(executable.string());
        args.insert(args.end(), arguments.begin(), arguments.end());
        std::vector<char*> argv;
        for(auto& argument : args) { argv.push_back(argument.data()); }
        argv.push_back(nullptr);

        const pid_t parent = getpid();
        const pid_t pid = fork();
        if(pid < 0) {
            for(const int fd : {to_child[0], to_child[1], from_child[0], from_child[1]}) { close(fd); }
            return std::unexpected{std::string{"fork failed"}};
        }
        if(pid == 0) {
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            if(getppid() != parent) { _exit(127); }
            dup2(to_child[0], 0);
            dup2(from_child[1], 1);
            execv(argv[0], argv.data());
            _exit(127);
        }
        close(to_child[0]);
        close(from_child[1]);
        auto child = std::make_unique<ChildProcess>();
        child->impl->pid = pid;
        child->impl->input = to_child[1];
        child->impl->output = from_child[0];
        return child;
    }

    ChildProcess::ChildProcess() :
        impl{std::make_unique<Impl>()} {}

    ChildProcess::~ChildProcess() {
        close_input();
        if(impl->output >= 0) { close(impl->output); }
        if(impl->pid > 0) { wait(); }
    }

    auto ChildProcess::write_line(std::string_view text) -> bool {
        if(impl->input < 0) { return false; }
        std::string data{text};
        data += '\n';
        usize done = 0;
        while(done < data.size()) {
            const ssize_t written = ::write(impl->input, data.data() + done, data.size() - done);
            if(written <= 0) { return false; }
            done += s_cast<usize>(written);
        }
        return true;
    }

    auto ChildProcess::read_line(std::string& line) -> bool {
        while(true) {
            if(const auto end = impl->buffer.find('\n'); end != std::string::npos) {
                line.assign(impl->buffer, 0, end);
                impl->buffer.erase(0, end + 1);
                return true;
            }
            std::array<char, 4096> chunk = {};
            const ssize_t got = ::read(impl->output, chunk.data(), chunk.size());
            if(got <= 0) { return false; }
            impl->buffer.append(chunk.data(), s_cast<usize>(got));
        }
    }

    void ChildProcess::close_input() {
        if(impl->input >= 0) {
            close(impl->input);
            impl->input = -1;
        }
    }

    void ChildProcess::kill() {
        if(impl->pid > 0 && !impl->waited) { ::kill(impl->pid, SIGKILL); }
    }

    auto ChildProcess::wait() -> i32 {
        if(impl->pid <= 0) { return -1; }
        if(!impl->waited) {
            int status = 0;
            waitpid(impl->pid, &status, 0);
            impl->waited = true;
            impl->code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        }
        return impl->code;
    }

    auto isolate_protocol_stdout() -> ProtocolOutput {
        std::fflush(stdout);
        ProtocolOutput out;
        out.fd = dup(1);
        dup2(2, 1);
        return out;
    }

    void ProtocolOutput::write_line(std::string_view text) const {
        std::string data{text};
        data += '\n';
        usize done = 0;
        while(done < data.size()) {
            const ssize_t written = ::write(fd, data.data() + done, data.size() - done);
            if(written <= 0) { return; }
            done += s_cast<usize>(written);
        }
    }
#endif

    namespace {
        std::atomic<bool> interrupt_flag{false};
#if defined(_WIN32)
        DWORD saved_console_mode = 0;
        bool console_mode_saved = false;

        auto WINAPI on_console_control(DWORD type) -> BOOL {
            if(type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) {
                interrupt_flag = true;
                return TRUE;
            }
            return FALSE;
        }
#else
        void on_sigint(int /*signal*/) { interrupt_flag = true; }
#endif
    }

    auto stdout_is_terminal() -> bool {
#if defined(_WIN32)
        DWORD mode = 0;
        return GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &mode) != FALSE;
#else
        return isatty(1) != 0;
#endif
    }

    auto enable_vt() -> bool {
#if defined(_WIN32)
        const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode = 0;
        if(GetConsoleMode(out, &mode) == FALSE) { return false; }
        if(!console_mode_saved) {
            saved_console_mode = mode;
            console_mode_saved = true;
        }
        return SetConsoleMode(out, mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != FALSE;
#else
        return isatty(1) != 0;
#endif
    }

    void restore_terminal_mode() {
#if defined(_WIN32)
        if(console_mode_saved) { SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), saved_console_mode); }
#endif
    }

    auto terminal_size() -> TerminalSize {
        TerminalSize size;
#if defined(_WIN32)
        CONSOLE_SCREEN_BUFFER_INFO info = {};
        if(GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info) != FALSE) {
            size.columns = s_cast<u32>(std::max(1, info.srWindow.Right - info.srWindow.Left + 1));
            size.rows = s_cast<u32>(std::max(1, info.srWindow.Bottom - info.srWindow.Top + 1));
        }
#else
        winsize ws = {};
        if(ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
            size.columns = ws.ws_col;
            size.rows = ws.ws_row;
        }
#endif
        return size;
    }

    void install_interrupt_flag() {
#if defined(_WIN32)
        SetConsoleCtrlHandler(on_console_control, TRUE);
#else
        struct sigaction action = {};
        action.sa_handler = on_sigint;
        sigemptyset(&action.sa_mask);
        sigaction(SIGINT, &action, nullptr);
#endif
    }

    auto interrupted() -> bool { return interrupt_flag.load(); }
}
