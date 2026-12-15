// the self-test of the crash hunt chain: the same filter pattern of the
// server main.cpp, a deliberate AV, then the dump for dumpinfo.exe. CPU only.

#include <windows.h>
#include <dbghelp.h>
#include <cstdio>
#include <cstring>
#include <exception>

static void crash_write_dump(const EXCEPTION_POINTERS * info) {
    CHAR path[96];
    std::snprintf(path, sizeof(path), "D:\\Temp\\opencode\\dumps\\test-crash.dmp");
    HANDLE f = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        MINIDUMP_EXCEPTION_INFORMATION mei;
        std::memset(&mei, 0, sizeof(mei));
        if (info != nullptr) {
            mei.ThreadId         = GetCurrentThreadId();
            mei.ExceptionPointers = const_cast<PEXCEPTION_POINTERS>(info);
            mei.ClientPointers    = FALSE;
        }
        MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f,
                (MINIDUMP_TYPE) (MiniDumpWithThreadInfo | MiniDumpWithUnloadedModules),
                info != nullptr ? &mei : nullptr, nullptr, nullptr);
        CloseHandle(f);
    }
}

static LONG WINAPI crash_filter(EXCEPTION_POINTERS * info) {
    std::printf("filter: unhandled exception 0x%08x at %p\n",
                info->ExceptionRecord->ExceptionCode, info->ExceptionRecord->ExceptionAddress);
    crash_write_dump(info);
    return EXCEPTION_CONTINUE_SEARCH;
}

static int deep_a(int n) {
    if (n == 0) {
        // the deliberate AV: a null write, the same family as the real crash
        volatile int * p = nullptr;
        *p = 42;
        return 0;
    }
    return deep_a(n - 1) + 1;
}

int main() {
    SetUnhandledExceptionFilter(crash_filter);
    std::set_terminate([]() { crash_write_dump(nullptr); std::abort(); });
    std::printf("crashing on purpose (depth 5)...\n");
    deep_a(5);
    std::printf("NOT REACHED\n");
    return 1;
}
