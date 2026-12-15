// dumpinfo: a minimal minidump reader for the llama-server crash hunt.
// Prints the exception record, the module list and the stack of the faulting
// thread, resolving the symbols from the PDBs next to the images (the build
// tree). The structures follow the minidump spec (the on-disk layouts).
//
// usage: dumpinfo.exe <file.dmp>

#include <windows.h>
#include <dbghelp.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

#pragma pack(push, 4)

struct md_location { UINT32 data_size; UINT32 rva; };
struct md_directory { UINT32 stream_type; md_location location; };
struct md_header {
    UINT32 signature;
    UINT32 version;
    UINT32 number_of_streams;
    UINT32 stream_directory_rva;
    UINT32 checksum;
    UINT32 reserved;
    UINT64 time_date_stamp;
    UINT64 flags;
};
struct md_memory_descriptor { UINT64 start; UINT32 data_size; UINT32 rva; }; // the 32-bit rva list
struct md_memory64_descriptor { UINT64 start; UINT64 data_size; UINT64 rva; };
struct md_memory_list { UINT32 count; UINT32 pad; md_memory_descriptor blocks[1]; };
struct md_memory64_list { UINT64 count; UINT64 base_rva; md_memory64_descriptor blocks[1]; };
struct md_thread {
    UINT32 thread_id;
    UINT32 suspend_count;
    UINT32 priority_class;
    UINT32 priority;
    md_memory_descriptor teb;
    md_memory_descriptor stack;
    md_location context;
};
struct md_thread_list { UINT32 count; md_thread threads[1]; };
struct md_exception {
    UINT32 code;
    UINT32 flags;
    UINT64 record;
    UINT64 address;
    UINT32 number_parameters;
    UINT32 unused_alignment;
    UINT64 information[15];
};
struct md_exception_stream {
    UINT32 thread_id;
    UINT32 alignment;
    md_exception exception;
    UINT64 thread_id64;
};
struct md_module {
    UINT64 base;
    UINT32 size;
    UINT32 checksum;
    UINT32 timestamp;
    UINT32 name_rva; // the MINIDUMP_STRING rva
    UINT8  version_info[52]; // VS_FIXEDFILEINFO
    md_location cv_record;
    md_location misc_record;
    UINT64 reserved0;
    UINT64 reserved1;
};
struct md_module_list { UINT32 count; md_module modules[1]; };

#pragma pack(pop)

namespace {

std::vector<char> g_file; // the whole dump in memory

struct region { UINT64 start; UINT64 size; UINT64 file_off; };
std::vector<region> g_regions;

bool region_read(void * buf, UINT64 base, DWORD size, DWORD * read) {
    *read = 0;
    for (const region & r : g_regions) {
        if (base >= r.start && (UINT64) size <= r.start + r.size - base) {
            std::memcpy(buf, g_file.data() + r.file_off + (size_t) (base - r.start), size);
            *read = size;
            return true;
        }
    }
    return false;
}

BOOL WINAPI read_callback(HANDLE, DWORD64 base, LPVOID lpBuffer, DWORD nSize,
                          LPDWORD lpNumberOfBytesRead) {
    DWORD read = 0;
    const bool ok = region_read(lpBuffer, base, nSize, &read);
    *lpNumberOfBytesRead = read;
    return ok ? TRUE : FALSE;
}

DWORD64 module_base_callback(HANDLE, DWORD64 address) {
    return SymGetModuleBase64(GetCurrentProcess(), address);
}

std::string wide_to_utf8(const WCHAR * w, UINT32 bytes) {
    if (bytes == 0 || w == nullptr) {
        return {};
    }
    const int n = (int) (bytes / sizeof(WCHAR));
    std::string s((size_t) n * 4, '\0');
    const int got = WideCharToMultiByte(CP_UTF8, 0, w, n, s.data(), (int) s.size(), nullptr, nullptr);
    if (got <= 0) {
        return {};
    }
    s.resize((size_t) got);
    return s;
}

// the module name string at the rva (the MINIDUMP_STRING: the byte length +
// the UTF-16 chars inline)
std::string module_name_at(UINT32 name_rva) {
    if (name_rva == 0 || name_rva + 4 > g_file.size()) {
        return {};
    }
    UINT32 len = 0;
    std::memcpy(&len, g_file.data() + name_rva, 4);
    if (len == 0 || len > 8192 || name_rva + 4 + len > g_file.size()) {
        return {};
    }
    return wide_to_utf8((const WCHAR *) (g_file.data() + name_rva + 4), len);
}

struct module_info { UINT64 base; UINT64 size; std::string name; };
std::vector<module_info> g_modules;

const module_info * find_module(UINT64 addr) {
    for (const module_info & m : g_modules) {
        if (addr >= m.base && addr < m.base + m.size) {
            return &m;
        }
    }
    return nullptr;
}

void print_pc(DWORD64 pc) {
    const module_info * m = find_module(pc);
    if (m != nullptr) {
        std::printf("%-40s + 0x%llx  ", m->name.c_str(), (unsigned long long) (pc - m->base));
    } else {
        std::printf("(no module)                              ");
    }
    char sym_buf[sizeof(SYMBOL_INFO) + 1024];
    auto * s = (SYMBOL_INFO *) sym_buf;
    std::memset(s, 0, sizeof(sym_buf));
    s->SizeOfStruct = sizeof(SYMBOL_INFO);
    DWORD64 disp = 0;
    if (SymFromAddr(GetCurrentProcess(), pc, &disp, s)) {
        std::printf("%s+0x%llx", s->Name, (unsigned long long) disp);
        IMAGEHLP_LINE64 ln;
        std::memset(&ln, 0, sizeof(ln));
        ln.SizeOfStruct = sizeof(ln);
        DWORD line = 0;
        DWORD line_off = 0;
        if (SymGetLineFromAddr64(GetCurrentProcess(), pc, &line_off, &ln)) {
            const char * base = std::strrchr(ln.FileName, '\\');
            std::printf("  %s:%u", base ? base + 1 : ln.FileName, line);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: dumpinfo.exe <file.dmp>\n");
        return 2;
    }
    FILE * f = std::fopen(argv[1], "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    std::fseek(f, 0, SEEK_END);
    const long fsize = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    g_file.resize((size_t) fsize);
    if (std::fread(g_file.data(), 1, (size_t) fsize, f) != (size_t) fsize) {
        std::fprintf(stderr, "short read\n");
        return 2;
    }
    std::fclose(f);
    if (fsize < (long) sizeof(md_header)) {
        std::fprintf(stderr, "file too small\n");
        return 2;
    }
    md_header hdr;
    std::memcpy(&hdr, g_file.data(), sizeof(hdr));
    if (hdr.signature != 0x504d444d /* 'MDMP' little endian */) {
        std::fprintf(stderr, "not a minidump (sig %08x)\n", hdr.signature);
        return 2;
    }
    std::printf("minidump v%u, %u streams, %lld bytes\n", hdr.version,
                hdr.number_of_streams, (long long) fsize);

    const md_directory * dir = (const md_directory *) (g_file.data() + hdr.stream_directory_rva);
    const md_exception_stream * exc = nullptr;
    const md_thread_list * threads = nullptr;
    const md_module_list * modules = nullptr;
    for (UINT32 i = 0; i < hdr.number_of_streams; ++i) {
        const UINT32 t = dir[i].stream_type;
        const UINT64 rva = dir[i].location.rva;
        const UINT32 sz = dir[i].location.data_size;
        if (rva + sz > (UINT64) fsize) {
            continue;
        }
        const char * p = (const char *) (g_file.data() + rva);
        if (t == 6 && sz >= sizeof(md_exception_stream)) {
            exc = (const md_exception_stream *) p;
        } else if (t == 3 && sz >= sizeof(md_thread_list)) {
            threads = (const md_thread_list *) p;
        } else if (t == 4 && sz >= sizeof(md_module_list)) {
            modules = (const md_module_list *) p;
        } else if (t == 9 && sz >= sizeof(md_memory64_list)) {
            const auto * m64 = (const md_memory64_list *) p;
            for (UINT64 b = 0; b < m64->count; ++b) {
                const md_memory64_descriptor & d = m64->blocks[b];
                if (d.rva + d.data_size <= (UINT64) fsize) {
                    g_regions.push_back({d.start, d.data_size, d.rva});
                }
            }
        } else if (t == 5 && sz >= sizeof(md_memory_list)) {
            const auto * ml = (const md_memory_list *) p;
            for (UINT32 b = 0; b < ml->count; ++b) {
                const md_memory_descriptor & d = ml->blocks[b];
                if (d.rva + d.data_size <= (UINT64) fsize) {
                    g_regions.push_back({d.start, d.data_size, d.rva});
                }
            }
        }
    }
    std::printf("memory regions: %zu\n", g_regions.size());

    if (modules != nullptr) {
        std::printf("\nmodules (%u):\n", modules->count);
        for (UINT32 i = 0; i < modules->count; ++i) {
            const md_module & m = modules->modules[i];
            module_info info;
            info.base = m.base;
            info.size = m.size;
            info.name = module_name_at(m.name_rva);
            g_modules.push_back(info);
            std::printf("  %012llx +%08llx  %s\n", (unsigned long long) m.base,
                        (unsigned long long) m.size, info.name.c_str());
        }
    }

    if (exc == nullptr) {
        std::fprintf(stderr, "\nno exception stream\n");
        return 1;
    }
    const md_exception & e = exc->exception;
    std::printf("\nEXCEPTION code=0x%08x flags=0x%08x address=0x%012llx thread=%u params=%u\n",
                e.code, e.flags, (unsigned long long) e.address, exc->thread_id,
                e.number_parameters);
    for (UINT32 i = 0; i < e.number_parameters && i < 15; ++i) {
        std::printf("  param[%u] = 0x%016llx\n", i, (unsigned long long) e.information[i]);
    }
    const module_info * fm = find_module(e.address);
    if (fm != nullptr) {
        std::printf("faulting module: %s + 0x%llx\n", fm->name.c_str(),
                    (unsigned long long) (e.address - fm->base));
    } else {
        std::printf("faulting address not in any module\n");
    }

    if (!SymInitialize(GetCurrentProcess(), nullptr, FALSE)) {
        std::fprintf(stderr, "SymInitialize failed (%u)\n", GetLastError());
    }
    for (const module_info & m : g_modules) {
        if (!m.name.empty()) {
            const DWORD sz = m.size > 0x7fffffff ? 0x7fffffff : (DWORD) m.size;
            SymLoadModuleEx(GetCurrentProcess(), nullptr, m.name.c_str(), nullptr,
                            (DWORD64) m.base, sz, nullptr, 0);
        }
    }

    {
        unsigned char ib[32] = {};
        DWORD read = 0;
        if (region_read(ib, e.address, 32, &read) && read > 0) {
            std::printf("bytes at the fault address:");
            for (DWORD i = 0; i < read; ++i) {
                std::printf(" %02x", ib[i]);
            }
            std::printf("\n");
        }
    }

    if (threads == nullptr) {
        std::fprintf(stderr, "no thread list\n");
        return 1;
    }
    const md_thread * ft = nullptr;
    for (UINT32 i = 0; i < threads->count; ++i) {
        if (threads->threads[i].thread_id == exc->thread_id) {
            ft = &threads->threads[i];
            break;
        }
    }
    if (ft == nullptr) {
        std::fprintf(stderr, "the faulting thread (%u) is not in the list\n", exc->thread_id);
        return 1;
    }
    if (ft->context.data_size < sizeof(CONTEXT) ||
            ft->context.rva + ft->context.data_size > (UINT32) fsize) {
        std::fprintf(stderr, "no usable context for the thread\n");
        return 1;
    }
    CONTEXT ctx;
    std::memset(&ctx, 0, sizeof(ctx));
    const UINT32 cpy = ft->context.data_size < (UINT32) sizeof(ctx)
                     ? ft->context.data_size : (UINT32) sizeof(ctx);
    std::memcpy(&ctx, g_file.data() + ft->context.rva, cpy);
    ctx.ContextFlags = CONTEXT_FULL;
    std::printf("\nthread %u: rip=0x%012llx rsp=0x%012llx rbp=0x%012llx\n",
                ft->thread_id, (unsigned long long) ctx.Rip, (unsigned long long) ctx.Rsp,
                (unsigned long long) ctx.Rbp);
    print_pc(ctx.Rip);
    std::printf("\nstack (innermost first):\n");

    STACKFRAME64 sf;
    std::memset(&sf, 0, sizeof(sf));
    sf.AddrStack.Offset = ctx.Rsp;
    sf.AddrStack.Mode   = AddrModeFlat;
    sf.AddrFrame.Offset = ctx.Rbp;
    sf.AddrFrame.Mode   = AddrModeFlat;
    sf.AddrPC.Offset    = ctx.Rip;
    sf.AddrPC.Mode      = AddrModeFlat;

    int depth = 0;
    while (depth < 64) {
        const BOOL ok = StackWalk64(IMAGE_FILE_MACHINE_AMD64, GetCurrentProcess(),
                                    GetCurrentThread(), &sf, &ctx, read_callback,
                                    SymFunctionTableAccess64, module_base_callback, nullptr);
        if (!ok) {
            break;
        }
        const DWORD64 pc = sf.AddrPC.Offset;
        if (pc == 0) {
            break;
        }
        std::printf("  #%02d 0x%012llx ", depth, (unsigned long long) pc);
        print_pc(pc);
        std::printf("\n");
        ++depth;
    }
    if (depth == 0) {
        std::printf("  (the walk produced no frames)\n");
    }
    return 0;
}
