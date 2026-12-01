#pragma once

#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <conio.h>
#include <direct.h>
#include <io.h>
#include <process.h>
#include <psapi.h>

#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#endif

#define strcasecmp _stricmp
#define strdup _strdup

typedef HMODULE FissionLibrary;
typedef FARPROC FissionSymbol;

static inline uint64_t fission_monotonic_ns(void) {
    LARGE_INTEGER counter, frequency;
    if (!QueryPerformanceFrequency(&frequency) ||
        !QueryPerformanceCounter(&counter) || frequency.QuadPart <= 0)
        return 0U;
    return (uint64_t)((long double)counter.QuadPart * 1000000000.0L /
        (long double)frequency.QuadPart);
}

static inline double fission_current_rss_mib(void) {
    PROCESS_MEMORY_COUNTERS_EX counters;
    memset(&counters, 0, sizeof(counters));
    counters.cb = (DWORD)sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(),
            (PROCESS_MEMORY_COUNTERS *)&counters, (DWORD)sizeof(counters)))
        return 0.0;
    return (double)counters.WorkingSetSize / (1024.0 * 1024.0);
}

static inline int fission_fsync(FILE *stream) {
    return _commit(_fileno(stream));
}

static inline int fission_mkdir(const char *path) {
    return _mkdir(path);
}

static inline int fission_unlink(const char *path) {
    return _unlink(path);
}

static inline long fission_process_id(void) {
    return (long)_getpid();
}

static inline int fission_replace_file(const char *source, const char *destination) {
    if (MoveFileExA(source, destination,
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        return 0;
    errno = EACCES;
    return -1;
}

static inline int fission_isatty(int fd) {
    return _isatty(fd);
}

static inline int fission_write(int fd, const void *data, size_t size) {
    const HANDLE handle = (HANDLE)_get_osfhandle(fd);
    if (handle == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    if (size > 32768U) {
        const unsigned char *bytes = (const unsigned char *)data;
        size = 32768U;
        while (size > 1U && (bytes[size] & 0xC0U) == 0x80U) --size;
    }
    DWORD written = 0;
    if (!WriteFile(handle, data, (DWORD)size, &written, nullptr)) {
        errno = EIO;
        return -1;
    }
    return (int)written;
}

#define fission_library_open(name) LoadLibraryA(name)
#define fission_library_symbol(library, name) GetProcAddress((library), (name))
#define fission_library_close(library) FreeLibrary(library)

#else
#include <dlfcn.h>
#include <strings.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef void *FissionLibrary;
typedef void *FissionSymbol;

static inline uint64_t fission_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) return 0U;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static inline double fission_current_rss_mib(void) {
    FILE *stream = fopen("/proc/self/statm", "r");
    if (stream) {
        unsigned long total_pages = 0UL, resident_pages = 0UL;
        const int got = fscanf(stream, "%lu %lu", &total_pages, &resident_pages);
        (void)fclose(stream);
        (void)total_pages;
        if (got == 2) {
            const long page_size = sysconf(_SC_PAGESIZE);
            if (page_size > 0)
                return ((double)resident_pages * (double)page_size) /
                    (1024.0 * 1024.0);
        }
    }
    struct rusage usage;
    if (!getrusage(RUSAGE_SELF, &usage)) return (double)usage.ru_maxrss / 1024.0;
    return 0.0;
}

static inline int fission_fsync(FILE *stream) {
    return fsync(fileno(stream));
}

static inline int fission_mkdir(const char *path) {
    return mkdir(path, 0700);
}

static inline int fission_unlink(const char *path) {
    return unlink(path);
}

static inline long fission_process_id(void) {
    return (long)getpid();
}

static inline int fission_replace_file(const char *source, const char *destination) {
    return rename(source, destination);
}

static inline int fission_isatty(int fd) {
    return isatty(fd);
}

static inline int fission_write(int fd, const void *data, size_t size) {
    if (size > (size_t)INT_MAX) size = (size_t)INT_MAX;
    const ssize_t written = write(fd, data, size);
    return written > (ssize_t)INT_MAX ? INT_MAX : (int)written;
}

#define fission_library_open(name) dlopen((name), RTLD_NOW | RTLD_LOCAL)
#define fission_library_symbol(library, name) dlsym((library), (name))
#define fission_library_close(library) dlclose(library)
#endif
