#include "runtime.h"

#include "platform.h"

double runtime_monotonic_seconds(void) {
    return (double)fission_monotonic_ns() / 1e9;
}

double runtime_current_rss_mib(void) {
    return fission_current_rss_mib();
}
