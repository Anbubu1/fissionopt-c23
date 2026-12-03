#pragma once

/* Process-wide services shared by the CLI and terminal UI. */
double runtime_monotonic_seconds(void);
double runtime_current_rss_mib(void);
