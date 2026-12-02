#pragma once

#include <signal.h>
#include <stdbool.h>
#include <stdint.h>

#include "fission.h"

typedef struct {
    Heuristic heuristic;
    uint64_t seed;
    bool use_gpu;
    double timeout_seconds;
    double oom_mib;
} UiRunOptions;

typedef struct {
    const char *state_path;
    const char *json_path;
    volatile sig_atomic_t *stop_signal;
} UiEnv;

typedef struct {
    bool have_run;
    bool checkpoint_saved;
    const char *stop_reason;
    int status;
} UiResult;

extern const char *const preview_codes[TILE_AIR + 1];
extern const char *const preview_names[TILE_AIR + 1];
extern const unsigned char preview_rgb[TILE_AIR + 1][3];
double monotonic_seconds(void);
double current_rss_mib(void);

bool ui_terminal_ok(void);

int ui_preferences_load(Algorithm algorithm, Settings *settings, UiRunOptions *options,
    char *error, size_t error_size);

int ui_run(Settings *run_settings, Opt *opt, bool opt_loaded, UiRunOptions *options,
    const UiEnv *env, UiResult *result);
