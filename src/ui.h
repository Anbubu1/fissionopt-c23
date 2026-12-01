#pragma once

#include <signal.h>
#include <stdbool.h>
#include <stdint.h>

#include "fission.h"

typedef struct {
    Heuristic heuristic;
    uint64_t seed;
    bool use_gpu;
    double timeout_seconds; /* 0 disables the limit */
    double oom_mib;         /* 0 disables the limit */
} UiRunOptions;

typedef struct {
    const char *state_path;
    const char *json_path;
    volatile sig_atomic_t *stop_signal;
} UiEnv;

typedef struct {
    bool have_run;          /* opt is live: the caller reports on it and destroys it */
    bool checkpoint_saved;  /* the UI already wrote the checkpoint for the live run */
    const char *stop_reason;
    int status;
} UiResult;

/* Shared with main.c, which owns the plain-text preview. */
extern const char *const preview_codes[TILE_AIR + 1];
extern const char *const preview_names[TILE_AIR + 1];
extern const unsigned char preview_rgb[TILE_AIR + 1][3];
double monotonic_seconds(void);
double current_rss_mib(void);

/* True when stdin and stdout are terminals that can host the UI. */
bool ui_terminal_ok(void);

/* Load and save the persistent defaults shared by all --ui invocations. */
int ui_preferences_load(Settings *settings, UiRunOptions *options, char *error, size_t error_size);

/*
 * Runs the interactive UI. `run_settings` is storage that outlives `opt`; the UI edits a
 * private copy and publishes it there when a run starts. When `opt_loaded` is true, `opt`
 * was restored from a checkpoint (it must reference `run_settings`) and the UI starts paused.
 * Returns 0 on success; a non-zero value means the terminal could not be initialised.
 */
int ui_run(Settings *run_settings, Opt *opt, bool opt_loaded, UiRunOptions *options,
    const UiEnv *env, UiResult *result);
