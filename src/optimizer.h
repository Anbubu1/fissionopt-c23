#pragma once

#include "evaluation.h"
#include "settings.h"

struct Opt;
typedef struct Opt Opt;

typedef struct {
    const Sample *best;
    const double *loss_history;
    size_t loss_history_count;
    size_t loss_history_next;
    uint64_t seed;
    uint64_t total_steps;
    uint64_t total_evaluations;
    int episode;
    int stage;
    int iteration;
    Heuristic heuristic;
    bool power_mode;
    double efficiency_floor;
    bool neural_net_enabled;
    bool gpu_enabled;
    bool accessibility_profile_enabled;
    double sa_temperature;
    uint64_t sa_stagnation;
    uint64_t sa_window_steps;
    uint64_t sa_window_accepted;
    CoolerAccessibilityStats accessibility;
} OptStatus;

[[nodiscard]] int opt_init(Opt **out, const Settings *settings, uint64_t seed);
[[nodiscard]] int opt_init_heuristic(Opt **out, const Settings *settings,
    uint64_t seed, Heuristic heuristic);
[[nodiscard]] int opt_init_heuristic_with_gpu(Opt **out,
    const Settings *settings, uint64_t seed, Heuristic heuristic, bool use_gpu,
    char *gpu_error, size_t gpu_error_size);
[[nodiscard]] int opt_enable_gpu(Opt *opt, char *error, size_t error_size);
/* Switch a pre-overhaul efficiency run to power while preserving its current best efficiency. */
[[nodiscard]] int opt_switch_to_power(Opt *opt, Settings *settings);
void opt_destroy(Opt *opt);
[[nodiscard]] int opt_step(Opt *opt, double *loss_out);
/* The returned sample and history remain owned by Opt and are valid until it changes or is destroyed. */
OptStatus opt_get_status(const Opt *opt);
const char *heuristic_name(Heuristic heuristic);
