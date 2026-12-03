#pragma once

#include "evaluator.h"

struct GpuBackend;

typedef struct {
    int *states;
    int *accessible;
    int *invalid_flags;
    double *metrics;
    size_t total_capacity;
    size_t batch_capacity;
} GpuHostBuffers;

struct Evaluator {
    int size_x;
    int size_y;
    int size_z;
    size_t volume;
    struct GpuBackend *gpu;
    GpuHostBuffers gpu_host;
    int *mults;
    int *rules;
    unsigned char *is_active;
    unsigned char *is_moderator_in_line;
    unsigned char *visited;
    unsigned char *is_accessible;
    uint8_t *tiles;
    size_t *boundary;
    size_t boundary_count;
    size_t *stack;
    uint8_t *neighbor_masks;
    bool accessibility_profile_enabled;
    CoolerAccessibilityStats accessibility_stats;
    const int *state;
    const Settings *settings;
    void *overhaul;
};

[[nodiscard]] int evaluator_gpu_run_batch(Evaluator *evaluator,
    const int *states, const int *accessible, size_t count,
    double *metrics, int *invalid_flags, char *error, size_t error_size);
[[nodiscard]] int overhaul_evaluate(Evaluator *evaluator,
    const int *state, Evaluation *result);
void overhaul_destroy(Evaluator *evaluator);
