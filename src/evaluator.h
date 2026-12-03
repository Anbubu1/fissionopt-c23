#pragma once

#include "evaluation.h"

struct Evaluator;
typedef struct Evaluator Evaluator;

[[nodiscard]] int evaluator_create(Evaluator **out, const Settings *settings);
void evaluator_destroy(Evaluator *evaluator);
[[nodiscard]] int evaluator_run(Evaluator *evaluator, const int *state,
    Evaluation *result);
[[nodiscard]] int evaluator_run_batch(Evaluator *evaluator,
    const int *const *states, Evaluation *const *results, size_t count);

[[nodiscard]] int evaluator_gpu_init(Evaluator *evaluator,
    char *error, size_t error_size);
void evaluator_gpu_destroy(Evaluator *evaluator);
bool evaluator_gpu_enabled(const Evaluator *evaluator);
