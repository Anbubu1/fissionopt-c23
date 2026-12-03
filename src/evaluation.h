#pragma once

#include "fission_types.h"
#include "settings.h"

size_t state_index(const Settings *settings, int x, int y, int z);
void evaluation_init(Evaluation *evaluation);
void evaluation_destroy(Evaluation *evaluation);
[[nodiscard]] int sample_init(Sample *sample, const Settings *settings);
void sample_destroy(Sample *sample);
[[nodiscard]] int sample_copy(Sample *destination, const Sample *source,
    const Settings *settings);
