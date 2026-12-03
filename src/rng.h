#pragma once

#include "fission_types.h"

void pcg32_seed(Pcg32 *rng, uint64_t seed, uint64_t sequence);
uint32_t pcg32_next(Pcg32 *rng);
uint32_t pcg32_bounded(Pcg32 *rng, uint32_t bound);
double pcg32_unit(Pcg32 *rng);
