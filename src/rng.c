#include "rng.h"

void pcg32_seed(Pcg32 *rng, uint64_t seed, uint64_t sequence) {
    rng->state = 0U;
    rng->inc = (sequence << 1U) | 1U;
    (void)pcg32_next(rng);
    rng->state += seed;
    (void)pcg32_next(rng);
}

uint32_t pcg32_next(Pcg32 *rng) {
    const uint64_t oldstate = rng->state;
    rng->state = oldstate * UINT64_C(6364136223846793005) + rng->inc;
    const uint32_t xorshifted = (uint32_t)(((oldstate >> 18U) ^ oldstate) >> 27U);
    const uint32_t rot = (uint32_t)(oldstate >> 59U);
    return (xorshifted >> rot) | (xorshifted << ((-(int32_t)rot) & 31));
}

uint32_t pcg32_bounded(Pcg32 *rng, uint32_t bound) {
    if (bound == 0U) return 0U;
    const uint32_t threshold = (uint32_t)(-bound) % bound;
    for (;;) {
        const uint32_t r = pcg32_next(rng);
        if (r >= threshold) return r % bound;
    }
}

double pcg32_unit(Pcg32 *rng) {
    return (double)pcg32_next(rng) / 4294967296.0;
}
