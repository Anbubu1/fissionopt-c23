#include "fission.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

void settings_defaults(Settings *settings) {
    memset(settings, 0, sizeof(*settings));
    for (int i = 0; i < TILE_COUNT; ++i) settings->limit[i] = -1;
    settings->ensure_active_cooler_accessible = true;
    settings->ensure_heat_neutral = true;
    settings->goal = GOAL_POWER;
    settings->sym_x = true;
    settings->sym_y = true;
    settings->sym_z = true;
    settings->use_neural_net = true;
    settings->init_min_occupancy = 0.40;
    settings->init_max_occupancy = 0.80;
    settings->init_cooler_weight = 0.55;
    settings->init_cell_weight = 0.225;
    settings->init_moderator_weight = 0.225;
    settings->mga_novelty_weight = 0.20;
    settings->sa_target_acceptance = 0.28;
    settings->sa_calibration_samples = 48;
    settings->sa_acceptance_window = 256;
    settings->tabu_candidates = 8;
    settings->tabu_min_tenure = 7;
    settings->tabu_max_tenure = 19;
}

int settings_validate(const Settings *s, char *error, size_t error_size) {
#define FAIL(...) do { if (error && error_size) (void)snprintf(error, error_size, __VA_ARGS__); return -1; } while (0)
    if (s->size_x < 1 || s->size_y < 1 || s->size_z < 1) FAIL("core dimensions must all be positive integers");
    if ((size_t)s->size_x > SIZE_MAX / (size_t)s->size_y ||
        (size_t)s->size_x * (size_t)s->size_y > SIZE_MAX / (size_t)s->size_z) {
        FAIL("core dimensions overflow the addressable state size");
    }
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    if (volume > SIZE_MAX / sizeof(Coord) || volume > SIZE_MAX / sizeof(size_t) || volume > INT32_MAX) {
        FAIL("core dimensions exceed the supported allocation, block-counter, or coordinate range");
    }
    if (!isfinite(s->fuel_base_power) || s->fuel_base_power <= 0.0) FAIL("fuel_base_power must be finite and greater than zero");
    if (!isfinite(s->fuel_base_heat) || s->fuel_base_heat <= 0.0) FAIL("fuel_base_heat must be finite and greater than zero");
    if (s->goal < GOAL_POWER || s->goal > GOAL_EFFICIENCY) FAIL("goal must be power, breeder, or efficiency");
    if (!isfinite(s->init_min_occupancy) || !isfinite(s->init_max_occupancy) ||
        s->init_min_occupancy < 0.0 || s->init_max_occupancy > 1.0 ||
        s->init_min_occupancy > s->init_max_occupancy)
        FAIL("heuristics init occupancy must satisfy 0 <= init_min_occupancy <= init_max_occupancy <= 1");
    if (!isfinite(s->init_cooler_weight) || !isfinite(s->init_cell_weight) ||
        !isfinite(s->init_moderator_weight) || s->init_cooler_weight < 0.0 ||
        s->init_cell_weight < 0.0 || s->init_moderator_weight < 0.0 ||
        !isfinite(s->init_cooler_weight + s->init_cell_weight + s->init_moderator_weight) ||
        s->init_cooler_weight + s->init_cell_weight + s->init_moderator_weight <= 0.0)
        FAIL("heuristics initialization weights must be finite, non-negative, and not all zero");
    if (!isfinite(s->mga_novelty_weight) || s->mga_novelty_weight < 0.0 || s->mga_novelty_weight > 1.0)
        FAIL("heuristics mga_novelty_weight must be between zero and one");
    if (!isfinite(s->sa_target_acceptance) || s->sa_target_acceptance <= 0.0 || s->sa_target_acceptance >= 1.0)
        FAIL("heuristics sa_target_acceptance must be greater than zero and less than one");
    if (s->sa_calibration_samples < (int)FISSION_SA_OPERATORS ||
        s->sa_calibration_samples > FISSION_SA_MAX_CALIBRATION_SAMPLES)
        FAIL("heuristics sa_calibration_samples must be between %u and %d",
            FISSION_SA_OPERATORS, FISSION_SA_MAX_CALIBRATION_SAMPLES);
    if (s->sa_acceptance_window < FISSION_SA_MIN_ACCEPTANCE_WINDOW ||
        s->sa_acceptance_window > FISSION_SA_MAX_ACCEPTANCE_WINDOW)
        FAIL("heuristics sa_acceptance_window must be between %d and %d",
            FISSION_SA_MIN_ACCEPTANCE_WINDOW, FISSION_SA_MAX_ACCEPTANCE_WINDOW);
    if (s->tabu_candidates < 1 || s->tabu_candidates > FISSION_TABU_MAX_CANDIDATES)
        FAIL("heuristics tabu_candidates must be between 1 and %d", FISSION_TABU_MAX_CANDIDATES);
    if (s->tabu_min_tenure < 1 || s->tabu_max_tenure < s->tabu_min_tenure || s->tabu_max_tenure > 1024)
        FAIL("heuristics tabu tenure must satisfy 1 <= tabu_min_tenure <= tabu_max_tenure <= 1024");
    for (int i = 0; i < TILE_COUNT; ++i) {
        if (s->limit[i] < -1) FAIL("limit for tile %s must be -1 (unlimited) or non-negative", tile_name(i));
    }
    for (int i = 0; i < TILE_CELL; ++i) {
        if (!isfinite(s->cooling_rates[i]) || s->cooling_rates[i] < 0.0)
            FAIL("cooling rate for tile %s must be finite and non-negative", tile_name(i));
    }
    if (error && error_size) error[0] = '\0';
    return 0;
#undef FAIL
}

size_t state_index(const Settings *s, int x, int y, int z) {
    return ((size_t)x * (size_t)s->size_y + (size_t)y) * (size_t)s->size_z + (size_t)z;
}

void evaluation_init(Evaluation *e) {
    memset(e, 0, sizeof(*e));
}

void evaluation_destroy(Evaluation *e) {
    free(e->invalid_tiles);
    memset(e, 0, sizeof(*e));
}

static int evaluation_add_invalid(Evaluation *e, int x, int y, int z) {
    if (e->invalid_count == e->invalid_capacity) {
        size_t next = e->invalid_capacity ? e->invalid_capacity * 2U : 16U;
        if (next < e->invalid_capacity || next > SIZE_MAX / sizeof(*e->invalid_tiles)) return -1;
        Coord *p = realloc(e->invalid_tiles, next * sizeof(*p));
        if (!p) return -1;
        e->invalid_tiles = p;
        e->invalid_capacity = next;
    }
    e->invalid_tiles[e->invalid_count++] = (Coord){x, y, z};
    return 0;
}

static bool in_bounds(const Evaluator *e, int x, int y, int z) {
    return x >= 0 && y >= 0 && z >= 0 && x < e->size_x && y < e->size_y && z < e->size_z;
}

static bool is_air_or_compatible(int tile, int compatible) {
    return tile == TILE_AIR || tile == compatible;
}

int evaluator_init(Evaluator *e, const Settings *s) {
    memset(e, 0, sizeof(*e));
    const size_t nx = (size_t)s->size_x, ny = (size_t)s->size_y, nz = (size_t)s->size_z;
    if (nx > SIZE_MAX / ny || nx * ny > SIZE_MAX / nz) return -1;
    e->volume = nx * ny * nz;
    e->size_x = s->size_x;
    e->size_y = s->size_y;
    e->size_z = s->size_z;
    e->settings = s;
    e->mults = calloc(e->volume, sizeof(*e->mults));
    e->rules = calloc(e->volume, sizeof(*e->rules));
    e->is_active = calloc(e->volume, sizeof(*e->is_active));
    e->is_moderator_in_line = calloc(e->volume, sizeof(*e->is_moderator_in_line));
    e->visited = calloc(e->volume, sizeof(*e->visited));
    e->is_accessible = calloc(e->volume, sizeof(*e->is_accessible));
    e->stack = malloc(e->volume * sizeof(*e->stack));
    if (!e->mults || !e->rules || !e->is_active || !e->is_moderator_in_line ||
        !e->visited || !e->is_accessible || !e->stack) {
        evaluator_destroy(e);
        return -1;
    }
    return 0;
}

void evaluator_destroy(Evaluator *e) {
    free(e->mults);
    free(e->rules);
    free(e->is_active);
    free(e->is_moderator_in_line);
    free(e->visited);
    free(e->is_accessible);
    free(e->stack);
    memset(e, 0, sizeof(*e));
}

static int tile_safe(const Evaluator *e, int x, int y, int z) {
    if (!in_bounds(e, x, y, z)) return -1;
    return e->state[state_index(e->settings, x, y, z)];
}

static int mult_safe(const Evaluator *e, int x, int y, int z) {
    if (!in_bounds(e, x, y, z)) return 0;
    return e->mults[state_index(e->settings, x, y, z)];
}

static bool count_mult_direction(Evaluator *e, int x, int y, int z, int dx, int dy, int dz) {
    for (int n = 0; n <= FISSION_NEUTRON_REACH; ++n) {
        x += dx; y += dy; z += dz;
        const int tile = tile_safe(e, x, y, z);
        if (tile == TILE_CELL) {
            for (int i = 0; i < n; ++i) {
                x -= dx; y -= dy; z -= dz;
                e->is_moderator_in_line[state_index(e->settings, x, y, z)] = 1U;
            }
            return true;
        }
        if (tile != TILE_MODERATOR) return false;
    }
    return false;
}

static int count_mult(Evaluator *e, int x, int y, int z) {
    return 1
        + count_mult_direction(e, x, y, z, -1, 0, 0)
        + count_mult_direction(e, x, y, z,  1, 0, 0)
        + count_mult_direction(e, x, y, z, 0, -1, 0)
        + count_mult_direction(e, x, y, z, 0,  1, 0)
        + count_mult_direction(e, x, y, z, 0, 0, -1)
        + count_mult_direction(e, x, y, z, 0, 0,  1);
}

static bool is_active_safe(const Evaluator *e, int tile, int x, int y, int z) {
    if (!in_bounds(e, x, y, z)) return false;
    const size_t i = state_index(e->settings, x, y, z);
    return e->state[i] == tile && e->is_active[i] != 0U;
}

static int count_active_neighbors(const Evaluator *e, int tile, int x, int y, int z) {
    return (int)is_active_safe(e, tile, x - 1, y, z)
         + (int)is_active_safe(e, tile, x + 1, y, z)
         + (int)is_active_safe(e, tile, x, y - 1, z)
         + (int)is_active_safe(e, tile, x, y + 1, z)
         + (int)is_active_safe(e, tile, x, y, z - 1)
         + (int)is_active_safe(e, tile, x, y, z + 1);
}

static bool is_tile_safe(const Evaluator *e, int tile, int x, int y, int z) {
    return in_bounds(e, x, y, z) && e->state[state_index(e->settings, x, y, z)] == tile;
}

static int count_neighbors(const Evaluator *e, int tile, int x, int y, int z) {
    return (int)is_tile_safe(e, tile, x - 1, y, z)
         + (int)is_tile_safe(e, tile, x + 1, y, z)
         + (int)is_tile_safe(e, tile, x, y - 1, z)
         + (int)is_tile_safe(e, tile, x, y + 1, z)
         + (int)is_tile_safe(e, tile, x, y, z - 1)
         + (int)is_tile_safe(e, tile, x, y, z + 1);
}

static int count_casing_neighbors(const Evaluator *e, int x, int y, int z) {
    return (int)!in_bounds(e, x - 1, y, z)
         + (int)!in_bounds(e, x + 1, y, z)
         + (int)!in_bounds(e, x, y - 1, z)
         + (int)!in_bounds(e, x, y + 1, z)
         + (int)!in_bounds(e, x, y, z - 1)
         + (int)!in_bounds(e, x, y, z + 1);
}

/* Compute cooler accessibility once per compatible cooler type. A traversal
   visits each air/compatible-cooler component once, then marks every cooler in
   that component when it reaches the exterior. This preserves the per-cooler
   rule while avoiding one full flood fill per active cooler. */
static void compute_cooler_accessibility(Evaluator *e) {
    enum { ACTIVE_COOLER_TYPES = TILE_CELL - TILE_ACTIVE_BASE };
    static const int dx[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy[6] = {0, 0, -1, 1, 0, 0};
    static const int dz[6] = {0, 0, 0, 0, -1, 1};
    unsigned char present[ACTIVE_COOLER_TYPES] = {0U};

    memset(e->is_accessible, 0, e->volume * sizeof(*e->is_accessible));
    for (size_t i = 0U; i < e->volume; ++i) {
        const int tile = e->state[i];
        if (tile >= TILE_ACTIVE_BASE && tile < TILE_CELL)
            present[tile - TILE_ACTIVE_BASE] = 1U;
    }

    for (int type = 0; type < ACTIVE_COOLER_TYPES; ++type) {
        if (!present[type]) continue;
        const int compatible = TILE_ACTIVE_BASE + type;
        memset(e->visited, 0, e->volume * sizeof(*e->visited));

        for (size_t start = 0U; start < e->volume; ++start) {
            if (e->state[start] != compatible || e->visited[start]) continue;

            size_t head = 0U, tail = 0U;
            bool reaches_exterior = false;
            e->visited[start] = 1U;
            e->stack[tail++] = start;
            while (head < tail) {
                const size_t i = e->stack[head++];
                const int z = (int)(i % (size_t)e->size_z);
                const size_t q = i / (size_t)e->size_z;
                const int y = (int)(q % (size_t)e->size_y);
                const int x = (int)(q / (size_t)e->size_y);
                for (int d = 0; d < 6; ++d) {
                    const int nx = x + dx[d], ny = y + dy[d], nz = z + dz[d];
                    if (!in_bounds(e, nx, ny, nz)) {
                        reaches_exterior = true;
                        continue;
                    }
                    const size_t ni = state_index(e->settings, nx, ny, nz);
                    if (e->visited[ni] ||
                        !is_air_or_compatible(e->state[ni], compatible)) continue;
                    e->visited[ni] = 1U;
                    e->stack[tail++] = ni;
                }
            }

            if (reaches_exterior) {
                for (size_t i = 0U; i < tail; ++i) {
                    const size_t index = e->stack[i];
                    if (e->state[index] == compatible) e->is_accessible[index] = 1U;
                }
            }
        }
    }
}

static void evaluation_compute(const Settings *s, Evaluation *v) {
    v->heat = s->fuel_base_heat * v->heat_mult;
    v->net_heat = v->heat - v->cooling;
    v->duty_cycle = v->heat > 0.0 ? fmin(1.0, v->cooling / v->heat) : 1.0;
    v->avg_mult = v->power_mult * v->duty_cycle;
    v->power = v->power_mult * s->fuel_base_power;
    v->avg_power = v->power * v->duty_cycle;
    v->avg_breed = (double)v->breed * v->duty_cycle;
    v->efficiency = v->breed ? v->power_mult / (double)v->breed : 1.0;
}

int evaluator_run(Evaluator *e, const int *state, Evaluation *v) {
    if (!e || !state || !v) return -1;
    v->invalid_count = 0U;
    v->power_mult = 0.0;
    v->heat_mult = 0.0;
    v->cooling = 0.0;
    v->breed = 0;
    memset(e->is_active, 0, e->volume * sizeof(*e->is_active));
    memset(e->is_moderator_in_line, 0, e->volume * sizeof(*e->is_moderator_in_line));
    e->state = state;
    if (e->settings->ensure_active_cooler_accessible)
        compute_cooler_accessibility(e);

    for (int x = 0; x < e->size_x; ++x) {
        for (int y = 0; y < e->size_y; ++y) {
            for (int z = 0; z < e->size_z; ++z) {
                const size_t i = state_index(e->settings, x, y, z);
                const int tile = state[i];
                if (tile < 0 || tile > TILE_AIR) return -1;
                if (tile == TILE_CELL) {
                    const int mult = count_mult(e, x, y, z);
                    e->mults[i] = mult;
                    e->rules[i] = -1;
                    ++v->breed;
                    v->power_mult += mult;
                    v->heat_mult += (double)mult * (double)(mult + 1) / 2.0;
                } else {
                    e->mults[i] = 0;
                    if (tile < TILE_ACTIVE_BASE) {
                        e->rules[i] = tile;
                    } else if (tile < TILE_CELL) {
                        if (e->settings->ensure_active_cooler_accessible &&
                            !e->is_accessible[i]) e->rules[i] = -1;
                        else e->rules[i] = tile - TILE_ACTIVE_BASE;
                    } else {
                        e->rules[i] = -1;
                    }
                }
            }
        }
    }

    for (int x = 0; x < e->size_x; ++x) {
        for (int y = 0; y < e->size_y; ++y) {
            for (int z = 0; z < e->size_z; ++z) {
                const size_t i = state_index(e->settings, x, y, z);
                if (state[i] == TILE_MODERATOR) {
                    const int mult = mult_safe(e, x - 1, y, z) + mult_safe(e, x + 1, y, z)
                                   + mult_safe(e, x, y - 1, z) + mult_safe(e, x, y + 1, z)
                                   + mult_safe(e, x, y, z - 1) + mult_safe(e, x, y, z + 1);
                    if (mult) {
                        e->is_active[i] = 1U;
                        v->power_mult += (double)mult * (FISSION_MOD_POWER / 6.0);
                        v->heat_mult += (double)mult * (FISSION_MOD_HEAT / 6.0);
                    } else if (!e->is_moderator_in_line[i] && evaluation_add_invalid(v, x, y, z)) return -1;
                } else switch (e->rules[i]) {
                    case TILE_REDSTONE:
                        e->is_active[i] = (unsigned char)(count_neighbors(e, TILE_CELL, x, y, z) != 0); break;
                    case TILE_LAPIS:
                        e->is_active[i] = (unsigned char)(count_neighbors(e, TILE_CELL, x, y, z) && count_casing_neighbors(e, x, y, z)); break;
                    case TILE_ENDERIUM:
                        e->is_active[i] = (unsigned char)(count_casing_neighbors(e, x, y, z) == 3
                            && (x == 0 || x == e->size_x - 1)
                            && (y == 0 || y == e->size_y - 1)
                            && (z == 0 || z == e->size_z - 1)); break;
                    case TILE_CRYOTHEUM:
                        e->is_active[i] = (unsigned char)(count_neighbors(e, TILE_CELL, x, y, z) >= 2); break;
                    default: break;
                }
            }
        }
    }

    for (int x = 0; x < e->size_x; ++x) {
        for (int y = 0; y < e->size_y; ++y) {
            for (int z = 0; z < e->size_z; ++z) {
                const size_t i = state_index(e->settings, x, y, z);
                switch (e->rules[i]) {
                    case TILE_WATER:
                        e->is_active[i] = (unsigned char)(count_neighbors(e, TILE_CELL, x, y, z) || count_active_neighbors(e, TILE_MODERATOR, x, y, z)); break;
                    case TILE_QUARTZ:
                        e->is_active[i] = (unsigned char)(count_active_neighbors(e, TILE_MODERATOR, x, y, z) != 0); break;
                    case TILE_GLOWSTONE:
                        e->is_active[i] = (unsigned char)(count_active_neighbors(e, TILE_MODERATOR, x, y, z) >= 2); break;
                    case TILE_HELIUM:
                        e->is_active[i] = (unsigned char)(count_active_neighbors(e, TILE_REDSTONE, x, y, z) == 1 && count_casing_neighbors(e, x, y, z)); break;
                    case TILE_EMERALD:
                        e->is_active[i] = (unsigned char)(count_active_neighbors(e, TILE_MODERATOR, x, y, z) && count_neighbors(e, TILE_CELL, x, y, z)); break;
                    case TILE_TIN:
                        e->is_active[i] = (unsigned char)(
                            (is_active_safe(e, TILE_LAPIS, x - 1, y, z) && is_active_safe(e, TILE_LAPIS, x + 1, y, z)) ||
                            (is_active_safe(e, TILE_LAPIS, x, y - 1, z) && is_active_safe(e, TILE_LAPIS, x, y + 1, z)) ||
                            (is_active_safe(e, TILE_LAPIS, x, y, z - 1) && is_active_safe(e, TILE_LAPIS, x, y, z + 1))); break;
                    case TILE_MAGNESIUM:
                        e->is_active[i] = (unsigned char)(count_active_neighbors(e, TILE_MODERATOR, x, y, z) && count_casing_neighbors(e, x, y, z)); break;
                    default: break;
                }
            }
        }
    }

    for (int x = 0; x < e->size_x; ++x) {
        for (int y = 0; y < e->size_y; ++y) {
            for (int z = 0; z < e->size_z; ++z) {
                const size_t i = state_index(e->settings, x, y, z);
                switch (e->rules[i]) {
                    case TILE_GOLD:
                        e->is_active[i] = (unsigned char)(count_active_neighbors(e, TILE_WATER, x, y, z) && count_active_neighbors(e, TILE_REDSTONE, x, y, z)); break;
                    case TILE_DIAMOND:
                        e->is_active[i] = (unsigned char)(count_active_neighbors(e, TILE_WATER, x, y, z) && count_active_neighbors(e, TILE_QUARTZ, x, y, z)); break;
                    case TILE_COPPER:
                        e->is_active[i] = (unsigned char)(count_active_neighbors(e, TILE_GLOWSTONE, x, y, z) != 0); break;
                    default: break;
                }
            }
        }
    }

    for (int x = 0; x < e->size_x; ++x) {
        for (int y = 0; y < e->size_y; ++y) {
            for (int z = 0; z < e->size_z; ++z) {
                const size_t i = state_index(e->settings, x, y, z);
                const int tile = state[i];
                if (tile < TILE_CELL) {
                    if (e->rules[i] == TILE_IRON) e->is_active[i] = (unsigned char)(count_active_neighbors(e, TILE_GOLD, x, y, z) != 0);
                    if (e->is_active[i]) v->cooling += e->settings->cooling_rates[tile];
                    else if (evaluation_add_invalid(v, x, y, z)) return -1;
                }
            }
        }
    }
    evaluation_compute(e->settings, v);
    return 0;
}

int sample_init(Sample *sample, const Settings *s) {
    memset(sample, 0, sizeof(*sample));
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    sample->state = malloc(volume * sizeof(*sample->state));
    if (!sample->state) return -1;
    evaluation_init(&sample->value);
    for (size_t i = 0; i < volume; ++i) sample->state[i] = TILE_AIR;
    return 0;
}

void sample_destroy(Sample *sample) {
    free(sample->state);
    evaluation_destroy(&sample->value);
    memset(sample, 0, sizeof(*sample));
}

int sample_copy(Sample *dst, const Sample *src, const Settings *s) {
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    if (!dst->state || !src->state) return -1;
    memcpy(dst->state, src->state, volume * sizeof(*dst->state));
    memcpy(dst->limit, src->limit, sizeof(dst->limit));
    dst->value.power_mult = src->value.power_mult;
    dst->value.heat_mult = src->value.heat_mult;
    dst->value.cooling = src->value.cooling;
    dst->value.breed = src->value.breed;
    dst->value.heat = src->value.heat;
    dst->value.net_heat = src->value.net_heat;
    dst->value.duty_cycle = src->value.duty_cycle;
    dst->value.avg_mult = src->value.avg_mult;
    dst->value.power = src->value.power;
    dst->value.avg_power = src->value.avg_power;
    dst->value.avg_breed = src->value.avg_breed;
    dst->value.efficiency = src->value.efficiency;
    if (src->value.invalid_count > dst->value.invalid_capacity) {
        Coord *p = realloc(dst->value.invalid_tiles, src->value.invalid_count * sizeof(*p));
        if (!p) return -1;
        dst->value.invalid_tiles = p;
        dst->value.invalid_capacity = src->value.invalid_count;
    }
    if (src->value.invalid_count) memcpy(dst->value.invalid_tiles, src->value.invalid_tiles, src->value.invalid_count * sizeof(*dst->value.invalid_tiles));
    dst->value.invalid_count = src->value.invalid_count;
    return 0;
}

const char *tile_name(int tile) {
    static const char *const base_names[15] = {
        "water", "redstone", "quartz", "gold", "glowstone", "lapis", "diamond", "helium", "enderium", "cryotheum", "iron", "emerald", "copper", "tin", "magnesium"
    };
    if (tile >= 0 && tile < 15) return base_names[tile];
    if (tile >= 15 && tile < 30) {
        static _Thread_local char active_name[32];
        (void)snprintf(active_name, sizeof(active_name), "active_%s", base_names[tile - 15]);
        return active_name;
    }
    if (tile == TILE_CELL) return "fuel_cell";
    if (tile == TILE_MODERATOR) return "moderator";
    if (tile == TILE_AIR) return "air";
    return "unknown";
}
