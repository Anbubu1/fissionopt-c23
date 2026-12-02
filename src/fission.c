#include "fission.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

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
    for (int i = 0; i < TILE_STORAGE_COUNT; ++i) settings->limit[i] = -1;
    settings->algorithm = ALGORITHM_PRE_OVERHAUL;
    settings->overhaul_fuel_count = 1;
    settings->overhaul_fuels[0] = (OverhaulFuel){
        .efficiency = 1.25, .limit = -1, .criticality = 234, .heat = 40,
        .self_priming = false
    };
    settings->overhaul_source_limit[0] = -1;
    settings->overhaul_source_limit[1] = 0;
    settings->overhaul_source_limit[2] = 0;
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


const char *algorithm_name(Algorithm algorithm) {
    switch (algorithm) {
        case ALGORITHM_PRE_OVERHAUL: return "pre-overhaul";
        case ALGORITHM_OVERHAUL: return "overhaul";
        default: return "unknown";
    }
}

int settings_tile_air(const Settings *settings) {
    return settings && settings->algorithm == ALGORITHM_OVERHAUL ? OV_AIR : TILE_AIR;
}

int settings_overhaul_tile_end(const Settings *settings) {
    if (!settings || settings->algorithm != ALGORITHM_OVERHAUL) return TILE_AIR + 1;
    return OV_CELL_BASE + settings->overhaul_fuel_count * 4;
}

int settings_set_algorithm(Settings *settings, const char *algorithm, char *error, size_t error_size) {
    if (!settings || !algorithm) return -1;
    if (!strcasecmp(algorithm, "pre-overhaul")) settings->algorithm = ALGORITHM_PRE_OVERHAUL;
    else if (!strcasecmp(algorithm, "overhaul")) settings->algorithm = ALGORITHM_OVERHAUL;
    else {
        if (error && error_size)
            (void)snprintf(error, error_size, "algorithm must be pre-overhaul or overhaul (got '%s')", algorithm);
        return -1;
    }
    if (error && error_size) error[0] = '\0';
    return 0;
}

int settings_validate(const Settings *s, char *error, size_t error_size) {
#define FAIL(...) do { if (error && error_size) (void)snprintf(error, error_size, __VA_ARGS__); return -1; } while (0)
    if (s->algorithm != ALGORITHM_PRE_OVERHAUL && s->algorithm != ALGORITHM_OVERHAUL)
        FAIL("algorithm must be pre-overhaul or overhaul");
    if (s->size_x < 1 || s->size_y < 1 || s->size_z < 1) FAIL("core dimensions must all be positive integers");
    if ((size_t)s->size_x > SIZE_MAX / (size_t)s->size_y ||
        (size_t)s->size_x * (size_t)s->size_y > SIZE_MAX / (size_t)s->size_z) {
        FAIL("core dimensions overflow the addressable state size");
    }
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    if (volume > SIZE_MAX / sizeof(Coord) || volume > SIZE_MAX / sizeof(size_t) || volume > INT32_MAX) {
        FAIL("core dimensions exceed the supported allocation, block-counter, or coordinate range");
    }
    if (s->algorithm == ALGORITHM_PRE_OVERHAUL) {
        if (!isfinite(s->fuel_base_power) || s->fuel_base_power <= 0.0) FAIL("fuel_base_power must be finite and greater than zero");
        if (!isfinite(s->fuel_base_heat) || s->fuel_base_heat <= 0.0) FAIL("fuel_base_heat must be finite and greater than zero");
    }
    if (s->goal < GOAL_POWER || s->goal > (s->algorithm == ALGORITHM_OVERHAUL ? GOAL_IRRADIATION : GOAL_EFFICIENCY))
        FAIL("goal is not supported by the selected algorithm");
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
    const int limit_count = s->algorithm == ALGORITHM_OVERHAUL ? OV_AIR : TILE_COUNT;
    for (int i = 0; i < limit_count; ++i) {
        if (s->limit[i] < -1) FAIL("limit for tile %s must be -1 (unlimited) or non-negative",
            s->algorithm == ALGORITHM_OVERHAUL ? overhaul_tile_name(i) : tile_name(i));
    }
    if (s->algorithm == ALGORITHM_OVERHAUL) {
        if (s->overhaul_fuel_count < 1 || s->overhaul_fuel_count > FISSION_MAX_OVERHAUL_FUELS)
            FAIL("overhaul fuel_count must be between 1 and %d", FISSION_MAX_OVERHAUL_FUELS);
        for (int i = 0; i < s->overhaul_fuel_count; ++i) {
            const OverhaulFuel *fuel = &s->overhaul_fuels[i];
            if (!isfinite(fuel->efficiency) || fuel->efficiency <= 0.0 ||
                fuel->heat <= 0 || fuel->criticality <= 0 || fuel->limit < -1)
                FAIL("overhaul fuel_%d requires positive efficiency, heat, criticality and a limit >= -1", i);
        }
        for (int i = 0; i < FISSION_OVERHAUL_SOURCE_TYPES; ++i)
            if (s->overhaul_source_limit[i] < -1)
                FAIL("overhaul source limit %d must be -1 (unlimited) or non-negative", i);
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
    e->tiles = malloc(e->volume * sizeof(*e->tiles));
    e->boundary = malloc(e->volume * sizeof(*e->boundary));
    if (!e->mults || !e->rules || !e->is_active || !e->is_moderator_in_line ||
        !e->visited || !e->is_accessible || !e->stack || !e->tiles ||
        !e->boundary) {
        evaluator_destroy(e);
        return -1;
    }

    for (size_t x = 0U; x < nx; ++x) {
        for (size_t y = 0U; y < ny; ++y) {
            const size_t row = (x * ny + y) * nz;
            const bool edge_xy = x == 0U || x + 1U == nx || y == 0U || y + 1U == ny;
            for (size_t z = 0U; z < nz; ++z) {
                if (edge_xy || z == 0U || z + 1U == nz)
                    e->boundary[e->boundary_count++] = row + z;
            }
        }
    }

    const size_t neighbor_mask_limit = 64U * 1024U * 1024U;
    if (e->volume <= neighbor_mask_limit) {
        e->neighbor_masks = malloc(e->volume * sizeof(*e->neighbor_masks));
        if (e->neighbor_masks) {
            for (int x = 0; x < e->size_x; ++x) {
                for (int y = 0; y < e->size_y; ++y) {
                    const size_t row = ((size_t)x * ny + (size_t)y) * nz;
                    for (int z = 0; z < e->size_z; ++z) {
                        uint8_t mask = 0U;
                        if (x > 0) mask |= UINT8_C(1) << 0;
                        if (x + 1 < e->size_x) mask |= UINT8_C(1) << 1;
                        if (y > 0) mask |= UINT8_C(1) << 2;
                        if (y + 1 < e->size_y) mask |= UINT8_C(1) << 3;
                        if (z > 0) mask |= UINT8_C(1) << 4;
                        if (z + 1 < e->size_z) mask |= UINT8_C(1) << 5;
                        e->neighbor_masks[row + (size_t)z] = mask;
                    }
                }
            }
        }
    }

    const char *profile_env = getenv("FISSIONOPT_ACCESSIBILITY_PROFILE");
    e->accessibility_profile_enabled = profile_env && profile_env[0] &&
        strcmp(profile_env, "0") != 0;
    return 0;
}

void evaluator_destroy(Evaluator *e) {
    overhaul_destroy(e);
    evaluator_gpu_destroy(e);
    free(e->gpu_host.states);
    free(e->gpu_host.accessible);
    free(e->gpu_host.invalid_flags);
    free(e->gpu_host.metrics);
    free(e->mults);
    free(e->rules);
    free(e->is_active);
    free(e->is_moderator_in_line);
    free(e->visited);
    free(e->is_accessible);
    free(e->stack);
    free(e->tiles);
    free(e->boundary);
    free(e->neighbor_masks);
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

enum {
    ACCESS_NEG_X = 1U << 0,
    ACCESS_POS_X = 1U << 1,
    ACCESS_NEG_Y = 1U << 2,
    ACCESS_POS_Y = 1U << 3,
    ACCESS_NEG_Z = 1U << 4,
    ACCESS_POS_Z = 1U << 5
};

static inline unsigned accessibility_popcount6(uint8_t mask) {
    mask = (uint8_t)(mask - ((mask >> 1U) & UINT8_C(0x55)));
    mask = (uint8_t)((mask & UINT8_C(0x33)) + ((mask >> 2U) & UINT8_C(0x33)));
    return (unsigned)((mask + (mask >> 4U)) & UINT8_C(0x0f));
}

static inline void accessibility_enqueue(Evaluator *e, int compatible,
        unsigned char tag, size_t index, size_t *tail, bool is_seed,
        int type_index) {
    if (e->visited[index] == tag) {
        if (e->accessibility_profile_enabled)
            ++e->accessibility_stats.visited_skips;
        return;
    }

    const int tile = e->state[index];
    if (tile != TILE_AIR && tile != compatible) {
        if (e->accessibility_profile_enabled)
            ++e->accessibility_stats.incompatible_tile_skips;
        return;
    }

    e->visited[index] = tag;
    if (tile == compatible) e->is_accessible[index] = 1U;
    e->stack[(*tail)++] = index;
    if (e->accessibility_profile_enabled) {
        ++e->accessibility_stats.accepted_nodes;
        if (is_seed) ++e->accessibility_stats.seeds_by_type[type_index];
    }
}

static void accessibility_seed_boundary(Evaluator *e, int compatible,
        unsigned char tag, int type_index, size_t sx, size_t sy, size_t sz,
        size_t plane, size_t *tail) {
    for (size_t y = 0U; y < sy; ++y) {
        for (size_t z = 0U; z < sz; ++z) {
            accessibility_enqueue(e, compatible, tag, y * sz + z,
                tail, true, type_index);
            if (sx > 1U)
                accessibility_enqueue(e, compatible, tag,
                    (sx - 1U) * plane + y * sz + z,
                    tail, true, type_index);
        }
    }
    for (size_t x = 0U; x < sx; ++x) {
        for (size_t z = 0U; z < sz; ++z) {
            accessibility_enqueue(e, compatible, tag, x * plane + z,
                tail, true, type_index);
            if (sy > 1U)
                accessibility_enqueue(e, compatible, tag,
                    x * plane + (sy - 1U) * sz + z,
                    tail, true, type_index);
        }
    }
    for (size_t x = 0U; x < sx; ++x) {
        for (size_t y = 0U; y < sy; ++y) {
            accessibility_enqueue(e, compatible, tag, x * plane + y * sz,
                tail, true, type_index);
            if (sz > 1U)
                accessibility_enqueue(e, compatible, tag,
                    x * plane + y * sz + (sz - 1U),
                    tail, true, type_index);
        }
    }
}

static void accessibility_flood_fill_masked(Evaluator *e, int compatible,
        unsigned char tag, int type_index, size_t plane, size_t sz,
        size_t *tail) {
    size_t head = 0U;
    while (head < *tail) {
        const size_t i = e->stack[head++];
        const uint8_t mask = e->neighbor_masks[i];
        if (e->accessibility_profile_enabled) {
            ++e->accessibility_stats.dequeued_cells;
            e->accessibility_stats.neighbor_slots_tested += 6U;
            e->accessibility_stats.boundary_skips +=
                6U - (uint64_t)accessibility_popcount6(mask);
        }

        if (mask & ACCESS_NEG_X)
            accessibility_enqueue(e, compatible, tag, i - plane, tail, false, type_index);
        if (mask & ACCESS_POS_X)
            accessibility_enqueue(e, compatible, tag, i + plane, tail, false, type_index);
        if (mask & ACCESS_NEG_Y)
            accessibility_enqueue(e, compatible, tag, i - sz, tail, false, type_index);
        if (mask & ACCESS_POS_Y)
            accessibility_enqueue(e, compatible, tag, i + sz, tail, false, type_index);
        if (mask & ACCESS_NEG_Z)
            accessibility_enqueue(e, compatible, tag, i - 1U, tail, false, type_index);
        if (mask & ACCESS_POS_Z)
            accessibility_enqueue(e, compatible, tag, i + 1U, tail, false, type_index);
    }
}

static void accessibility_flood_fill_arithmetic(Evaluator *e, int compatible,
        unsigned char tag, int type_index, size_t plane, size_t sy, size_t sz,
        size_t *tail) {
    size_t head = 0U;
    while (head < *tail) {
        const size_t i = e->stack[head++];
        const size_t z = i % sz;
        const size_t q = i / sz;
        const size_t y = q % sy;
        const size_t x = q / sy;
        if (e->accessibility_profile_enabled) {
            ++e->accessibility_stats.dequeued_cells;
            e->accessibility_stats.neighbor_slots_tested += 6U;
        }

        if (x > 0U)
            accessibility_enqueue(e, compatible, tag, i - plane, tail, false, type_index);
        else if (e->accessibility_profile_enabled)
            ++e->accessibility_stats.boundary_skips;
        if (x + 1U < (size_t)e->size_x)
            accessibility_enqueue(e, compatible, tag, i + plane, tail, false, type_index);
        else if (e->accessibility_profile_enabled)
            ++e->accessibility_stats.boundary_skips;
        if (y > 0U)
            accessibility_enqueue(e, compatible, tag, i - sz, tail, false, type_index);
        else if (e->accessibility_profile_enabled)
            ++e->accessibility_stats.boundary_skips;
        if (y + 1U < sy)
            accessibility_enqueue(e, compatible, tag, i + sz, tail, false, type_index);
        else if (e->accessibility_profile_enabled)
            ++e->accessibility_stats.boundary_skips;
        if (z > 0U)
            accessibility_enqueue(e, compatible, tag, i - 1U, tail, false, type_index);
        else if (e->accessibility_profile_enabled)
            ++e->accessibility_stats.boundary_skips;
        if (z + 1U < sz)
            accessibility_enqueue(e, compatible, tag, i + 1U, tail, false, type_index);
        else if (e->accessibility_profile_enabled)
            ++e->accessibility_stats.boundary_skips;
    }
}

static void compute_cooler_accessibility_reference(Evaluator *e) {
    unsigned char present[FISSION_ACTIVE_COOLER_TYPES] = {0U};
    const size_t sx = (size_t)e->size_x;
    const size_t sy = (size_t)e->size_y;
    const size_t sz = (size_t)e->size_z;
    const size_t plane = sy * sz;

    memset(e->is_accessible, 0, e->volume * sizeof(*e->is_accessible));
    memset(e->visited, 0, e->volume * sizeof(*e->visited));

    for (size_t i = 0U; i < e->volume; ++i) {
        const int tile = e->state[i];
        if (tile >= TILE_ACTIVE_BASE && tile < TILE_CELL)
            present[tile - TILE_ACTIVE_BASE] = 1U;
    }

    if (e->neighbor_masks) {
        for (int type = 0; type < FISSION_ACTIVE_COOLER_TYPES; ++type) {
            if (!present[type]) continue;
            const int compatible = TILE_ACTIVE_BASE + type;
            const unsigned char tag = (unsigned char)(type + 1);
            size_t tail = 0U;
            accessibility_seed_boundary(e, compatible, tag, type,
                sx, sy, sz, plane, &tail);
            accessibility_flood_fill_masked(e, compatible, tag, type,
                plane, sz, &tail);
        }
    } else {
        for (int type = 0; type < FISSION_ACTIVE_COOLER_TYPES; ++type) {
            if (!present[type]) continue;
            const int compatible = TILE_ACTIVE_BASE + type;
            const unsigned char tag = (unsigned char)(type + 1);
            size_t tail = 0U;
            accessibility_seed_boundary(e, compatible, tag, type,
                sx, sy, sz, plane, &tail);
            accessibility_flood_fill_arithmetic(e, compatible, tag, type,
                plane, sy, sz, &tail);
        }
    }
}

#define ACCESS_VISITED UINT8_C(0x80)

static void compute_cooler_accessibility(Evaluator *e) {
    if (e->accessibility_profile_enabled || !e->neighbor_masks) {
        compute_cooler_accessibility_reference(e);
        return;
    }

    const size_t volume = e->volume;
    const size_t sz = (size_t)e->size_z;
    const size_t plane = (size_t)e->size_y * sz;
    const int *restrict state = e->state;
    uint8_t *restrict tiles = e->tiles;
    size_t *restrict stack = e->stack;
    unsigned char *restrict accessible = e->is_accessible;
    const uint8_t *restrict masks = e->neighbor_masks;
    const size_t *restrict boundary = e->boundary;
    const size_t boundary_count = e->boundary_count;
    size_t count[FISSION_ACTIVE_COOLER_TYPES] = {0U};

    memset(accessible, 0, volume * sizeof(*accessible));
    for (size_t i = 0U; i < volume; ++i) {
        const int tile = state[i];
        tiles[i] = (uint8_t)tile;
        if (tile >= TILE_ACTIVE_BASE && tile < TILE_CELL)
            ++count[tile - TILE_ACTIVE_BASE];
    }

    for (int type = 0; type < FISSION_ACTIVE_COOLER_TYPES; ++type) {
        if (!count[type]) continue;
        const uint8_t compatible = (uint8_t)(TILE_ACTIVE_BASE + type);
        size_t remaining = count[type];
        size_t tail = 0U;

#define ACCESS_ENQUEUE(n) do { \
            const size_t n_ = (n); \
            const uint8_t t_ = tiles[n_]; \
            if (t_ == (uint8_t)TILE_AIR || t_ == compatible) { \
                tiles[n_] = (uint8_t)(t_ | ACCESS_VISITED); \
                stack[tail++] = n_; \
                if (t_ == compatible) { accessible[n_] = 1U; --remaining; } \
            } \
        } while (0)

        for (size_t k = 0U; k < boundary_count; ++k)
            ACCESS_ENQUEUE(boundary[k]);

        for (size_t head = 0U; head < tail && remaining != 0U; ) {
            const size_t i = stack[head++];
            const uint8_t mask = masks[i];
            if (mask & ACCESS_NEG_X) ACCESS_ENQUEUE(i - plane);
            if (mask & ACCESS_POS_X) ACCESS_ENQUEUE(i + plane);
            if (mask & ACCESS_NEG_Y) ACCESS_ENQUEUE(i - sz);
            if (mask & ACCESS_POS_Y) ACCESS_ENQUEUE(i + sz);
            if (mask & ACCESS_NEG_Z) ACCESS_ENQUEUE(i - 1U);
            if (mask & ACCESS_POS_Z) ACCESS_ENQUEUE(i + 1U);
        }
#undef ACCESS_ENQUEUE

        for (size_t k = 0U; k < tail; ++k)
            tiles[stack[k]] &= (uint8_t)~ACCESS_VISITED;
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

static int evaluator_run_cpu(Evaluator *e, const int *state, Evaluation *v) {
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

static int evaluator_gpu_host_reserve(Evaluator *e, size_t count,
        size_t total, char *error, size_t error_size) {
    GpuHostBuffers *host = &e->gpu_host;
    if (total <= host->total_capacity && count <= host->batch_capacity)
        return 0;

    const size_t wanted_total = total > host->total_capacity ? total : host->total_capacity;
    const size_t wanted_batch = count > host->batch_capacity ? count : host->batch_capacity;
    if (wanted_total > SIZE_MAX / sizeof(int) ||
        wanted_batch > SIZE_MAX / (4U * sizeof(double))) {
        (void)snprintf(error, error_size, "GPU host batch buffer size overflow");
        return -1;
    }

    int *fresh_states = malloc(wanted_total * sizeof(*fresh_states));
    int *fresh_accessible = malloc(wanted_total * sizeof(*fresh_accessible));
    int *fresh_invalid = malloc(wanted_total * sizeof(*fresh_invalid));
    double *fresh_metrics = malloc(wanted_batch * 4U * sizeof(*fresh_metrics));
    if (!fresh_states || !fresh_accessible || !fresh_invalid || !fresh_metrics) {
        free(fresh_states);
        free(fresh_accessible);
        free(fresh_invalid);
        free(fresh_metrics);
        (void)snprintf(error, error_size, "host memory allocation for GPU batch failed");
        return -1;
    }

    free(host->states);
    free(host->accessible);
    free(host->invalid_flags);
    free(host->metrics);
    host->states = fresh_states;
    host->accessible = fresh_accessible;
    host->invalid_flags = fresh_invalid;
    host->metrics = fresh_metrics;
    host->total_capacity = wanted_total;
    host->batch_capacity = wanted_batch;
    return 0;
}

int evaluator_run_batch(Evaluator *e, const int *const *states,
        Evaluation *const *results, size_t count) {
    if (!e || !states || !results || count == 0U || e->volume == 0U) return -1;
    for (size_t i = 0U; i < count; ++i)
        if (!states[i] || !results[i]) return -1;

    if (e->settings->algorithm == ALGORITHM_OVERHAUL) {
        for (size_t i = 0U; i < count; ++i)
            if (overhaul_evaluate(e, states[i], results[i])) return -1;
        return 0;
    }

    if (evaluator_gpu_enabled(e)) {
        char gpu_error[256] = "";
        bool gpu_ok = false;
        if (count > SIZE_MAX / e->volume) {
            (void)snprintf(gpu_error, sizeof(gpu_error),
                "candidate batch size overflow");
        } else {
            const size_t total = count * e->volume;
            if (total > SIZE_MAX / sizeof(int) ||
                count > SIZE_MAX / (4U * sizeof(double))) {
                (void)snprintf(gpu_error, sizeof(gpu_error),
                    "candidate batch buffer size overflow");
            } else {
                if (evaluator_gpu_host_reserve(e, count, total,
                        gpu_error, sizeof(gpu_error))) {
                } else {
                    int *packed_states = e->gpu_host.states;
                    int *packed_access = e->gpu_host.accessible;
                    int *invalid_flags = e->gpu_host.invalid_flags;
                    double *metrics = e->gpu_host.metrics;
                    bool valid = true;
                    for (size_t candidate = 0U; candidate < count && valid; ++candidate) {
                        const size_t offset = candidate * e->volume;
                        for (size_t i = 0U; i < e->volume; ++i) {
                            const int tile = states[candidate][i];
                            if (tile < 0 || tile > TILE_AIR) {
                                valid = false;
                                break;
                            }
                            packed_states[offset + i] = tile;
                        }
                        if (valid && e->settings->ensure_active_cooler_accessible) {
                            e->state = states[candidate];
                            compute_cooler_accessibility(e);
                            for (size_t i = 0U; i < e->volume; ++i)
                                packed_access[offset + i] = (int)e->is_accessible[i];
                        }
                    }
                    if (!valid) return -1;

                    if (!evaluator_gpu_run_batch(e, packed_states, packed_access,
                            count, metrics, invalid_flags, gpu_error,
                            sizeof(gpu_error))) {
                        const size_t plane = (size_t)e->size_y * (size_t)e->size_z;
                        for (size_t candidate = 0U; candidate < count; ++candidate) {
                            Evaluation *v = results[candidate];
                            const size_t offset = candidate * e->volume;
                            v->invalid_count = 0U;
                            v->power_mult = metrics[candidate * 4U];
                            v->heat_mult = metrics[candidate * 4U + 1U];
                            v->cooling = metrics[candidate * 4U + 2U];
                            v->breed = (int)metrics[candidate * 4U + 3U];
                            for (size_t i = 0U; i < e->volume; ++i) {
                                if (!invalid_flags[offset + i]) continue;
                                const int x = (int)(i / plane);
                                const size_t remainder = i % plane;
                                const int y = (int)(remainder / (size_t)e->size_z);
                                const int z = (int)(remainder % (size_t)e->size_z);
                                if (evaluation_add_invalid(v, x, y, z)) return -1;
                            }
                            evaluation_compute(e->settings, v);
                        }
                        gpu_ok = true;
                    }
                }
            }
        }

        if (gpu_ok) return 0;
        (void)fprintf(stderr,
            "warning: GPU evaluator failed (%s); disabling GPU and falling back to CPU\n",
            gpu_error[0] ? gpu_error : "unknown OpenCL error");
        evaluator_gpu_destroy(e);
    }

    for (size_t i = 0U; i < count; ++i) {
        if (evaluator_run_cpu(e, states[i], results[i])) return -1;
    }
    return 0;
}

int evaluator_run(Evaluator *e, const int *state, Evaluation *v) {
    const int *states[1] = {state};
    Evaluation *results[1] = {v};
    return evaluator_run_batch(e, states, results, 1U);
}

int sample_init(Sample *sample, const Settings *s) {
    memset(sample, 0, sizeof(*sample));
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    sample->state = malloc(volume * sizeof(*sample->state));
    if (!sample->state) return -1;
    evaluation_init(&sample->value);
    for (size_t i = 0; i < volume; ++i) sample->state[i] = settings_tile_air(s);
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
    memcpy(dst->fuel_limit, src->fuel_limit, sizeof(dst->fuel_limit));
    memcpy(dst->source_limit, src->source_limit, sizeof(dst->source_limit));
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
    dst->value.raw_output = src->value.raw_output;
    dst->value.raw_efficiency = src->value.raw_efficiency;
    dst->value.density = src->value.density;
    dst->value.sparsity_penalty = src->value.sparsity_penalty;
    dst->value.n_functional_blocks = src->value.n_functional_blocks;
    dst->value.total_positive_net_heat = src->value.total_positive_net_heat;
    dst->value.irradiator_flux = src->value.irradiator_flux;
    dst->value.n_active_cells = src->value.n_active_cells;
    dst->value.active_cells_with_shield = src->value.active_cells_with_shield;
    dst->value.total_raw_flux = src->value.total_raw_flux;
    dst->value.max_cell_flux = src->value.max_cell_flux;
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

const char *overhaul_tile_code(int tile) {
    static const char *const codes[OV_AIR + 1] = {
        "Wt", "Fe", "Rs", "Qz", "Ob", "Nr", "Gs", "Lp", "Au", "Pm",
        "Sm", "En", "Pr", "Dm", "Em", "Cu", "Sn", "Pb", "B ", "Li",
        "Mg", "Mn", "Al", "Ag", "Fl", "Vi", "Cb", "As", "N ", "He",
        "Ed", "Cr", "##", "==", "--", "=)", "-)", "<>", "><", "[]", ".."
    };
    return tile >= 0 && tile <= OV_AIR ? codes[tile] : "??";
}

const char *overhaul_tile_display_name(int tile) {
    static const char *const names[OV_AIR + 1] = {
        "Water", "Iron", "Redstone", "Quartz", "Obsidian", "Nether Bricks",
        "Glowstone", "Lapis", "Gold", "Prismarine", "Slime", "End Stone",
        "Purpur", "Diamond", "Emerald", "Copper", "Tin", "Lead", "Boron",
        "Lithium", "Magnesium", "Manganese", "Aluminum", "Silver", "Fluorite",
        "Villiaumite", "Carobbiite", "Arsenic", "Niobium", "Helium", "Enderium",
        "Cryotheum", "Graphite", "Beryllium", "Heavy Water", "Beryllium-Carbon",
        "Lead-Steel", "Boron-Silver", "Irradiator", "Conductor", "Air"
    };
    if (tile >= 0 && tile <= OV_AIR) return names[tile];
    if (tile >= OV_CELL_BASE && tile < TILE_STORAGE_COUNT) {
        static _Thread_local char cell_name[40];
        (void)snprintf(cell_name, sizeof(cell_name), "Fuel cell #%d",
            (tile - OV_CELL_BASE) / 4 + 1);
        return cell_name;
    }
    return "Unknown";
}

const unsigned char *overhaul_tile_rgb(int tile) {
    static const unsigned char colors[OV_AIR + 1][3] = {
        {  30, 144, 255 }, // Wt
        { 245, 222, 179 }, // Fe
        { 255,   0,   0 }, // Rs
        { 211, 211, 211 }, // Qz
        {  75,   0, 130 }, // Ob
        { 128,   0,   0 }, // Nr
        { 221, 204,   0 }, // Gs
        {   0,   0, 255 }, // Lp
        { 255, 215,   0 }, // Au
        { 102, 205, 170 }, // Pm
        { 144, 238, 144 }, // Sm
        { 236, 248, 180 }, // En
        { 186,  85, 211 }, // Pr
        { 176, 224, 230 }, // Dm
        {   0, 128,   0 }, // Em
        { 165,  42,  42 }, // Cu
        { 176, 196, 222 }, // Sn
        {  47,  79,  79 }, // Pb
        { 192, 192, 192 }, // B
        { 230, 230, 250 }, // Li
        { 255, 192, 203 }, // Mg
        { 170, 175, 204 }, // Mn
        { 212, 244, 233 }, // Al
        { 255, 228, 225 }, // Ag
        { 141, 174, 153 }, // Fl
        { 154, 113,  97 }, // Vi
        { 158, 166,  84 }, // Cb
        { 143, 146, 132 }, // As
        {  66, 166,  73 }, // N
        { 240, 128, 128 }, // He
        {   0, 128, 128 }, // Ed
        {   0, 191, 255 }, // Cr
        {  64,  64,  64 }, // ##: moderator — match pre-overhaul moderator
        {  64,  64,  64 }, // ==: moderator — match pre-overhaul moderator
        {  64,  64,  64 }, // --: moderator — match pre-overhaul moderator
        { 194, 153, 109 }, // =):
        { 144, 103,  59 }, // -):
        { 128, 128, 128 }, // <>:
        { 128, 128, 128 }, // ><:
        { 128, 128, 128 }, // []:
        { 255, 255, 255 }  // ..:
    };
    static const unsigned char other[3] = {128, 128, 128};
    return tile >= 0 && tile <= OV_AIR ? colors[tile] : other;
}

const char *overhaul_tile_name(int tile) {
    static const char *const names[OV_AIR + 1] = {
        "water", "iron", "redstone", "quartz", "obsidian", "nether_brick",
        "glowstone", "lapis", "gold", "prismarine", "sea_lantern", "end_stone",
        "purpur", "diamond", "emerald", "copper", "tin", "lead", "boron",
        "lithium", "magnesium", "manganese", "aluminum", "silver", "fluorite",
        "villiaumite", "cobalt", "arsenic", "niobium", "helium", "enderium",
        "chromium", "moderator_1", "moderator_2", "moderator_3", "reflector_1",
        "reflector_2", "shield", "irradiator", "conductor", "air"
    };
    if (tile >= 0 && tile <= OV_AIR) return names[tile];
    if (tile >= OV_CELL_BASE && tile < TILE_STORAGE_COUNT) {
        static _Thread_local char cell_name[40];
        (void)snprintf(cell_name, sizeof(cell_name), "fuel_%d_source_%d",
            (tile - OV_CELL_BASE) / 4, (tile - OV_CELL_BASE) % 4);
        return cell_name;
    }
    return "unknown";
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
    static const char *const overhaul_names[OV_AIR + 1] = {
        "water", "iron", "redstone", "quartz", "obsidian", "nether_brick",
        "glowstone", "lapis", "gold", "prismarine", "sea_lantern", "end_stone",
        "purpur", "diamond", "emerald", "copper", "tin", "lead", "boron",
        "lithium", "magnesium", "manganese", "aluminum", "silver", "fluorite",
        "villiaumite", "cobalt", "arsenic", "niobium", "helium", "enderium",
        "chromium", "moderator_1", "moderator_2", "moderator_3", "reflector_1",
        "reflector_2", "shield", "irradiator", "conductor", "air"
    };
    if (tile >= 0 && tile <= OV_AIR) return overhaul_names[tile];
    if (tile >= OV_CELL_BASE && tile < TILE_STORAGE_COUNT) {
        static _Thread_local char cell_name[32];
        (void)snprintf(cell_name, sizeof(cell_name), "fuel_%d_source_%d",
            (tile - OV_CELL_BASE) / 4, (tile - OV_CELL_BASE) % 4);
        return cell_name;
    }
    return "unknown";
}
