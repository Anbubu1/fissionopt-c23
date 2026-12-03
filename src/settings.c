#include "settings.h"
#include "tile.h"

#include <math.h>
#include <stdckdint.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>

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
    }
    return "unknown";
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
    size_t xy = 0U;
    size_t volume = 0U;
    if (ckd_mul(&xy, (size_t)s->size_x, (size_t)s->size_y) ||
        ckd_mul(&volume, xy, (size_t)s->size_z)) {
        FAIL("core dimensions overflow the addressable state size");
    }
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
