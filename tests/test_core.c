#include "evaluation.h"
#include "evaluator.h"
#include "optimizer.h"
#include "rng.h"
#include "settings.h"
#include "tile.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        (void)fprintf(stderr, "%s:%d: check failed: %s\n", \
            __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (false)

static void test_settings(Settings *settings) {
    settings_defaults(settings);
    settings->size_x = 3;
    settings->size_y = 3;
    settings->size_z = 3;
    settings->fuel_base_power = 60.0;
    settings->fuel_base_heat = 18.0;
    settings->ensure_heat_neutral = false;
}

static int test_settings_and_tiles(void) {
    Settings settings;
    test_settings(&settings);
    char error[128];

    CHECK(settings_validate(&settings, error, sizeof(error)) == 0);
    CHECK(settings_set_algorithm(&settings, "overhaul", error, sizeof(error)) == 0);
    CHECK(settings.algorithm == ALGORITHM_OVERHAUL);
    CHECK(settings_validate(&settings, error, sizeof(error)) == 0);
    CHECK(strcmp(algorithm_name(settings.algorithm), "overhaul") == 0);
    CHECK(settings_tile_air(&settings) == OV_AIR);
    CHECK(settings_overhaul_tile_end(&settings) == OV_CELL_BASE + 4);

    CHECK(strcmp(pre_overhaul_tile_code(TILE_WATER), "Wt") == 0);
    CHECK(strcmp(pre_overhaul_tile_display_name(TILE_CELL), "Fuel cell") == 0);
    CHECK(pre_overhaul_tile_rgb(TILE_AIR)[0] == 255U);
    CHECK(strcmp(pre_overhaul_tile_code(-1), "??") == 0);
    CHECK(strcmp(overhaul_tile_name(OV_AIR), "air") == 0);
    CHECK(strcmp(overhaul_tile_code(OV_WATER), "Wt") == 0);
    return 0;
}

static int test_rng(void) {
    Pcg32 first = {};
    Pcg32 second = {};
    pcg32_seed(&first, UINT64_C(42), UINT64_C(54));
    pcg32_seed(&second, UINT64_C(42), UINT64_C(54));

    for (size_t i = 0U; i < 128U; ++i)
        CHECK(pcg32_next(&first) == pcg32_next(&second));
    for (size_t i = 0U; i < 128U; ++i)
        CHECK(pcg32_bounded(&first, 17U) < 17U);
    CHECK(pcg32_bounded(&first, 0U) == 0U);
    CHECK(pcg32_unit(&first) >= 0.0 && pcg32_unit(&first) < 1.0);
    return 0;
}

static int test_samples(void) {
    Settings settings;
    test_settings(&settings);

    Sample source = {};
    Sample copy = {};
    CHECK(sample_init(&source, &settings) == 0);
    CHECK(sample_init(&copy, &settings) == 0);
    CHECK(source.state[0] == TILE_AIR);

    source.state[13] = TILE_CELL;
    source.value.power = 123.5;
    source.value.invalid_tiles = malloc(sizeof(*source.value.invalid_tiles));
    CHECK(source.value.invalid_tiles != nullptr);
    source.value.invalid_tiles[0] = (Coord){.x = 1, .y = 1, .z = 1};
    source.value.invalid_count = 1U;
    source.value.invalid_capacity = 1U;

    CHECK(sample_copy(&copy, &source, &settings) == 0);
    CHECK(copy.state[13] == TILE_CELL);
    CHECK(copy.value.power == 123.5);
    CHECK(copy.value.invalid_count == 1U);
    CHECK(copy.value.invalid_tiles != source.value.invalid_tiles);
    CHECK(copy.value.invalid_tiles[0].x == 1);

    sample_destroy(&copy);
    sample_destroy(&source);
    return 0;
}

static int test_evaluator(Algorithm algorithm) {
    Settings settings;
    test_settings(&settings);
    settings.algorithm = algorithm;
    CHECK(settings_validate(&settings, nullptr, 0U) == 0);

    const size_t volume = (size_t)settings.size_x *
        (size_t)settings.size_y * (size_t)settings.size_z;
    int state[27];
    for (size_t i = 0U; i < volume; ++i)
        state[i] = settings_tile_air(&settings);

    Evaluator *evaluator = nullptr;
    CHECK(evaluator_create(&evaluator, &settings) == 0);
    Evaluation result = {};
    CHECK(evaluator_run(evaluator, state, &result) == 0);
    CHECK(result.invalid_count == 0U);
    CHECK(result.n_functional_blocks == 0);
    CHECK(result.heat == 0.0);
    CHECK(result.cooling == 0.0);

    evaluation_destroy(&result);
    evaluator_destroy(evaluator);
    return 0;
}

static int test_efficiency_to_power_switch(void) {
    Settings settings;
    test_settings(&settings);
    settings.goal = GOAL_EFFICIENCY;

    Opt *opt = nullptr;
    CHECK(opt_init_heuristic(&opt, &settings, UINT64_C(1234), HEURISTIC_SA) == 0);
    const OptStatus before = opt_get_status(opt);
    const double efficiency_floor = before.best->value.efficiency;
    CHECK(isfinite(efficiency_floor));

    CHECK(opt_switch_to_power(opt, &settings) == 0);
    CHECK(settings.goal == GOAL_POWER);
    const OptStatus switched = opt_get_status(opt);
    CHECK(switched.power_mode);
    CHECK(switched.efficiency_floor == efficiency_floor);
    CHECK(switched.best->value.efficiency >= efficiency_floor);
    CHECK(opt_switch_to_power(opt, &settings) != 0);

    for (int i = 0; i < 8; ++i) {
        CHECK(opt_step(opt, nullptr) == 0);
        const OptStatus status = opt_get_status(opt);
        CHECK(status.best->value.efficiency >= efficiency_floor);
    }
    opt_destroy(opt);
    return 0;
}

int main(void) {
    if (test_settings_and_tiles() || test_rng() || test_samples() ||
        test_evaluator(ALGORITHM_PRE_OVERHAUL) ||
        test_evaluator(ALGORITHM_OVERHAUL) ||
        test_efficiency_to_power_switch())
        return 1;

    (void)puts("core tests passed");
    return 0;
}
