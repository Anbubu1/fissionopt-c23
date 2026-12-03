#pragma once

#include "fission_types.h"

const char *algorithm_name(Algorithm algorithm);

void settings_defaults(Settings *settings);
[[nodiscard]] int settings_set_algorithm(Settings *settings, const char *algorithm,
    char *error, size_t error_size);
int settings_overhaul_tile_end(const Settings *settings);
int settings_tile_air(const Settings *settings);
[[nodiscard]] int settings_validate(const Settings *settings,
    char *error, size_t error_size);
