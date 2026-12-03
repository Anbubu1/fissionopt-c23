#pragma once

#include "config.h"

/* Cross-ruleset helpers shared only by the INI parser implementations. */
[[nodiscard]] int settings_set_overhaul_fuel_type(Settings *settings,
    const char *fuel_type, char *error, size_t error_size);
void print_overhaul_fuel_types(FILE *stream);
void print_overhaul_ini_template(FILE *stream);
[[nodiscard]] int overhaul_config_handler(Settings *settings,
    const char *section, const char *name, const char *value,
    char *error, size_t error_size);
