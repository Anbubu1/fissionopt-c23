#pragma once

#include "settings.h"

#include <stdio.h>

[[nodiscard]] int load_ini_file(const char *path, Settings *settings,
    char *error, size_t error_size);
[[nodiscard]] int load_ini_file_for_algorithm(const char *path,
    Settings *settings, bool algorithm_override_set,
    Algorithm algorithm_override, char *error, size_t error_size);
[[nodiscard]] int settings_set_fuel_type(Settings *settings,
    const char *fuel_type, char *error, size_t error_size);
[[nodiscard]] int settings_set_cooling_preset(Settings *settings,
    const char *preset, char *error, size_t error_size);
size_t fuel_preset_count(void);
const char *fuel_preset_at(size_t index, double *power, double *heat);
size_t cooling_preset_count(void);
const char *cooling_preset_at(size_t index, const double **rates);
void print_fuel_types(FILE *stream);
void print_fuel_types_for_algorithm(FILE *stream, Algorithm algorithm);
void print_all_fuel_types(FILE *stream);
void print_cooling_presets(FILE *stream);
void print_ini_template(FILE *stream);
void print_ini_template_for_algorithm(FILE *stream, Algorithm algorithm);
