#include "config_internal.h"
#include "tile.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>

typedef struct {
    const char *name;
    double efficiency;
    int criticality;
    int heat;
    bool self_priming;
} OverhaulFuelPreset;

static const OverhaulFuelPreset overhaul_fuel_presets[] = {
#include "o_fuel_presets.inc"
};

static bool parse_int(const char *value, int *out) {
    errno = 0;
    char *end = nullptr;
    const long x = strtol(value, &end, 10);
    if (errno || end == value || *end != '\0' || x < INT32_MIN || x > INT32_MAX) return false;
    *out = (int)x;
    return true;
}

static bool parse_double(const char *value, double *out) {
    errno = 0;
    char *end = nullptr;
    const double x = strtod(value, &end);
    if (errno || end == value || *end != '\0' || !isfinite(x)) return false;
    *out = x;
    return true;
}

static bool parse_bool(const char *value, bool *out) {
    if (!strcasecmp(value, "true") || !strcasecmp(value, "yes") ||
        !strcmp(value, "1") || !strcasecmp(value, "on")) {
        *out = true;
        return true;
    }
    if (!strcasecmp(value, "false") || !strcasecmp(value, "no") ||
        !strcmp(value, "0") || !strcasecmp(value, "off")) {
        *out = false;
        return true;
    }
    return false;
}

static int overhaul_tile_from_name(const char *name) {
    for (int tile = 0; tile < OV_AIR; ++tile)
        if (!strcasecmp(name, overhaul_tile_name(tile))) return tile;
    return -1;
}

int settings_set_overhaul_fuel_type(Settings *settings, const char *fuel_type,
        char *error, size_t error_size) {
    if (!settings || !fuel_type || !fuel_type[0]) {
        if (error && error_size)
            (void)snprintf(error, error_size, "fuel type must be a non-empty Overhaul preset name");
        return -1;
    }
    for (size_t i = 0; i < sizeof(overhaul_fuel_presets) / sizeof(overhaul_fuel_presets[0]); ++i) {
        const OverhaulFuelPreset *preset = &overhaul_fuel_presets[i];
        if (!strcasecmp(fuel_type, preset->name)) {
            OverhaulFuel *fuel = &settings->overhaul_fuels[0];
            fuel->efficiency = preset->efficiency;
            fuel->criticality = preset->criticality;
            fuel->heat = preset->heat;
            fuel->self_priming = preset->self_priming;
            if (error && error_size) error[0] = '\0';
            return 0;
        }
    }
    if (error && error_size)
        (void)snprintf(error, error_size, "unknown Overhaul fuel type '%s'", fuel_type);
    return -1;
}

void print_overhaul_fuel_types(FILE *stream) {
    if (!stream) return;
    (void)fputs("Valid Overhaul fuel types (name: efficiency, criticality, heat, self-priming):\n", stream);
    for (size_t i = 0; i < sizeof(overhaul_fuel_presets) / sizeof(overhaul_fuel_presets[0]); ++i) {
        const OverhaulFuelPreset *preset = &overhaul_fuel_presets[i];
        (void)fprintf(stream, "  %-20s %.10g, %d, %d, %s\n",
            preset->name, preset->efficiency, preset->criticality, preset->heat,
            preset->self_priming ? "yes" : "no");
    }
}

static void set_error(char *error, size_t error_size, const char *message) {
    if (error && error_size)
        (void)snprintf(error, error_size, "%s", message);
}

int overhaul_config_handler(Settings *s, const char *section, const char *name,
        const char *value, char *error, size_t error_size) {
    int iv = 0;
    double dv = 0.0;
    bool bv = false;

    if (!strcasecmp(section, "overhaul")) {
        if (!strcasecmp(name, "fuel_count")) {
            if (!parse_int(value, &iv) || iv < 1 || iv > FISSION_MAX_OVERHAUL_FUELS) {
                set_error(error, error_size, "expected a positive integer within the 16-fuel limit");
                return -1;
            }
            s->overhaul_fuel_count = iv;
            return 0;
        }
        if (!strcasecmp(name, "controllable")) {
            if (!parse_bool(value, &bv)) {
                set_error(error, error_size, "expected a boolean");
                return -1;
            }
            s->overhaul_controllable = bv;
            return 0;
        }
        if (!strcasecmp(name, "goal")) {
            if (!strcasecmp(value, "output") || !strcasecmp(value, "power")) s->goal = GOAL_POWER;
            else if (!strcasecmp(value, "fuel-use") || !strcasecmp(value, "breeder")) s->goal = GOAL_BREEDER;
            else if (!strcasecmp(value, "efficiency")) s->goal = GOAL_EFFICIENCY;
            else if (!strcasecmp(value, "irradiation")) s->goal = GOAL_IRRADIATION;
            else {
                set_error(error, error_size, "expected output, fuel-use, efficiency, or irradiation");
                return -1;
            }
            return 0;
        }
        if (!strncasecmp(name, "fuel_", 5)) {
            const char *cursor = name + 5;
            char *end = nullptr;
            errno = 0;
            const long fuel_index = strtol(cursor, &end, 10);
            if (errno || end == cursor || fuel_index < 0 ||
                fuel_index >= FISSION_MAX_OVERHAUL_FUELS || *end != '_') {
                set_error(error, error_size,
                    "expected fuel_N_efficiency, fuel_N_limit, fuel_N_criticality, fuel_N_heat, or fuel_N_self_priming");
                return -1;
            }
            OverhaulFuel *fuel = &s->overhaul_fuels[fuel_index];
            const char *field = end + 1;
            if (!strcasecmp(field, "efficiency")) {
                if (!parse_double(value, &dv) || dv <= 0.0) {
                    set_error(error, error_size, "expected a positive finite number");
                    return -1;
                }
                fuel->efficiency = dv;
            } else if (!strcasecmp(field, "limit")) {
                if (!parse_int(value, &iv) || iv < -1) {
                    set_error(error, error_size, "expected -1 or a non-negative integer");
                    return -1;
                }
                fuel->limit = iv;
            } else if (!strcasecmp(field, "criticality")) {
                if (!parse_int(value, &iv) || iv <= 0) {
                    set_error(error, error_size, "expected a positive integer");
                    return -1;
                }
                fuel->criticality = iv;
            } else if (!strcasecmp(field, "heat")) {
                if (!parse_int(value, &iv) || iv <= 0) {
                    set_error(error, error_size, "expected a positive integer");
                    return -1;
                }
                fuel->heat = iv;
            } else if (!strcasecmp(field, "self_priming")) {
                if (!parse_bool(value, &bv)) {
                    set_error(error, error_size, "expected a boolean");
                    return -1;
                }
                fuel->self_priming = bv;
            } else {
                set_error(error, error_size, "unknown fuel field");
                return -1;
            }
            return 0;
        }
        if (!strcasecmp(name, "source_cf252_limit") ||
            !strcasecmp(name, "source_po_be_limit") ||
            !strcasecmp(name, "source_ra_be_limit")) {
            if (!parse_int(value, &iv) || iv < -1) {
                set_error(error, error_size, "expected -1 or a non-negative integer");
                return -1;
            }
            const int source = !strcasecmp(name, "source_cf252_limit") ? 0 :
                (!strcasecmp(name, "source_po_be_limit") ? 1 : 2);
            s->overhaul_source_limit[source] = iv;
            return 0;
        }
        set_error(error, error_size, "unknown Overhaul setting");
        return -1;
    }

    if (!strcasecmp(section, "overhaul_limits")) {
        const int tile = overhaul_tile_from_name(name);
        if (tile < 0) {
            set_error(error, error_size, "unknown Overhaul block name");
            return -1;
        }
        if (!parse_int(value, &iv) || iv < -1) {
            set_error(error, error_size, "expected -1 or a non-negative integer");
            return -1;
        }
        s->limit[tile] = iv;
        return 0;
    }

    set_error(error, error_size, "unsupported Overhaul section");
    return -1;
}

void print_overhaul_ini_template(FILE *stream) {
    (void)fputs(
        "; NuclearCraft: Overhauled fission interior ruleset.\n"
        "; Fuel efficiency is a multiplier (1.25 = 125%); heat and criticality are per fuel.\n"
        "; Source types: Cf-252, Po-Be and Ra-Be. -1 means unlimited.\n\n"
        "[core]\n"
        "algorithm = overhaul\n"
        "size_x = 7\nsize_y = 7\nsize_z = 7\n"
        "; Mirror mutations across each interior axis.\n"
        "sym_x = true\nsym_y = true\nsym_z = true\n\n"
        "[overhaul]\n"
        "; Objective: output, fuel-use, efficiency, or irradiation.\n"
        "goal = output\n"
        "; Require a reactor that can be shut down.\n"
        "controllable = false\n"
        "fuel_count = 1\n"
        "fuel_0_efficiency = 1.25\n"
        "fuel_0_limit = -1\n"
        "fuel_0_criticality = 234\n"
        "fuel_0_heat = 40\n"
        "fuel_0_self_priming = false\n"
        "source_cf252_limit = -1\nsource_po_be_limit = 0\nsource_ra_be_limit = 0\n\n"
        "[overhaul_limits]\n"
        "; Overhaul heat sinks, moderators, reflectors, shields, irradiators and conductors.\n"
        "; -1 = unlimited, 0 = disabled.\n"
        "water = -1\niron = -1\nredstone = -1\nquartz = -1\nobsidian = -1\nnether_brick = -1\n"
        "glowstone = -1\nlapis = -1\ngold = -1\nprismarine = -1\nsea_lantern = -1\nend_stone = -1\n"
        "purpur = -1\ndiamond = -1\nemerald = -1\ncopper = -1\ntin = -1\nlead = -1\nboron = -1\n"
        "lithium = -1\nmagnesium = -1\nmanganese = -1\naluminum = -1\nsilver = -1\nfluorite = -1\n"
        "villiaumite = -1\ncobalt = -1\narsenic = -1\nniobium = -1\nhelium = -1\nenderium = -1\nchromium = -1\n"
        "moderator_1 = -1\nmoderator_2 = -1\nmoderator_3 = -1\nreflector_1 = -1\nreflector_2 = -1\n"
        "shield = -1\nirradiator = -1\nconductor = -1\n", stream);
}
