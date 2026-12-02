#include "fission.h"
#include "platform.h"

#include "ini.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static const double default_rates[TILE_CELL] = {
    60, 90, 90, 120, 130, 120, 150, 140, 120, 160, 80, 160, 80, 120, 110,
    150, 3200, 3000, 4800, 4000, 2800, 7000, 6600, 5400, 6400, 2400, 3600, 2600, 3000, 3600
};

static const double e2e_rates[TILE_CELL] = {
    20, 80, 80, 120, 120, 100, 120, 120, 140, 140, 60, 140, 60, 80, 100,
    50, 1000, 1500, 1750, 2000, 2250, 3500, 3300, 2750, 3250, 1700, 2750, 1125, 1250, 2000
};

static const double po3_rates[TILE_CELL] = {
    40, 160, 160, 240, 240, 200, 240, 240, 280, 800, 120, 280, 120, 160, 200,
    50, 1600, 20000, 4000, 2700, 3200, 3500, 3300, 2700, 3200, 1200, 1800, 1300, 1500, 1800
};

typedef struct {
    const char *name;
    const double *rates;
    const char *description;
} CoolingPreset;

static const CoolingPreset cooling_presets[] = {
    {"default", default_rates, "Default cooling rates"},
    {"e2e", e2e_rates, "E2E cooling rates"},
    {"po3", po3_rates, "PO3 cooling rates"}
};

typedef struct {
    const char *name;
    double power;
    double heat;
} FuelPreset;

static const FuelPreset fuel_presets[] = {
#include "po_fuel_presets.inc"
};

int settings_set_fuel_type(Settings *settings, const char *fuel_type, char *error, size_t error_size) {
    if (!settings || !fuel_type || !fuel_type[0]) {
        if (error && error_size) (void)snprintf(error, error_size, "fuel type must be a non-empty preset name");
        return -1;
    }
    for (size_t i = 0; i < sizeof(fuel_presets) / sizeof(fuel_presets[0]); ++i) {
        if (!strcasecmp(fuel_type, fuel_presets[i].name)) {
            settings->fuel_base_power = fuel_presets[i].power;
            settings->fuel_base_heat = fuel_presets[i].heat;
            if (error && error_size) error[0] = '\0';
            return 0;
        }
    }
    if (error && error_size) (void)snprintf(error, error_size, "unknown fuel type '%s'", fuel_type);
    return -1;
}

void print_fuel_types(FILE *stream) {
    if (!stream) return;
    (void)fputs("Valid fuel types (name: base power, base heat):\n", stream);
    for (size_t i = 0; i < sizeof(fuel_presets) / sizeof(fuel_presets[0]); ++i) {
        (void)fprintf(stream, "  %-24s %.10g, %.10g\n",
            fuel_presets[i].name, fuel_presets[i].power, fuel_presets[i].heat);
    }
}

size_t fuel_preset_count(void) {
    return sizeof(fuel_presets) / sizeof(fuel_presets[0]);
}

const char *fuel_preset_at(size_t index, double *power, double *heat) {
    if (index >= fuel_preset_count()) return nullptr;
    if (power) *power = fuel_presets[index].power;
    if (heat) *heat = fuel_presets[index].heat;
    return fuel_presets[index].name;
}

size_t cooling_preset_count(void) {
    return sizeof(cooling_presets) / sizeof(cooling_presets[0]);
}

const char *cooling_preset_at(size_t index, const double **rates) {
    if (index >= cooling_preset_count()) return nullptr;
    if (rates) *rates = cooling_presets[index].rates;
    return cooling_presets[index].name;
}

int settings_set_cooling_preset(Settings *settings, const char *preset, char *error, size_t error_size) {
    if (!settings || !preset || !preset[0])
        return 0;
    for (size_t i = 0; i < sizeof(cooling_presets) / sizeof(cooling_presets[0]); ++i) {
        if (!strcasecmp(preset, cooling_presets[i].name)) {
            memcpy(settings->cooling_rates, cooling_presets[i].rates, sizeof(settings->cooling_rates));
            if (error && error_size) error[0] = '\0';
            return 0;
        }
    }
    if (error && error_size) (void)snprintf(error, error_size, "unknown cooling preset '%s'", preset);
    return -1;
}

void print_cooling_presets(FILE *stream) {
    if (!stream) return;
    (void)fputs("Valid cooling presets:\n", stream);
    for (size_t i = 0; i < sizeof(cooling_presets) / sizeof(cooling_presets[0]); ++i) {
        (void)fprintf(stream, "  %-8s %s\n", cooling_presets[i].name, cooling_presets[i].description);
    }
}

typedef struct {
    Settings *settings;
    char error[256];
} IniContext;

static void set_error(IniContext *ctx, const char *section, const char *name, const char *why) {
    (void)snprintf(ctx->error, sizeof(ctx->error), "[%s] %s: %s", section, name, why);
}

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
    if (!strcasecmp(value, "true") || !strcasecmp(value, "yes") || !strcmp(value, "1") || !strcasecmp(value, "on")) {
        *out = true;
        return true;
    }
    if (!strcasecmp(value, "false") || !strcasecmp(value, "no") || !strcmp(value, "0") || !strcasecmp(value, "off")) {
        *out = false;
        return true;
    }
    return false;
}

static int tile_from_name(const char *name) {
    for (int tile = 0; tile < TILE_AIR; ++tile) {
        if (!strcmp(name, tile_name(tile))) return tile;
    }
    return -1;
}

static int overhaul_tile_from_name(const char *name) {
    for (int tile = 0; tile < OV_AIR; ++tile)
        if (!strcasecmp(name, overhaul_tile_name(tile))) return tile;
    return -1;
}

static int config_handler(void *user, const char *section, const char *name, const char *value) {
    IniContext *ctx = user;
    Settings *s = ctx->settings;
    int iv = 0;
    double dv = 0.0;
    bool bv = false;

    if (!strcasecmp(section, "core")) {
        if (!strcasecmp(name, "algorithm")) {
            char algorithm_error[160];
            if (settings_set_algorithm(s, value, algorithm_error, sizeof(algorithm_error))) {
                set_error(ctx, section, name, algorithm_error);
                return 0;
            }
            return 1;
        }
        if (!strcasecmp(name, "size_x") || !strcasecmp(name, "size_y") || !strcasecmp(name, "size_z")) {
            if (!parse_int(value, &iv) || iv <= 0) { set_error(ctx, section, name, "expected a positive integer"); return 0; }
            if (!strcasecmp(name, "size_x")) s->size_x = iv;
            else if (!strcasecmp(name, "size_y")) s->size_y = iv;
            else s->size_z = iv;
            return 1;
        }
        if (!strcasecmp(name, "fuel_base_power") || !strcasecmp(name, "fuel_base_heat")) {
            if (!parse_double(value, &dv) || dv <= 0.0) { set_error(ctx, section, name, "expected a finite positive number"); return 0; }
            if (!strcasecmp(name, "fuel_base_power")) s->fuel_base_power = dv;
            else s->fuel_base_heat = dv;
            return 1;
        }
        if (!strcasecmp(name, "ensure_active_cooler_accessible") || !strcasecmp(name, "ensure_heat_neutral") ||
            !strcasecmp(name, "sym_x") || !strcasecmp(name, "sym_y") || !strcasecmp(name, "sym_z")) {
            if (!parse_bool(value, &bv)) { set_error(ctx, section, name, "expected true/false, yes/no, on/off, or 1/0"); return 0; }
            if (!strcasecmp(name, "ensure_active_cooler_accessible")) s->ensure_active_cooler_accessible = bv;
            else if (!strcasecmp(name, "ensure_heat_neutral")) s->ensure_heat_neutral = bv;
            else if (!strcasecmp(name, "sym_x")) s->sym_x = bv;
            else if (!strcasecmp(name, "sym_y")) s->sym_y = bv;
            else if (!strcasecmp(name, "sym_z")) s->sym_z = bv;
            return 1;
        }
        if (!strcasecmp(name, "goal")) {
            if (!strcasecmp(value, "power")) s->goal = GOAL_POWER;
            else if (!strcasecmp(value, "breeder")) s->goal = GOAL_BREEDER;
            else if (!strcasecmp(value, "efficiency")) s->goal = GOAL_EFFICIENCY;
            else { set_error(ctx, section, name, "expected power, breeder, or efficiency"); return 0; }
            return 1;
        }
        set_error(ctx, section, name, "unknown core setting");
        return 0;
    }

    if (!strcasecmp(section, "overhaul")) {
        if (!strcasecmp(name, "fuel_count")) {
            if (!parse_int(value, &iv) || iv < 1 || iv > FISSION_MAX_OVERHAUL_FUELS) {
                set_error(ctx, section, name, "expected a positive integer within the 16-fuel limit");
                return 0;
            }
            s->overhaul_fuel_count = iv;
            return 1;
        }
        if (!strcasecmp(name, "controllable")) {
            if (!parse_bool(value, &bv)) { set_error(ctx, section, name, "expected a boolean"); return 0; }
            s->overhaul_controllable = bv;
            return 1;
        }
        if (!strcasecmp(name, "goal")) {
            if (!strcasecmp(value, "output") || !strcasecmp(value, "power")) s->goal = GOAL_POWER;
            else if (!strcasecmp(value, "fuel-use") || !strcasecmp(value, "breeder")) s->goal = GOAL_BREEDER;
            else if (!strcasecmp(value, "efficiency")) s->goal = GOAL_EFFICIENCY;
            else if (!strcasecmp(value, "irradiation")) s->goal = GOAL_IRRADIATION;
            else { set_error(ctx, section, name, "expected output, fuel-use, efficiency, or irradiation"); return 0; }
            return 1;
        }
        if (!strncasecmp(name, "fuel_", 5)) {
            const char *cursor = name + 5;
            char *end = nullptr;
            const long fuel_index = strtol(cursor, &end, 10);
            if (end == cursor || fuel_index < 0 || fuel_index >= FISSION_MAX_OVERHAUL_FUELS || *end != '_') {
                set_error(ctx, section, name, "expected fuel_N_efficiency, fuel_N_limit, fuel_N_criticality, fuel_N_heat, or fuel_N_self_priming");
                return 0;
            }
            OverhaulFuel *fuel = &s->overhaul_fuels[fuel_index];
            const char *field = end + 1;
            if (!strcasecmp(field, "efficiency")) {
                if (!parse_double(value, &dv) || dv <= 0.0) { set_error(ctx, section, name, "expected a positive finite number"); return 0; }
                fuel->efficiency = dv;
            } else if (!strcasecmp(field, "limit")) {
                if (!parse_int(value, &iv) || iv < -1) { set_error(ctx, section, name, "expected -1 or a non-negative integer"); return 0; }
                fuel->limit = iv;
            } else if (!strcasecmp(field, "criticality")) {
                if (!parse_int(value, &iv) || iv <= 0) { set_error(ctx, section, name, "expected a positive integer"); return 0; }
                fuel->criticality = iv;
            } else if (!strcasecmp(field, "heat")) {
                if (!parse_int(value, &iv) || iv <= 0) { set_error(ctx, section, name, "expected a positive integer"); return 0; }
                fuel->heat = iv;
            } else if (!strcasecmp(field, "self_priming")) {
                if (!parse_bool(value, &bv)) { set_error(ctx, section, name, "expected a boolean"); return 0; }
                fuel->self_priming = bv;
            } else { set_error(ctx, section, name, "unknown fuel field"); return 0; }
            return 1;
        }
        if (!strcasecmp(name, "source_cf252_limit") || !strcasecmp(name, "source_po_be_limit") ||
            !strcasecmp(name, "source_ra_be_limit")) {
            if (!parse_int(value, &iv) || iv < -1) { set_error(ctx, section, name, "expected -1 or a non-negative integer"); return 0; }
            const int source = !strcasecmp(name, "source_cf252_limit") ? 0 :
                (!strcasecmp(name, "source_po_be_limit") ? 1 : 2);
            s->overhaul_source_limit[source] = iv;
            return 1;
        }
        set_error(ctx, section, name, "unknown Overhaul setting");
        return 0;
    }

    if (!strcasecmp(section, "overhaul_limits")) {
        const int tile = overhaul_tile_from_name(name);
        if (tile < 0) { set_error(ctx, section, name, "unknown Overhaul block name"); return 0; }
        if (!parse_int(value, &iv) || iv < -1) { set_error(ctx, section, name, "expected -1 or a non-negative integer"); return 0; }
        s->limit[tile] = iv;
        return 1;
    }

    if (!strcasecmp(section, "neural_net")) {
        if (!strcasecmp(name, "use_neural_net")) {
            if (!parse_bool(value, &bv)) { set_error(ctx, section, name, "expected true/false, yes/no, on/off, or 1/0"); return 0; }
            s->use_neural_net = bv;
            return 1;
        }
        set_error(ctx, section, name, "unknown neural-network setting");
        return 0;
    }

    if (!strcasecmp(section, "limits")) {
        const int tile = tile_from_name(name);
        if (tile < 0) { set_error(ctx, section, name, "unknown tile name"); return 0; }
        if (!parse_int(value, &iv) || iv < -1) { set_error(ctx, section, name, "expected -1 (unlimited) or a non-negative integer"); return 0; }
        s->limit[tile] = iv;
        return 1;
    }

    if (!strcasecmp(section, "cooling")) {
        const int tile = tile_from_name(name);
        if (tile < 0 || tile >= TILE_CELL) { set_error(ctx, section, name, "expected a cooler tile name"); return 0; }
        if (!parse_double(value, &dv) || dv < 0.0) { set_error(ctx, section, name, "expected a finite non-negative number"); return 0; }
        s->cooling_rates[tile] = dv;
        return 1;
    }

    if (!strcasecmp(section, "heuristics")) {
        if (!strcasecmp(name, "sa_calibration_samples") ||
            !strcasecmp(name, "sa_acceptance_window") ||
            !strcasecmp(name, "tabu_candidates") ||
            !strcasecmp(name, "tabu_min_tenure") ||
            !strcasecmp(name, "tabu_max_tenure")) {
            if (!parse_int(value, &iv)) { set_error(ctx, section, name, "expected an integer"); return 0; }
            if (!strcasecmp(name, "sa_calibration_samples")) s->sa_calibration_samples = iv;
            else if (!strcasecmp(name, "sa_acceptance_window")) s->sa_acceptance_window = iv;
            else if (!strcasecmp(name, "tabu_candidates")) s->tabu_candidates = iv;
            else if (!strcasecmp(name, "tabu_min_tenure")) s->tabu_min_tenure = iv;
            else s->tabu_max_tenure = iv;
            return 1;
        }
        if (!parse_double(value, &dv)) { set_error(ctx, section, name, "expected a finite number"); return 0; }
        if (!strcasecmp(name, "init_min_occupancy")) s->init_min_occupancy = dv;
        else if (!strcasecmp(name, "init_max_occupancy")) s->init_max_occupancy = dv;
        else if (!strcasecmp(name, "init_cooler_weight")) s->init_cooler_weight = dv;
        else if (!strcasecmp(name, "init_cell_weight")) s->init_cell_weight = dv;
        else if (!strcasecmp(name, "init_moderator_weight")) s->init_moderator_weight = dv;
        else if (!strcasecmp(name, "mga_novelty_weight")) s->mga_novelty_weight = dv;
        else if (!strcasecmp(name, "sa_target_acceptance")) s->sa_target_acceptance = dv;
        else { set_error(ctx, section, name, "unknown heuristic setting"); return 0; }
        return 1;
    }

    set_error(ctx, section, name, "unknown section (use core, overhaul, overhaul_limits, neural_net, limits, cooling, or heuristics)");
    return 0;
}

void print_ini_template(FILE *stream) {
    (void)fputs(
        "; FissionOpt configuration. Select pre-overhaul or Overhaul with [core] algorithm or --algorithm.\n"
        "; Fuel base power/heat are the values displayed in the NuclearCraft fuel tooltip.\n"
        "; This example uses the default TBU fuel and default cooling-rate preset.\n\n"
        "[core]\n"
        "algorithm = pre-overhaul\n"
        "; Minecraft-style axes: X = rows, Y = vertical layers (height), Z = columns.\n"
        "; size_x counts rows, size_y counts layers, and size_z counts columns.\n"
        "size_x = 7\n"
        "size_y = 7\n"
        "size_z = 7\n"
        "; Example TBU fuel: base power 60 RF/t and base heat 18 H/t.\n"
        "fuel_base_power = 60\n"
        "fuel_base_heat = 18\n"
        "; Active coolers must have a path through air / their own cooler type to\n"
        "; the exterior casing.\n"
        "ensure_active_cooler_accessible = true\n"
        "; Reject designs whose heat production exceeds cooling.\n"
        "ensure_heat_neutral = true\n"
        "; Optimization objective: power, breeder, or efficiency.\n"
        "goal = power\n"
        "; Mirror mutations across the selected reactor axes. Forcing symmetry will almost always result in a better reactor.\n"
        "sym_x = true\n"
        "sym_y = true\n"
        "sym_z = true\n\n"
        "[neural_net]\n"
        "; Enable neural-network guidance for the MLP heuristic only; SA, MGA, and Tabu ignore this setting.\n"
        "; When enabled, MLP allocates the network and a replay pool holding up to 1,000,000 feature vectors\n"
        "; (up to 82 features each). Set false to run MLP without neural-network guidance or those allocations.\n"
        "use_neural_net = true\n\n"
        "[heuristics]\n"
        "; Initial layout density is sampled uniformly between these physical occupancy fractions.\n"
        "init_min_occupancy = 0.40\n"
        "init_max_occupancy = 0.80\n"
        "; Relative tile-family weights used by random initialization.\n"
        "init_cooler_weight = 0.55\n"
        "init_cell_weight = 0.225\n"
        "init_moderator_weight = 0.225\n"
        "; MGA selection weight assigned to nearest-neighbour novelty (fitness gets the remainder).\n"
        "mga_novelty_weight = 0.20\n"
        "; SA proposal calibration and rolling acceptance controller.\n"
        "sa_target_acceptance = 0.28\n"
        "sa_calibration_samples = 48\n"
        "sa_acceptance_window = 256\n"
        "; Tabu candidate-list size and randomized tenure bounds.\n"
        "tabu_candidates = 8\n"
        "tabu_min_tenure = 7\n"
        "tabu_max_tenure = 19\n\n"
        "[limits]\n"
        "; Maximum counts. -1 means unlimited; 0 prohibits a tile. These are\n"
        "; per-physical-block limits, so symmetry is accounted for automatically.\n"
        "water = -1\nredstone = -1\nquartz = -1\ngold = -1\nglowstone = -1\n"
        "lapis = -1\ndiamond = -1\nhelium = -1\nenderium = -1\ncryotheum = -1\n"
        "iron = -1\nemerald = -1\ncopper = -1\ntin = -1\nmagnesium = -1\n"
        "active_water = -1\nactive_redstone = -1\nactive_quartz = -1\nactive_gold = -1\nactive_glowstone = -1\n"
        "active_lapis = -1\nactive_diamond = -1\nactive_helium = -1\nactive_enderium = -1\nactive_cryotheum = -1\n"
        "active_iron = -1\nactive_emerald = -1\nactive_copper = -1\nactive_tin = -1\nactive_magnesium = -1\n"
        "fuel_cell = -1\nmoderator = -1\n\n"
        "[cooling]\n"
        "; Cooling rates in H/t. The active_* keys configure active cooler variants.\n"
        "water = 60\nredstone = 90\nquartz = 90\ngold = 120\nglowstone = 130\n"
        "lapis = 120\ndiamond = 150\nhelium = 140\nenderium = 120\ncryotheum = 160\n"
        "iron = 80\nemerald = 160\ncopper = 80\ntin = 120\nmagnesium = 110\n"
        "active_water = 150\nactive_redstone = 3200\nactive_quartz = 3000\nactive_gold = 4800\nactive_glowstone = 4000\n"
        "active_lapis = 2800\nactive_diamond = 7000\nactive_helium = 6600\nactive_enderium = 5400\nactive_cryotheum = 6400\n"
        "active_iron = 2400\nactive_emerald = 3600\nactive_copper = 2600\nactive_tin = 3000\nactive_magnesium = 3600\n\n",
        stream);

}


void print_ini_template_for_algorithm(FILE *stream, Algorithm algorithm) {
    if (algorithm != ALGORITHM_OVERHAUL) {
        print_ini_template(stream);
        return;
    }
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

int load_ini_file_for_algorithm(const char *path, Settings *settings,
        bool algorithm_override_set, Algorithm algorithm_override,
        char *error, size_t error_size) {
    if (!path || !settings) return -1;
    settings_defaults(settings);
    memcpy(settings->cooling_rates, default_rates, sizeof(default_rates));
    IniContext context = {.settings = settings, .error = {0}};
    const int line = ini_parse(path, config_handler, &context);
    if (line < 0) {
        if (error && error_size) (void)snprintf(error, error_size, "cannot open or read INI file '%s'", path);
        return -1;
    }
    if (line > 0) {
        if (error && error_size) (void)snprintf(error, error_size, "INI parse error at line %d%s%s", line,
            context.error[0] ? ": " : "", context.error);
        return -1;
    }
    if (algorithm_override_set) settings->algorithm = algorithm_override;
    if (settings_validate(settings, error, error_size)) return -1;
    return 0;
}

int load_ini_file(const char *path, Settings *settings, char *error, size_t error_size) {
    return load_ini_file_for_algorithm(path, settings, false, ALGORITHM_PRE_OVERHAUL,
        error, error_size);
}
