#include "checkpoint.h"
#include "optimizer_internal.h"
#include "platform.h"

#include <errno.h>
#include <math.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECKPOINT_VERSION 12U

static const unsigned char checkpoint_magic[8] = {'F','I','S','S','I','O','N','\0'};

typedef struct {
    double power_mult, heat_mult, cooling;
    int32_t breed;
    double heat, net_heat, duty_cycle, avg_mult, power, avg_power, avg_breed, efficiency;
} CheckpointEvaluation;

typedef struct {
    int32_t n_episode;
    int32_t n_stage;
    int32_t n_iteration;
    int32_t n_converge;
    int32_t max_converge;
    double infeasibility_penalty;
    double parent_fitness;
    uint8_t inference_failed;
    uint8_t best_changed;
    uint8_t heuristic;
    uint8_t efficiency_floor_enabled;
    double efficiency_floor;
    uint64_t seed;
    double sa_temperature;
    double sa_initial_temperature;
    uint64_t sa_stagnation;
    uint64_t sa_window_steps;
    uint64_t sa_window_accepted;
    double sa_operator_weights[FISSION_SA_OPERATORS];
    uint64_t total_evaluations;
    uint64_t rng_state;
    uint64_t rng_inc;
    uint64_t total_steps;
    uint64_t loss_pos;
    uint64_t loss_count;
    double loss_history[FISSION_LOSS_HISTORY];
} CheckpointMeta;

static int write_exact(FILE *f, const void *p, size_t bytes) {
    return fwrite(p, 1U, bytes, f) == bytes ? 0 : -1;
}

static int read_exact(FILE *f, void *p, size_t bytes) {
    return fread(p, 1U, bytes, f) == bytes ? 0 : -1;
}

int checkpoint_save(const char *path, const Opt *opt, const Settings *settings, char *error, size_t error_size) {
    if (!path || !path[0] || !opt || !settings || !opt->allowed_coords || opt->settings != settings) {
        if (error && error_size) (void)snprintf(error, error_size, "invalid checkpoint arguments");
        return -1;
    }
    const size_t volume = (size_t)settings->size_x * (size_t)settings->size_y * (size_t)settings->size_z;
    if (volume > SIZE_MAX / sizeof(int)) {
        if (error && error_size) (void)snprintf(error, error_size, "state volume is too large to checkpoint");
        return -1;
    }
    const size_t path_len = strlen(path);
    if (path_len > SIZE_MAX - 48U) {
        if (error && error_size) (void)snprintf(error, error_size, "checkpoint path is too long");
        return -1;
    }
    char *temporary = malloc(path_len + 48U);
    if (!temporary) {
        if (error && error_size) (void)snprintf(error, error_size, "out of memory preparing checkpoint path");
        return -1;
    }
    (void)snprintf(temporary, path_len + 48U, "%s.tmp.%ld", path, fission_process_id());
    FILE *f = fopen(temporary, "wb");
    if (!f) {
        if (error && error_size) (void)snprintf(error, error_size, "cannot create checkpoint '%s': %s", temporary, strerror(errno));
        free(temporary);
        return -1;
    }

    const uint32_t version = CHECKPOINT_VERSION;
    const uint8_t has_net = opt->net != nullptr;
    const uint64_t allowed_count = (uint64_t)opt->allowed_count;
    const uint64_t population_count = (uint64_t)opt->population_count;
    CheckpointMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.n_episode = opt->n_episode;
    meta.n_stage = opt->n_stage;
    meta.n_iteration = opt->n_iteration;
    meta.n_converge = opt->n_converge;
    meta.max_converge = opt->max_converge;
    meta.infeasibility_penalty = opt->infeasibility_penalty;
    meta.parent_fitness = opt->parent_fitness;
    meta.inference_failed = (uint8_t)opt->inference_failed;
    meta.best_changed = (uint8_t)opt->best_changed;
    meta.heuristic = (uint8_t)opt->heuristic;
    meta.efficiency_floor_enabled = (uint8_t)opt->efficiency_floor_enabled;
    meta.efficiency_floor = opt->efficiency_floor;
    meta.seed = opt->seed;
    meta.sa_temperature = opt->sa_temperature;
    meta.sa_initial_temperature = opt->sa_initial_temperature;
    meta.sa_stagnation = opt->sa_stagnation;
    meta.sa_window_steps = opt->sa_window_steps;
    meta.sa_window_accepted = opt->sa_window_accepted;
    memcpy(meta.sa_operator_weights, opt->sa_operator_weights,
        sizeof(meta.sa_operator_weights));
    meta.total_evaluations = opt->total_evaluations;
    meta.rng_state = opt->rng.state;
    meta.rng_inc = opt->rng.inc;
    meta.total_steps = opt->total_steps;
    meta.loss_pos = (uint64_t)opt->loss_pos;
    meta.loss_count = (uint64_t)opt->loss_count;
    memcpy(meta.loss_history, opt->loss_history, sizeof(meta.loss_history));
    const Evaluation *best_value = &opt->best.value;
    CheckpointEvaluation best_metrics;
    memset(&best_metrics, 0, sizeof(best_metrics));
    best_metrics.power_mult = best_value->power_mult;
    best_metrics.heat_mult = best_value->heat_mult;
    best_metrics.cooling = best_value->cooling;
    best_metrics.breed = best_value->breed;
    best_metrics.heat = best_value->heat;
    best_metrics.net_heat = best_value->net_heat;
    best_metrics.duty_cycle = best_value->duty_cycle;
    best_metrics.avg_mult = best_value->avg_mult;
    best_metrics.power = best_value->power;
    best_metrics.avg_power = best_value->avg_power;
    best_metrics.avg_breed = best_value->avg_breed;
    best_metrics.efficiency = best_value->efficiency;

    int status = 0;
    if (write_exact(f, checkpoint_magic, sizeof(checkpoint_magic)) ||
        write_exact(f, &version, sizeof(version)) ||
        write_exact(f, settings, sizeof(*settings)) ||
        write_exact(f, &meta, sizeof(meta)) ||
        write_exact(f, &has_net, sizeof(has_net)) ||
        write_exact(f, &allowed_count, sizeof(allowed_count)) ||
        write_exact(f, &population_count, sizeof(population_count)) ||
        write_exact(f, opt->allowed_coords, opt->allowed_count * sizeof(*opt->allowed_coords)))
        status = -1;
    if (!status && opt->heuristic == HEURISTIC_TABU &&
        (write_exact(f, opt->tabu_tile, opt->tabu_capacity * sizeof(*opt->tabu_tile)) ||
         write_exact(f, opt->tabu_until, opt->tabu_capacity * sizeof(*opt->tabu_until))))
        status = -1;
    if (!status && (write_exact(f, opt->parent.limit, sizeof(opt->parent.limit)) ||
        write_exact(f, opt->parent.fuel_limit, sizeof(opt->parent.fuel_limit)) ||
        write_exact(f, opt->parent.source_limit, sizeof(opt->parent.source_limit)) ||
        write_exact(f, opt->parent.state, volume * sizeof(*opt->parent.state)) ||
        write_exact(f, opt->best.limit, sizeof(opt->best.limit)) ||
        write_exact(f, opt->best.fuel_limit, sizeof(opt->best.fuel_limit)) ||
        write_exact(f, opt->best.source_limit, sizeof(opt->best.source_limit)) ||
        write_exact(f, opt->best.state, volume * sizeof(*opt->best.state)) ||
        write_exact(f, &best_metrics, sizeof(best_metrics)))) status = -1;
    if (!status) {
        for (size_t i = 0; i < opt->population_count; ++i) {
            if (write_exact(f, opt->population[i].limit, sizeof(opt->population[i].limit)) ||
                write_exact(f, opt->population[i].fuel_limit, sizeof(opt->population[i].fuel_limit)) ||
                write_exact(f, opt->population[i].source_limit, sizeof(opt->population[i].source_limit)) ||
                write_exact(f, opt->population[i].state, volume * sizeof(*opt->population[i].state))) {
                status = -1;
                break;
            }
        }
    }
    if (!status && has_net && net_save(f, opt->net)) status = -1;
    if (!status && fflush(f)) status = -1;
    if (!status && fission_fsync(f)) status = -1;
    if (fclose(f)) status = -1;
    if (!status && fission_replace_file(temporary, path)) status = -1;
    if (status) {
        const int saved_errno = errno;
        (void)fission_unlink(temporary);
        if (error && error_size) (void)snprintf(error, error_size, "failed to write checkpoint '%s': %s", path, strerror(saved_errno));
    } else if (error && error_size) error[0] = '\0';
    free(temporary);
    return status;
}


static bool sample_limits_match(const Sample *sample, const Settings *settings, size_t volume) {
    int64_t expected[TILE_STORAGE_COUNT];
    int64_t expected_fuel[FISSION_MAX_OVERHAUL_FUELS];
    int64_t expected_source[FISSION_OVERHAUL_SOURCE_TYPES];
    memcpy(expected, settings->limit, sizeof(expected));
    for (int i = 0; i < FISSION_MAX_OVERHAUL_FUELS; ++i)
        expected_fuel[i] = i < settings->overhaul_fuel_count ? settings->overhaul_fuels[i].limit : -1;
    for (int i = 0; i < FISSION_OVERHAUL_SOURCE_TYPES; ++i)
        expected_source[i] = settings->overhaul_source_limit[i];
    const int air = settings_tile_air(settings);
    const int tile_end = settings_overhaul_tile_end(settings);
    for (size_t i = 0; i < volume; ++i) {
        const int tile = sample->state[i];
        if (tile == air) continue;
        if (tile < 0 || tile >= tile_end) return false;
        if (settings->algorithm == ALGORITHM_PRE_OVERHAUL || tile < OV_AIR) {
            --expected[tile];
        } else {
            const int fuel = (tile - OV_CELL_BASE) / 4;
            const int source = (tile - OV_CELL_BASE) % 4;
            if (fuel < 0 || fuel >= settings->overhaul_fuel_count ||
                (settings->overhaul_fuels[fuel].self_priming && source != 0)) return false;
            --expected_fuel[fuel];
            if (source) --expected_source[source - 1];
        }
    }
    const int limit_count = settings->algorithm == ALGORITHM_OVERHAUL ? OV_AIR : TILE_COUNT;
    for (int tile = 0; tile < limit_count; ++tile) {
        if (expected[tile] < INT32_MIN || expected[tile] > INT32_MAX ||
            sample->limit[tile] != (int)expected[tile]) return false;
    }
    if (settings->algorithm == ALGORITHM_OVERHAUL) {
        for (int i = 0; i < FISSION_MAX_OVERHAUL_FUELS; ++i)
            if (expected_fuel[i] < INT32_MIN || expected_fuel[i] > INT32_MAX ||
                sample->fuel_limit[i] != (int)expected_fuel[i]) return false;
        for (int i = 0; i < FISSION_OVERHAUL_SOURCE_TYPES; ++i)
            if (expected_source[i] < INT32_MIN || expected_source[i] > INT32_MAX ||
                sample->source_limit[i] != (int)expected_source[i]) return false;
    }
    return true;
}

int checkpoint_load(const char *path, Opt **out, Settings *settings, char *error, size_t error_size) {
    if (!out || !path || !settings) return -1;
    *out = nullptr;
    Opt *opt = nullptr;
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (error && error_size) (void)snprintf(error, error_size, "cannot open checkpoint '%s': %s", path, strerror(errno));
        return -1;
    }
    unsigned char magic[sizeof(checkpoint_magic)];
    uint32_t version = 0U;
    Settings stored_settings;
    CheckpointMeta meta;
    CheckpointEvaluation best_metrics;
    uint8_t has_net = 0U;
    uint64_t allowed_count = 0U;
    uint64_t population_count = 0U;
    int status = -1;
    if (read_exact(f, magic, sizeof(magic)) || memcmp(magic, checkpoint_magic, sizeof(magic)) ||
        read_exact(f, &version, sizeof(version)) || version != CHECKPOINT_VERSION ||
        read_exact(f, &stored_settings, sizeof(stored_settings)) ||
        read_exact(f, &meta, sizeof(meta)) || read_exact(f, &has_net, sizeof(has_net)) ||
        read_exact(f, &allowed_count, sizeof(allowed_count)) ||
        read_exact(f, &population_count, sizeof(population_count))) {
        if (error && error_size) (void)snprintf(error, error_size, "'%s' is not a supported FissionOpt checkpoint", path);
        goto done;
    }
    char validation[256];
    if (settings_validate(&stored_settings, validation, sizeof(validation))) {
        if (error && error_size) (void)snprintf(error, error_size, "checkpoint contains invalid settings: %s", validation);
        goto done;
    }
    const bool is_mga = (Heuristic)meta.heuristic == HEURISTIC_MGA;
    const bool is_tabu = (Heuristic)meta.heuristic == HEURISTIC_TABU;
    if (has_net > 1U || meta.heuristic > (uint8_t)HEURISTIC_TABU ||
        (bool)has_net != ((Heuristic)meta.heuristic == HEURISTIC_MLP && stored_settings.use_neural_net) ||
        population_count != (is_mga ? FISSION_MGA_POPULATION : 0U) ||
        meta.efficiency_floor_enabled > 1U || !isfinite(meta.efficiency_floor) ||
        (meta.efficiency_floor_enabled &&
            (stored_settings.algorithm != ALGORITHM_PRE_OVERHAUL ||
             stored_settings.goal != GOAL_POWER || meta.efficiency_floor < 0.0)) ||
        (!meta.efficiency_floor_enabled && meta.efficiency_floor != 0.0) ||
        !isfinite(meta.sa_temperature) || meta.sa_temperature < 0.0 ||
        !isfinite(meta.sa_initial_temperature) || meta.sa_initial_temperature < 0.0 ||
        ((Heuristic)meta.heuristic == HEURISTIC_SA &&
            (meta.sa_temperature <= 0.0 || meta.sa_initial_temperature <= 0.0)) ||
        meta.loss_pos >= FISSION_LOSS_HISTORY || meta.loss_count > FISSION_LOSS_HISTORY ||
        meta.sa_window_steps >= (uint64_t)stored_settings.sa_acceptance_window ||
        meta.sa_window_accepted > meta.sa_window_steps ||
        (meta.rng_inc & 1U) == 0U || meta.n_episode < 0 || meta.n_stage < -2 || meta.n_stage > 32 ||
        meta.n_iteration < 0 ||
        ((Heuristic)meta.heuristic == HEURISTIC_MLP &&
            meta.n_iteration > (int)(FISSION_N_POOL * FISSION_N_EPOCH / FISSION_N_MINIBATCH + 1U)) ||
        meta.n_converge < 0 || meta.max_converge <= 0 || meta.n_converge > meta.max_converge ||
        meta.inference_failed > 1U || meta.best_changed > 1U ||
        !isfinite(meta.infeasibility_penalty) || meta.infeasibility_penalty < 0.0 ||
        !isfinite(meta.parent_fitness)) {
        if (error && error_size) (void)snprintf(error, error_size, "checkpoint metadata is inconsistent or invalid");
        goto done;
    }
    for (size_t i = 0; i < FISSION_SA_OPERATORS; ++i) {
        if (!isfinite(meta.sa_operator_weights[i]) || meta.sa_operator_weights[i] <= 0.0) {
            if (error && error_size) (void)snprintf(error, error_size, "checkpoint SA neighbourhood weights are invalid");
            goto done;
        }
    }
    for (size_t i = 0; i < FISSION_LOSS_HISTORY; ++i) {
        if (!isfinite(meta.loss_history[i])) {
            if (error && error_size) (void)snprintf(error, error_size, "checkpoint loss history is invalid");
            goto done;
        }
    }
    *settings = stored_settings;
    if (opt_init_heuristic(&opt, settings, meta.seed, (Heuristic)meta.heuristic)) {
        if (error && error_size) (void)snprintf(error, error_size, "cannot allocate optimizer while loading checkpoint '%s'", path);
        goto done;
    }
    if (meta.max_converge != opt->max_converge ||
        population_count != (uint64_t)opt->population_count) {
        if (error && error_size) (void)snprintf(error, error_size, "checkpoint optimizer dimensions or convergence settings are inconsistent");
        goto done;
    }
    if (allowed_count != (uint64_t)opt->allowed_count ||
        opt->allowed_count > SIZE_MAX / sizeof(*opt->allowed_coords) ||
        read_exact(f, opt->allowed_coords, opt->allowed_count * sizeof(*opt->allowed_coords))) {
        if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' has an invalid coordinate permutation", path);
        goto done;
    }
    if (is_tabu) {
        if (!opt->tabu_tile || !opt->tabu_until ||
            read_exact(f, opt->tabu_tile, opt->tabu_capacity * sizeof(*opt->tabu_tile)) ||
            read_exact(f, opt->tabu_until, opt->tabu_capacity * sizeof(*opt->tabu_until))) {
            if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' has truncated Tabu Search memory", path);
                goto done;
        }
        for (size_t i = 0; i < opt->tabu_capacity; ++i) {
            if (opt->tabu_tile[i] < 0 || opt->tabu_tile[i] >= settings_overhaul_tile_end(settings)) {
                if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' contains an invalid tabu tile", path);
                        goto done;
            }
        }
    }
    const Settings *s = settings;
    const int mx = s->sym_x ? s->size_x / 2 : 0;
    const int my = s->sym_y ? s->size_y / 2 : 0;
    const int mz = s->sym_z ? s->size_z / 2 : 0;
    const size_t ny = (size_t)(s->size_y - my);
    const size_t nz = (size_t)(s->size_z - mz);
    uint8_t *seen = calloc(opt->allowed_count, sizeof(*seen));
    if (!seen) {
        if (error && error_size) (void)snprintf(error, error_size, "cannot validate checkpoint coordinates");
        goto done;
    }
    bool coordinates_valid = true;
    for (size_t i = 0; i < opt->allowed_count; ++i) {
        const Coord c = opt->allowed_coords[i];
        if (c.x < mx || c.x >= s->size_x || c.y < my || c.y >= s->size_y || c.z < mz || c.z >= s->size_z) {
            coordinates_valid = false;
            break;
        }
        const size_t index = ((size_t)(c.x - mx) * ny + (size_t)(c.y - my)) * nz + (size_t)(c.z - mz);
        if (index >= opt->allowed_count || seen[index]) {
            coordinates_valid = false;
            break;
        }
        seen[index] = 1U;
    }
    free(seen);
    if (!coordinates_valid) {
        if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' contains invalid optimizer coordinates", path);
        goto done;
    }
    const size_t volume = (size_t)settings->size_x * (size_t)settings->size_y * (size_t)settings->size_z;
    if (read_exact(f, opt->parent.limit, sizeof(opt->parent.limit)) ||
        read_exact(f, opt->parent.fuel_limit, sizeof(opt->parent.fuel_limit)) ||
        read_exact(f, opt->parent.source_limit, sizeof(opt->parent.source_limit)) ||
        read_exact(f, opt->parent.state, volume * sizeof(*opt->parent.state)) ||
        read_exact(f, opt->best.limit, sizeof(opt->best.limit)) ||
        read_exact(f, opt->best.fuel_limit, sizeof(opt->best.fuel_limit)) ||
        read_exact(f, opt->best.source_limit, sizeof(opt->best.source_limit)) ||
        read_exact(f, opt->best.state, volume * sizeof(*opt->best.state)) ||
        read_exact(f, &best_metrics, sizeof(best_metrics))) {
        if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' is truncated", path);
        goto done;
    }
    for (size_t i = 0; i < volume; ++i) {
        if (opt->parent.state[i] < 0 || opt->parent.state[i] >= settings_overhaul_tile_end(settings) ||
            opt->best.state[i] < 0 || opt->best.state[i] >= settings_overhaul_tile_end(settings)) {
            if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' contains an invalid tile ID", path);
                goto done;
        }
    }
    if (!sample_limits_match(&opt->parent, settings, volume)) {
        if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' has inconsistent parent block-limit counters", path);
        goto done;
    }
    if (!sample_limits_match(&opt->best, settings, volume)) {
        if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' has inconsistent best-design block-limit counters", path);
        goto done;
    }
    for (size_t i = 0; i < opt->population_count; ++i) {
        if (read_exact(f, opt->population[i].limit, sizeof(opt->population[i].limit)) ||
            read_exact(f, opt->population[i].fuel_limit, sizeof(opt->population[i].fuel_limit)) ||
            read_exact(f, opt->population[i].source_limit, sizeof(opt->population[i].source_limit)) ||
            read_exact(f, opt->population[i].state, volume * sizeof(*opt->population[i].state))) {
            if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' has a truncated MGA population", path);
                goto done;
        }
        for (size_t j = 0; j < volume; ++j) {
            if (opt->population[i].state[j] < 0 || opt->population[i].state[j] >= settings_overhaul_tile_end(settings)) {
                if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' contains an invalid MGA tile ID", path);
                        goto done;
            }
        }
        if (!sample_limits_match(&opt->population[i], settings, volume) ||
            evaluator_run(opt->evaluator, opt->population[i].state, &opt->population[i].value)) {
            if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' contains an invalid MGA population member", path);
                goto done;
        }
    }
    const double best_metric_values[] = {
        best_metrics.power_mult, best_metrics.heat_mult, best_metrics.cooling,
        best_metrics.heat, best_metrics.net_heat, best_metrics.duty_cycle,
        best_metrics.avg_mult, best_metrics.power, best_metrics.avg_power,
        best_metrics.avg_breed, best_metrics.efficiency
    };
    for (size_t i = 0; i < sizeof(best_metric_values) / sizeof(best_metric_values[0]); ++i) {
        if (!isfinite(best_metric_values[i])) {
            if (error && error_size) (void)snprintf(error, error_size, "checkpoint '%s' contains invalid best-design metrics", path);
                goto done;
        }
    }
    if (has_net) {
        const int expected_features = (int)net_feature_count(opt->net);
        net_destroy(opt->net);
        opt->net = nullptr;
        if (net_load(f, &opt->net, expected_features) || net_configure_map(opt->net, settings)) {
            if (error && error_size) (void)snprintf(error, error_size, "cannot restore neural network model or feature map from checkpoint '%s'", path);
                goto done;
        }
    }
    if (evaluator_run(opt->evaluator, opt->parent.state, &opt->parent.value) ||
        evaluator_run(opt->evaluator, opt->best.state, &opt->best.value)) {
        if (error && error_size) (void)snprintf(error, error_size, "cannot evaluate restored checkpoint state '%s'", path);
        goto done;
    }
    if (meta.efficiency_floor_enabled &&
        opt->best.value.efficiency < meta.efficiency_floor) {
        if (error && error_size) (void)snprintf(error, error_size,
            "checkpoint '%s' best design is below its stored efficiency floor", path);
        goto done;
    }

    opt->n_episode = meta.n_episode;
    opt->n_stage = meta.n_stage;
    opt->n_iteration = meta.n_iteration;
    opt->n_converge = meta.n_converge;
    opt->max_converge = meta.max_converge;
    opt->infeasibility_penalty = meta.infeasibility_penalty;
    opt->parent_fitness = meta.parent_fitness;
    opt->inference_failed = meta.inference_failed != 0U;
    opt->best_changed = meta.best_changed != 0U;
    opt->efficiency_floor_enabled = meta.efficiency_floor_enabled != 0U;
    opt->efficiency_floor = meta.efficiency_floor;
    opt->sa_temperature = meta.sa_temperature;
    opt->sa_initial_temperature = meta.sa_initial_temperature;
    opt->sa_stagnation = meta.sa_stagnation;
    opt->sa_window_steps = meta.sa_window_steps;
    opt->sa_window_accepted = meta.sa_window_accepted;
    memcpy(opt->sa_operator_weights, meta.sa_operator_weights,
        sizeof(opt->sa_operator_weights));
    opt->total_evaluations = meta.total_evaluations;
    opt->rng.state = meta.rng_state;
    opt->rng.inc = meta.rng_inc;
    opt->total_steps = meta.total_steps;
    opt->loss_pos = (size_t)meta.loss_pos;
    opt->loss_count = (size_t)meta.loss_count;
    memcpy(opt->loss_history, meta.loss_history, sizeof(opt->loss_history));
    if (error && error_size) error[0] = '\0';
    status = 0;
done:
    fclose(f);
    if (status == 0) {
        *out = opt;
        opt = nullptr;
    }
    opt_destroy(opt);
    return status;
}
