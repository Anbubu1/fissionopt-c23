#include "optimizer_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static size_t volume_of(const Settings *s) {
    return (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
}

static void count_evaluations(Opt *opt, uint64_t count) {
    if (UINT64_MAX - opt->total_evaluations < count)
        opt->total_evaluations = UINT64_MAX;
    else
        opt->total_evaluations += count;
}

static int evaluate_sample(Opt *opt, Sample *sample) {
    count_evaluations(opt, 1U);
    return evaluator_run(opt->evaluator, sample->state, &sample->value);
}

static int ensure_batch_capacity(Opt *opt, size_t count) {
    if (count <= opt->batch_capacity) return 0;
    if (count > SIZE_MAX / sizeof(*opt->batch_candidates)) return -1;
    Sample *items = realloc(opt->batch_candidates, count * sizeof(*items));
    if (!items) return -1;
    opt->batch_candidates = items;
    for (size_t i = opt->batch_capacity; i < count; ++i) {
        memset(&opt->batch_candidates[i], 0, sizeof(opt->batch_candidates[i]));
        if (sample_init(&opt->batch_candidates[i], opt->settings)) return -1;
        opt->batch_capacity = i + 1U;
    }
    return 0;
}

static int evaluate_sample_refs(Opt *opt, Sample *const *samples, size_t count) {
    if (!count) return 0;
    if (count > SIZE_MAX / sizeof(const int *) ||
        count > SIZE_MAX / sizeof(Evaluation *)) return -1;
    const int **states = malloc(count * sizeof(*states));
    Evaluation **values = malloc(count * sizeof(*values));
    if (!states || !values) {
        free(states);
        free(values);
        return -1;
    }
    for (size_t i = 0U; i < count; ++i) {
        states[i] = samples[i]->state;
        values[i] = &samples[i]->value;
    }
    count_evaluations(opt, (uint64_t)count);
    const int result = evaluator_run_batch(opt->evaluator, states, values, count);
    free(states);
    free(values);
    return result;
}

static int evaluate_sample_batch(Opt *opt, Sample *samples, size_t count) {
    if (!count) return 0;
    if (count > SIZE_MAX / sizeof(Sample *)) return -1;
    Sample **refs = malloc(count * sizeof(*refs));
    if (!refs) return -1;
    for (size_t i = 0U; i < count; ++i) refs[i] = &samples[i];
    const int result = evaluate_sample_refs(opt, refs, count);
    free(refs);
    return result;
}

static int ensure_clean_batch_capacity(Opt *opt, size_t count) {
    if (count <= opt->clean_batch_capacity) return 0;
    if (count > SIZE_MAX / sizeof(*opt->clean_batch_candidates)) return -1;
    Sample *items = realloc(opt->clean_batch_candidates, count * sizeof(*items));
    if (!items) return -1;
    opt->clean_batch_candidates = items;
    for (size_t i = opt->clean_batch_capacity; i < count; ++i) {
        memset(&items[i], 0, sizeof(items[i]));
        if (sample_init(&items[i], opt->settings)) return -1;
        opt->clean_batch_capacity = i + 1U;
    }
    return 0;
}

static double overhaul_min_heat(const Settings *s) {
    double value = HUGE_VAL;
    for (int i = 0; i < s->overhaul_fuel_count; ++i)
        if ((double)s->overhaul_fuels[i].heat < value) value = (double)s->overhaul_fuels[i].heat;
    return isfinite(value) && value > 0.0 ? value : 1.0;
}

static double overhaul_min_criticality(const Settings *s) {
    double value = HUGE_VAL;
    for (int i = 0; i < s->overhaul_fuel_count; ++i)
        if ((double)s->overhaul_fuels[i].criticality < value) value = (double)s->overhaul_fuels[i].criticality;
    return isfinite(value) && value > 0.0 ? value : 1.0;
}

static double overhaul_max_output(const Settings *s) {
    double value = 0.0;
    for (int i = 0; i < s->overhaul_fuel_count; ++i) {
        const double output = (double)s->overhaul_fuels[i].heat * s->overhaul_fuels[i].efficiency;
        if (output > value) value = output;
    }
    return value > 0.0 ? value : 1.0;
}

/* Pre-overhaul feasibility is a single net-heat constraint when enabled. */
static bool pre_overhaul_feasible(const Settings *settings, const Evaluation *value) {
    return !settings->ensure_heat_neutral || value->net_heat <= 0.0;
}

/* Overhaul feasibility counts positive-heat cells and optionally forbids shielded cells. */
static bool overhaul_feasible(const Settings *settings, const Evaluation *value) {
    return value->total_positive_net_heat == 0 &&
        (!settings->overhaul_controllable || value->active_cells_with_shield == 0);
}

static bool evaluation_feasible(const Settings *settings, const Evaluation *value) {
    switch (settings->algorithm) {
        case ALGORITHM_PRE_OVERHAUL:
            return pre_overhaul_feasible(settings, value);
        case ALGORITHM_OVERHAUL:
            return overhaul_feasible(settings, value);
    }
    return false;
}

static bool optimizer_feasible(const Opt *opt, const Evaluation *value) {
    return evaluation_feasible(opt->settings, value) &&
        (!opt->efficiency_floor_enabled || value->efficiency >= opt->efficiency_floor);
}

static double pre_overhaul_constraint_violation(const Opt *opt,
        const Evaluation *value) {
    const Settings *settings = opt->settings;
    double violation = 0.0;
    if (settings->ensure_heat_neutral && value->net_heat > 0.0) {
        const double scale = fmax(settings->fuel_base_heat, value->heat);
        violation += value->net_heat / scale;
    }
    if (opt->efficiency_floor_enabled && value->efficiency < opt->efficiency_floor) {
        const double scale = fmax(fabs(opt->efficiency_floor), 1e-12);
        violation += (opt->efficiency_floor - value->efficiency) / scale;
    }
    return violation;
}

static double pre_overhaul_raw_fitness(const Settings *settings, const Evaluation *value) {
    switch (settings->goal) {
        case GOAL_BREEDER:
            return value->avg_breed;
        case GOAL_EFFICIENCY:
            return settings->ensure_heat_neutral
                ? (value->efficiency - 1.0) * value->duty_cycle
                : value->efficiency - 1.0;
        case GOAL_POWER:
        case GOAL_IRRADIATION: /* Irradiation is rejected by pre-overhaul validation. */
            return value->avg_mult;
    }
    return 0.0;
}

static double overhaul_raw_fitness(const Settings *settings, const Evaluation *value) {
    switch (settings->goal) {
        case GOAL_BREEDER:
            return (double)value->n_active_cells;
        case GOAL_EFFICIENCY:
            return value->efficiency;
        case GOAL_IRRADIATION:
            return (double)value->irradiator_flux / overhaul_min_criticality(settings);
        case GOAL_POWER:
            return value->power / overhaul_max_output(settings);
    }
    return 0.0;
}

static double raw_fitness(const Opt *opt, const Evaluation *value) {
    switch (opt->settings->algorithm) {
        case ALGORITHM_PRE_OVERHAUL:
            return pre_overhaul_raw_fitness(opt->settings, value);
        case ALGORITHM_OVERHAUL:
            return overhaul_raw_fitness(opt->settings, value);
    }
    return 0.0;
}

/* Pre-overhaul tie-breaking mildly prefers valid, heat-efficient layouts. */
static double pre_overhaul_feasible_fitness(const Settings *settings,
        const Evaluation *value) {
    const double score = pre_overhaul_raw_fitness(settings, value);
    const double scale = fmax(settings->fuel_base_heat, value->heat);
    const double excess_cooling = fmax(0.0, -value->net_heat) / scale;
    const double waste = (double)value->invalid_count + excess_cooling;
    return score - waste * (1.0 + fabs(score)) * 1e-9;
}

static double pre_overhaul_current_fitness(const Settings *settings,
        const Evaluation *value, double infeasibility_penalty) {
    if (pre_overhaul_feasible(settings, value))
        return pre_overhaul_feasible_fitness(settings, value);

    const double scale = fmax(settings->fuel_base_heat, value->heat);
    return pre_overhaul_raw_fitness(settings, value) -
        value->net_heat / scale * infeasibility_penalty;
}

static double pre_overhaul_constrained_current_fitness(const Opt *opt,
        const Evaluation *value, double infeasibility_penalty) {
    const double score = pre_overhaul_raw_fitness(opt->settings, value);
    const double violation = pre_overhaul_constraint_violation(opt, value);
    if (violation <= 0.0) return pre_overhaul_feasible_fitness(opt->settings, value);
    return score - violation * (1.0 + fabs(score)) * infeasibility_penalty;
}

/* The Overhaul MLP score rewards flux, then penalises heat and shield violations. */
static double overhaul_current_fitness(const Settings *settings,
        const Evaluation *value, double infeasibility_penalty) {
    const double min_criticality = overhaul_min_criticality(settings);
    double score = overhaul_raw_fitness(settings, value);
    score += fmin((double)value->total_raw_flux, min_criticality) / min_criticality;
    score += fmin((double)value->max_cell_flux, min_criticality) / min_criticality;
    score -= (double)value->total_positive_net_heat /
        overhaul_min_heat(settings) * infeasibility_penalty;
    if (settings->overhaul_controllable)
        score -= (double)value->active_cells_with_shield * infeasibility_penalty;
    return score;
}

static double current_fitness(Opt *opt, const Sample *sample) {
    if (opt->n_stage == -1) {
        double prediction = 0.0;
        if (net_infer(opt->net, sample, opt->settings, &prediction) == 0) return prediction;
        return 0.0;
    }
    if (opt->n_stage == -2) return 0.0;

    switch (opt->settings->algorithm) {
        case ALGORITHM_PRE_OVERHAUL:
            return opt->efficiency_floor_enabled
                ? pre_overhaul_constrained_current_fitness(opt, &sample->value,
                    opt->infeasibility_penalty)
                : pre_overhaul_current_fitness(opt->settings, &sample->value,
                    opt->infeasibility_penalty);
        case ALGORITHM_OVERHAUL:
            return overhaul_current_fitness(opt->settings, &sample->value,
                opt->infeasibility_penalty);
    }
    return 0.0;
}

static int get_n_sym(const Opt *opt, int x, int y, int z) {
    const Settings *s = opt->settings;
    int n = 1;
    if (s->sym_x && x != s->size_x - x - 1) n *= 2;
    if (s->sym_y && y != s->size_y - y - 1) n *= 2;
    if (s->sym_z && z != s->size_z - z - 1) n *= 2;
    return n;
}

static void set_tile_with_sym(Opt *opt, Sample *sample, int x, int y, int z, int tile) {
    const Settings *s = opt->settings;
    for (int sx = 0; sx < (s->sym_x ? 2 : 1); ++sx) {
        for (int sy = 0; sy < (s->sym_y ? 2 : 1); ++sy) {
            for (int sz = 0; sz < (s->sym_z ? 2 : 1); ++sz) {
                const int xx = sx ? s->size_x - x - 1 : x;
                const int yy = sy ? s->size_y - y - 1 : y;
                const int zz = sz ? s->size_z - z - 1 : z;
                sample->state[state_index(s, xx, yy, zz)] = tile;
            }
        }
    }
}

static void shuffle_coords(Opt *opt) {
    for (size_t i = opt->allowed_count; i > 1U; --i) {
        const size_t j = (size_t)pcg32_bounded(&opt->rng, (uint32_t)i);
        const Coord tmp = opt->allowed_coords[i - 1U];
        opt->allowed_coords[i - 1U] = opt->allowed_coords[j];
        opt->allowed_coords[j] = tmp;
    }
}

static bool overhaul_cell_tile_valid(const Settings *s, int tile) {
    if (tile < OV_CELL_BASE || tile >= settings_overhaul_tile_end(s)) return false;
    const int fuel = (tile - OV_CELL_BASE) / 4;
    const int source = (tile - OV_CELL_BASE) % 4;
    return fuel >= 0 && fuel < s->overhaul_fuel_count &&
        (!s->overhaul_fuels[fuel].self_priming || source == 0);
}

static bool overhaul_tile_allowed(const Settings *s, const Sample *sample, int tile, int n_sym) {
    if (tile < OV_AIR) return sample->limit[tile] < 0 || sample->limit[tile] >= n_sym;
    if (!overhaul_cell_tile_valid(s, tile)) return false;
    const int fuel = (tile - OV_CELL_BASE) / 4;
    const int source = (tile - OV_CELL_BASE) % 4;
    if (sample->fuel_limit[fuel] >= 0 && sample->fuel_limit[fuel] < n_sym) return false;
    if (source && sample->source_limit[source - 1] >= 0 && sample->source_limit[source - 1] < n_sym) return false;
    return true;
}

static void overhaul_adjust_limit(const Settings *s, Sample *sample, int tile, int amount) {
    if (tile < 0 || tile == OV_AIR) return;
    if (tile < OV_AIR) {
        sample->limit[tile] += amount;
        return;
    }
    if (!overhaul_cell_tile_valid(s, tile)) return;
    const int fuel = (tile - OV_CELL_BASE) / 4;
    const int source = (tile - OV_CELL_BASE) % 4;
    sample->fuel_limit[fuel] += amount;
    if (source) sample->source_limit[source - 1] += amount;
}

static int choose_random_allowed_tile_except(Opt *opt, const Sample *sample, int n_sym,
        bool include_air, int excluded_tile) {
    const Settings *s = opt->settings;
    if (s->algorithm == ALGORITHM_OVERHAUL) {
        int choices[TILE_STORAGE_COUNT + 1];
        int count = 0;
        const int air = settings_tile_air(s);
        if (include_air && excluded_tile != air) choices[count++] = air;
        for (int tile = 0; tile < OV_AIR; ++tile)
            if (tile != excluded_tile && overhaul_tile_allowed(s, sample, tile, n_sym))
                choices[count++] = tile;
        for (int fuel = 0; fuel < s->overhaul_fuel_count; ++fuel) {
            const int variants = s->overhaul_fuels[fuel].self_priming ? 1 : 4;
            for (int source = 0; source < variants; ++source) {
                const int tile = OV_CELL_BASE + fuel * 4 + source;
                if (tile != excluded_tile && overhaul_tile_allowed(s, sample, tile, n_sym))
                    choices[count++] = tile;
            }
        }
        if (!count) return -1;
        return choices[pcg32_bounded(&opt->rng, (uint32_t)count)];
    }
    int choices[TILE_COUNT + 1];
    int count = 0;
    if (include_air && excluded_tile != TILE_AIR) choices[count++] = TILE_AIR;
    for (int tile = 0; tile < TILE_COUNT; ++tile) {
        if (tile != excluded_tile && (sample->limit[tile] < 0 || sample->limit[tile] >= n_sym))
            choices[count++] = tile;
    }
    if (count == 0) return -1;
    return choices[pcg32_bounded(&opt->rng, (uint32_t)count)];
}

static int mutate_fuel_line(Opt *opt, Sample *sample);

static int choose_initial_tile(Opt *opt, const Sample *sample, int n_sym) {
    if (opt->settings->algorithm == ALGORITHM_OVERHAUL)
        return choose_random_allowed_tile_except(opt, sample, n_sym, false, -1);
    int available_coolers[TILE_CELL];
    size_t cooler_count = 0U;
    for (int tile = 0; tile < TILE_CELL; ++tile) {
        if (sample->limit[tile] < 0 || sample->limit[tile] >= n_sym)
            available_coolers[cooler_count++] = tile;
    }

    double weights[3] = {
        cooler_count ? opt->settings->init_cooler_weight : 0.0,
        (sample->limit[TILE_CELL] < 0 || sample->limit[TILE_CELL] >= n_sym)
            ? opt->settings->init_cell_weight : 0.0,
        (sample->limit[TILE_MODERATOR] < 0 || sample->limit[TILE_MODERATOR] >= n_sym)
            ? opt->settings->init_moderator_weight : 0.0
    };
    const double total = weights[0] + weights[1] + weights[2];
    if (total <= 0.0) return -1;

    double choice = pcg32_unit(&opt->rng) * total;
    size_t family = 0U;
    while (family < 2U && choice >= weights[family]) {
        choice -= weights[family];
        ++family;
    }
    if (family == 0U) {
        return available_coolers[(size_t)pcg32_bounded(&opt->rng,
            (uint32_t)cooler_count)];
    }
    return family == 1U ? TILE_CELL : TILE_MODERATOR;
}

static int mutate_coordinate(Opt *opt, Sample *sample, Coord c) {
    const Settings *s = opt->settings;
    const int air = settings_tile_air(s);
    const int n_sym = get_n_sym(opt, c.x, c.y, c.z);
    const int old_tile = sample->state[state_index(s, c.x, c.y, c.z)];
    if (old_tile != air) {
        if (s->algorithm == ALGORITHM_OVERHAUL) overhaul_adjust_limit(s, sample, old_tile, n_sym);
        else sample->limit[old_tile] += n_sym;
    }

    const int new_tile = choose_random_allowed_tile_except(opt, sample, n_sym, true, old_tile);
    if (new_tile < 0) {
        if (old_tile != air) {
            if (s->algorithm == ALGORITHM_OVERHAUL) overhaul_adjust_limit(s, sample, old_tile, -n_sym);
            else sample->limit[old_tile] -= n_sym;
        }
        return 0;
    }
    if (new_tile != air) {
        if (s->algorithm == ALGORITHM_OVERHAUL) overhaul_adjust_limit(s, sample, new_tile, -n_sym);
        else sample->limit[new_tile] -= n_sym;
    }
    set_tile_with_sym(opt, sample, c.x, c.y, c.z, new_tile);
    return 1;
}

static void swap_samples(Sample *a, Sample *b) {
    int *state_tmp = a->state;
    a->state = b->state;
    b->state = state_tmp;

    int limits_tmp[TILE_STORAGE_COUNT];
    int fuel_tmp[FISSION_MAX_OVERHAUL_FUELS];
    int source_tmp[FISSION_OVERHAUL_SOURCE_TYPES];
    memcpy(limits_tmp, a->limit, sizeof(limits_tmp));
    memcpy(a->limit, b->limit, sizeof(a->limit));
    memcpy(b->limit, limits_tmp, sizeof(b->limit));
    memcpy(fuel_tmp, a->fuel_limit, sizeof(fuel_tmp));
    memcpy(a->fuel_limit, b->fuel_limit, sizeof(a->fuel_limit));
    memcpy(b->fuel_limit, fuel_tmp, sizeof(b->fuel_limit));
    memcpy(source_tmp, a->source_limit, sizeof(source_tmp));
    memcpy(a->source_limit, b->source_limit, sizeof(a->source_limit));
    memcpy(b->source_limit, source_tmp, sizeof(b->source_limit));

    Evaluation value_tmp = a->value;
    a->value = b->value;
    b->value = value_tmp;
}

static int randomize_sample_unscored(Opt *opt, Sample *sample) {
    const Settings *s = opt->settings;
    shuffle_coords(opt);
    memcpy(sample->limit, s->limit, sizeof(sample->limit));
    for (int i = 0; i < FISSION_MAX_OVERHAUL_FUELS; ++i)
        sample->fuel_limit[i] = i < s->overhaul_fuel_count ? s->overhaul_fuels[i].limit : -1;
    memcpy(sample->source_limit, s->overhaul_source_limit, sizeof(sample->source_limit));
    const int air = settings_tile_air(s);
    const size_t volume = volume_of(s);
    for (size_t i = 0; i < volume; ++i) sample->state[i] = air;
    const double density = s->init_min_occupancy +
        pcg32_unit(&opt->rng) * (s->init_max_occupancy - s->init_min_occupancy);
    for (size_t i = 0; i < opt->allowed_count; ++i) {
        if (pcg32_unit(&opt->rng) >= density) continue;
        const Coord c = opt->allowed_coords[i];
        const int n_sym = get_n_sym(opt, c.x, c.y, c.z);
        const int new_tile = choose_initial_tile(opt, sample, n_sym);
        if (new_tile < 0) continue;
        if (s->algorithm == ALGORITHM_OVERHAUL) overhaul_adjust_limit(s, sample, new_tile, -n_sym);
        else sample->limit[new_tile] -= n_sym;
        set_tile_with_sym(opt, sample, c.x, c.y, c.z, new_tile);
    }

    if (s->algorithm == ALGORITHM_PRE_OVERHAUL && pcg32_bounded(&opt->rng, 4U) == 0U) {
        const int line_seeds = 1 + (int)pcg32_bounded(&opt->rng, 2U);
        for (int i = 0; i < line_seeds; ++i) (void)mutate_fuel_line(opt, sample);
    }
    return 0;
}

static int randomize_sample(Opt *opt, Sample *sample) {
    if (randomize_sample_unscored(opt, sample)) return -1;
    return evaluate_sample(opt, sample);
}

static int restart(Opt *opt) {
    return randomize_sample(opt, &opt->parent);
}

static double pre_overhaul_heuristic_fitness(const Opt *opt, const Evaluation *value) {
    const double score = pre_overhaul_raw_fitness(opt->settings, value);
    if (!optimizer_feasible(opt, value)) {
        const double stagnation = opt->max_converge > 0
            ? fmin(1.0, (double)opt->n_converge / (double)opt->max_converge)
            : 0.0;
        const double penalty = 2.0 + 8.0 * stagnation;
        const double violation = pre_overhaul_constraint_violation(opt, value);
        return score - violation * (1.0 + fabs(score)) * penalty;
    }
    return pre_overhaul_feasible_fitness(opt->settings, value);
}

/* Overhaul uses a fixed structural score; unlike pre-overhaul it has no cooling waste term. */
static double overhaul_heuristic_fitness(const Settings *settings,
        const Evaluation *value) {
    const double min_criticality = overhaul_min_criticality(settings);
    double score = overhaul_raw_fitness(settings, value);
    score += fmin((double)value->total_raw_flux, min_criticality) / min_criticality;
    score += fmin((double)value->max_cell_flux, min_criticality) / min_criticality;
    score -= (double)value->total_positive_net_heat / overhaul_min_heat(settings);
    if (settings->overhaul_controllable)
        score -= (double)value->active_cells_with_shield;
    return score;
}

static double heuristic_fitness(const Opt *opt, const Sample *sample) {
    switch (opt->settings->algorithm) {
        case ALGORITHM_PRE_OVERHAUL:
            return pre_overhaul_heuristic_fitness(opt, &sample->value);
        case ALGORITHM_OVERHAUL:
            return overhaul_heuristic_fitness(opt->settings, &sample->value);
    }
    return 0.0;
}

static double pre_overhaul_secondary_waste(const Settings *settings,
        const Evaluation *value) {
    const double scale = fmax(settings->fuel_base_heat, value->heat);
    return (double)value->invalid_count + fmax(0.0, -value->net_heat) / scale;
}

static double overhaul_secondary_waste(const Evaluation *value) {
    return (double)value->total_positive_net_heat +
        (double)value->active_cells_with_shield;
}

static double secondary_waste(const Settings *settings, const Evaluation *value) {
    switch (settings->algorithm) {
        case ALGORITHM_PRE_OVERHAUL:
            return pre_overhaul_secondary_waste(settings, value);
        case ALGORITHM_OVERHAUL:
            return overhaul_secondary_waste(value);
    }
    return 0.0;
}

static int consider_cleaned_best(Opt *opt, const Sample *cleaned) {
    if (!optimizer_feasible(opt, &cleaned->value)) return 0;

    const double candidate_score = raw_fitness(opt, &cleaned->value);
    const double best_score = raw_fitness(opt, &opt->best.value);
    if (candidate_score < best_score ||
        (candidate_score == best_score &&
            secondary_waste(opt->settings, &cleaned->value) >=
                secondary_waste(opt->settings, &opt->best.value))) return 0;
    if (sample_copy(&opt->best, cleaned, opt->settings)) return -1;
    opt->best_changed = true;
    return 1;
}

static int update_best(Opt *opt, const Sample *candidate) {
    if (candidate->value.invalid_count == 0U)
        return consider_cleaned_best(opt, candidate);
    Sample *cleaned = &opt->children[3];
    if (sample_copy(cleaned, candidate, opt->settings)) return -1;
    bool removed_invalid_tile = false;
    for (size_t i = 0U; i < cleaned->value.invalid_count; ++i) {
        const Coord c = cleaned->value.invalid_tiles[i];
        const size_t index = state_index(opt->settings, c.x, c.y, c.z);
        const int tile = cleaned->state[index];
        if (tile != settings_tile_air(opt->settings)) {
            if (opt->settings->algorithm == ALGORITHM_OVERHAUL) overhaul_adjust_limit(opt->settings, cleaned, tile, 1);
            else ++cleaned->limit[tile];
            cleaned->state[index] = settings_tile_air(opt->settings);
            removed_invalid_tile = true;
        }
    }

    if (removed_invalid_tile) {
        count_evaluations(opt, 1U);
        if (evaluator_run(opt->evaluator, cleaned->state, &cleaned->value)) return -1;
    }
    return consider_cleaned_best(opt, cleaned);
}

static int update_best_batch(Opt *opt, Sample *candidates, size_t count) {
    if (!count) return 0;
    size_t clean_count = 0U;
    for (size_t i = 0U; i < count; ++i)
        if (candidates[i].value.invalid_count != 0U) ++clean_count;
    if (ensure_clean_batch_capacity(opt, clean_count) ||
        count > SIZE_MAX / sizeof(Sample *) ||
        clean_count > SIZE_MAX / sizeof(Sample *)) return -1;

    Sample **cleaned_refs = malloc(count * sizeof(*cleaned_refs));
    Sample **reevaluate = clean_count ? malloc(clean_count * sizeof(*reevaluate)) : nullptr;
    if (!cleaned_refs || (clean_count && !reevaluate)) {
        free(cleaned_refs);
        free(reevaluate);
        return -1;
    }

    size_t clean_index = 0U;
    size_t reevaluate_count = 0U;
    for (size_t candidate_index = 0U; candidate_index < count; ++candidate_index) {
        Sample *source = &candidates[candidate_index];
        if (source->value.invalid_count == 0U) {
            cleaned_refs[candidate_index] = source;
            continue;
        }

        Sample *cleaned = &opt->clean_batch_candidates[clean_index++];
        cleaned_refs[candidate_index] = cleaned;
        if (sample_copy(cleaned, source, opt->settings)) {
            free(cleaned_refs);
            free(reevaluate);
            return -1;
        }
        bool removed_invalid_tile = false;
        for (size_t i = 0U; i < cleaned->value.invalid_count; ++i) {
            const Coord c = cleaned->value.invalid_tiles[i];
            const size_t index = state_index(opt->settings, c.x, c.y, c.z);
            const int tile = cleaned->state[index];
            if (tile != settings_tile_air(opt->settings)) {
                if (opt->settings->algorithm == ALGORITHM_OVERHAUL) overhaul_adjust_limit(opt->settings, cleaned, tile, 1);
                else ++cleaned->limit[tile];
                cleaned->state[index] = settings_tile_air(opt->settings);
                removed_invalid_tile = true;
            }
        }
        if (removed_invalid_tile) reevaluate[reevaluate_count++] = cleaned;
    }

    if (reevaluate_count && evaluate_sample_refs(opt, reevaluate, reevaluate_count)) {
        free(cleaned_refs);
        free(reevaluate);
        return -1;
    }
    free(reevaluate);

    int improved_any = 0;
    for (size_t candidate_index = 0U; candidate_index < count; ++candidate_index) {
        const int improved = consider_cleaned_best(opt, cleaned_refs[candidate_index]);
        if (improved < 0) {
            free(cleaned_refs);
            return -1;
        }
        if (improved) improved_any = 1;
    }
    free(cleaned_refs);
    return improved_any;
}

static bool coord_in_box(Coord c, const int lo[3], const int hi[3]) {
    return c.x >= lo[0] && c.x <= hi[0] &&
        c.y >= lo[1] && c.y <= hi[1] &&
        c.z >= lo[2] && c.z <= hi[2];
}

static int rebuild_sample_limits(Opt *opt, Sample *sample,
        const int donor_lo[3], const int donor_hi[3]) {
    const Settings *s = opt->settings;
    memcpy(sample->limit, s->limit, sizeof(sample->limit));
    for (int x = 0; x < s->size_x; ++x) {
        for (int y = 0; y < s->size_y; ++y) {
            for (int z = 0; z < s->size_z; ++z) {
                const int tile = sample->state[state_index(s, x, y, z)];
                if (tile != TILE_AIR) --sample->limit[tile];
            }
        }
    }

    shuffle_coords(opt);
    for (int tile = 0; tile < TILE_COUNT; ++tile) {
        if (s->limit[tile] < 0) continue;
        for (int pass = 0; pass < 2 && sample->limit[tile] < 0; ++pass) {
            for (size_t i = 0; sample->limit[tile] < 0 && i < opt->allowed_count; ++i) {
                const Coord c = opt->allowed_coords[i];
                const bool protected_module = coord_in_box(c, donor_lo, donor_hi);
                if (protected_module != (pass != 0)) continue;
                if (sample->state[state_index(s, c.x, c.y, c.z)] != tile) continue;
                sample->limit[tile] += get_n_sym(opt, c.x, c.y, c.z);
                set_tile_with_sym(opt, sample, c.x, c.y, c.z, TILE_AIR);
            }
        }
        if (sample->limit[tile] < 0) return -1;
    }
    return 0;
}

static size_t weighted_choice(Opt *opt, const double *weights, size_t count) {
    double total = 0.0;
    for (size_t i = 0; i < count; ++i) total += weights[i];
    if (!(total > 0.0) || !isfinite(total))
        return (size_t)pcg32_bounded(&opt->rng, (uint32_t)count);

    double pick = pcg32_unit(&opt->rng) * total;
    for (size_t i = 0; i < count; ++i) {
        if (pick < weights[i]) return i;
        pick -= weights[i];
    }
    return count - 1U;
}

static void update_operator_weight(double *weight, double reward) {
    if (reward < 0.10) reward = 0.10;
    if (reward > 8.0) reward = 8.0;
    *weight = 0.90 * *weight + 0.10 * reward;
    if (!isfinite(*weight) || *weight < 0.10) *weight = 0.10;
    if (*weight > 8.0) *weight = 8.0;
}

static bool coordinate_in_bounds(const Settings *s, int x, int y, int z) {
    return x >= 0 && x < s->size_x && y >= 0 && y < s->size_y &&
        z >= 0 && z < s->size_z;
}

static int mutate_swap_orbits(Opt *opt, Sample *sample) {
    if (opt->allowed_count < 2U) return 0;
    const Settings *s = opt->settings;
    for (int attempt = 0; attempt < 24; ++attempt) {
        const size_t a_index = (size_t)pcg32_bounded(&opt->rng,
            (uint32_t)opt->allowed_count);
        size_t b_index = (size_t)pcg32_bounded(&opt->rng,
            (uint32_t)opt->allowed_count);
        if (a_index == b_index) continue;
        const Coord a = opt->allowed_coords[a_index];
        const Coord b = opt->allowed_coords[b_index];
        const size_t state_a = state_index(s, a.x, a.y, a.z);
        const size_t state_b = state_index(s, b.x, b.y, b.z);
        const int tile_a = sample->state[state_a];
        const int tile_b = sample->state[state_b];
        if (tile_a == tile_b) continue;

        const int n_a = get_n_sym(opt, a.x, a.y, a.z);
        const int n_b = get_n_sym(opt, b.x, b.y, b.z);
        if (tile_a != TILE_AIR && sample->limit[tile_a] >= 0 &&
            (int64_t)sample->limit[tile_a] + n_a - n_b < 0) continue;
        if (tile_b != TILE_AIR && sample->limit[tile_b] >= 0 &&
            (int64_t)sample->limit[tile_b] + n_b - n_a < 0) continue;

        if (tile_a != TILE_AIR)
            sample->limit[tile_a] = (int)((int64_t)sample->limit[tile_a] + n_a - n_b);
        if (tile_b != TILE_AIR)
            sample->limit[tile_b] = (int)((int64_t)sample->limit[tile_b] + n_b - n_a);
        set_tile_with_sym(opt, sample, a.x, a.y, a.z, tile_b);
        set_tile_with_sym(opt, sample, b.x, b.y, b.z, tile_a);
        return 1;
    }
    return 0;
}

static int mutate_cluster(Opt *opt, Sample *sample) {
    enum { MAX_CLUSTER = 6 };
    const Coord center = opt->allowed_coords[(size_t)pcg32_bounded(&opt->rng,
        (uint32_t)opt->allowed_count)];
    Coord selected[MAX_CLUSTER];
    size_t selected_count = 1U;
    selected[0] = center;
    const size_t target = 2U + (size_t)pcg32_bounded(&opt->rng, MAX_CLUSTER - 1U);

    while (selected_count < target) {
        Coord chosen = {0, 0, 0};
        size_t frontier_count = 0U;
        for (size_t i = 0U; i < opt->allowed_count; ++i) {
            const Coord c = opt->allowed_coords[i];
            bool already_selected = false;
            for (size_t j = 0U; j < selected_count; ++j) {
                if (selected[j].x == c.x && selected[j].y == c.y &&
                    selected[j].z == c.z) {
                    already_selected = true;
                    break;
                }
            }
            if (already_selected) continue;

            bool adjacent = false;
            for (size_t j = 0U; j < selected_count; ++j) {
                const int distance = abs(c.x - selected[j].x) +
                    abs(c.y - selected[j].y) + abs(c.z - selected[j].z);
                if (distance == 1) {
                    adjacent = true;
                    break;
                }
            }
            if (!adjacent) continue;
            ++frontier_count;
            if ((size_t)pcg32_bounded(&opt->rng, (uint32_t)frontier_count) == 0U)
                chosen = c;
        }
        if (!frontier_count) break;
        selected[selected_count++] = chosen;
    }

    int changed = 0;
    for (size_t i = 0U; i < selected_count; ++i)
        changed += mutate_coordinate(opt, sample, selected[i]);
    return changed != 0;
}

static size_t guided_cooler_candidates(Opt *opt, const Sample *sample, Coord c,
    int *candidates, size_t capacity);

static int mutate_cooler(Opt *opt, Sample *sample) {
    const Settings *s = opt->settings;
    size_t chosen = SIZE_MAX;
    size_t seen = 0U;
    for (size_t i = 0; i < opt->allowed_count; ++i) {
        const Coord c = opt->allowed_coords[i];
        const int tile = sample->state[state_index(s, c.x, c.y, c.z)];
        if (tile >= TILE_CELL) continue;
        ++seen;
        if ((size_t)pcg32_bounded(&opt->rng, (uint32_t)seen) == 0U) chosen = i;
    }
    if (chosen == SIZE_MAX) {
        const Coord c = opt->allowed_coords[(size_t)pcg32_bounded(&opt->rng,
            (uint32_t)opt->allowed_count)];
        return mutate_coordinate(opt, sample, c);
    }

    const Coord c = opt->allowed_coords[chosen];
    const int old_tile = sample->state[state_index(s, c.x, c.y, c.z)];
    const int n_sym = get_n_sym(opt, c.x, c.y, c.z);
    if (old_tile != TILE_AIR) sample->limit[old_tile] += n_sym;
    int choices[TILE_CELL];
    int count = 0;
    int guided[16];
    const size_t guided_count = guided_cooler_candidates(opt, sample, c,
        guided, sizeof(guided) / sizeof(guided[0]));
    for (size_t i = 0U; i < guided_count; ++i) {
        const int base_tile = guided[i];
        if (base_tile < 0 || base_tile >= TILE_ACTIVE_BASE) continue;
        const int variants[2] = {base_tile, base_tile + TILE_ACTIVE_BASE};
        for (size_t variant = 0U; variant < 2U; ++variant) {
            const int tile = variants[variant];
            if (tile != old_tile &&
                (sample->limit[tile] < 0 || sample->limit[tile] >= n_sym))
                choices[count++] = tile;
        }
    }
    if (!count) {
        for (int tile = 0; tile < TILE_CELL; ++tile) {
            if (tile != old_tile &&
                (sample->limit[tile] < 0 || sample->limit[tile] >= n_sym))
                choices[count++] = tile;
        }
    }
    if (count == 0) {
        if (old_tile != TILE_AIR) sample->limit[old_tile] -= n_sym;
        return 0;
    }
    const int new_tile = choices[pcg32_bounded(&opt->rng, (uint32_t)count)];
    if (new_tile != TILE_AIR) sample->limit[new_tile] -= n_sym;
    set_tile_with_sym(opt, sample, c.x, c.y, c.z, new_tile);
    return 1;
}

static int mutate_cooler_relocation(Opt *opt, Sample *sample) {
    const Settings *s = opt->settings;
    enum { MAX_ATTEMPTS = 32 };
    for (int attempt = 0; attempt < MAX_ATTEMPTS; ++attempt) {
        size_t source = SIZE_MAX, destination = SIZE_MAX;
        size_t coolers_seen = 0U, air_seen = 0U;
        for (size_t i = 0U; i < opt->allowed_count; ++i) {
            const Coord c = opt->allowed_coords[i];
            const int tile = sample->state[state_index(s, c.x, c.y, c.z)];
            if (tile >= 0 && tile < TILE_CELL) {
                ++coolers_seen;
                if ((size_t)pcg32_bounded(&opt->rng, (uint32_t)coolers_seen) == 0U)
                    source = i;
            } else if (tile == TILE_AIR) {
                ++air_seen;
                if ((size_t)pcg32_bounded(&opt->rng, (uint32_t)air_seen) == 0U)
                    destination = i;
            }
        }
        if (source == SIZE_MAX || destination == SIZE_MAX || source == destination)
            return 0;

        const Coord from = opt->allowed_coords[source];
        const Coord to = opt->allowed_coords[destination];
        const int tile = sample->state[state_index(s, from.x, from.y, from.z)];
        const int source_symmetry = get_n_sym(opt, from.x, from.y, from.z);
        const int destination_symmetry = get_n_sym(opt, to.x, to.y, to.z);
        const int64_t remaining = (int64_t)sample->limit[tile] +
            source_symmetry - destination_symmetry;
        if (s->limit[tile] >= 0 && remaining < 0)
            continue;

        sample->limit[tile] = (int)remaining;
        set_tile_with_sym(opt, sample, from.x, from.y, from.z, TILE_AIR);
        set_tile_with_sym(opt, sample, to.x, to.y, to.z, tile);
        return 1;
    }
    return 0;
}

static int mutate_fuel_line(Opt *opt, Sample *sample) {
    enum { MAX_LINE_TILES = FISSION_NEUTRON_REACH + 2, MAX_ATTEMPTS = 24 };
    const Settings *s = opt->settings;
    const int dimensions[3] = {s->size_x, s->size_y, s->size_z};

    for (int attempt = 0; attempt < MAX_ATTEMPTS; ++attempt) {
        const Coord start = opt->allowed_coords[(size_t)pcg32_bounded(&opt->rng,
            (uint32_t)opt->allowed_count)];
        const int axis = (int)pcg32_bounded(&opt->rng, 3U);
        const int distance = 1 + (int)pcg32_bounded(&opt->rng,
            (uint32_t)(FISSION_NEUTRON_REACH + 1));
        const int origin[3] = {start.x, start.y, start.z};
        if (origin[axis] + distance >= dimensions[axis]) continue;

        Coord coords[MAX_LINE_TILES];
        int new_tiles[MAX_LINE_TILES];
        const size_t count = (size_t)distance + 1U;
        int released[TILE_COUNT] = {0};
        int consumed[TILE_COUNT] = {0};
        for (int step = 0; step <= distance; ++step) {
            int position[3] = {start.x, start.y, start.z};
            position[axis] += step;
            coords[step] = (Coord){position[0], position[1], position[2]};
            new_tiles[step] = (step == 0 || step == distance)
                ? TILE_CELL : TILE_MODERATOR;
            const int old_tile = sample->state[state_index(s,
                position[0], position[1], position[2])];
            const int n_sym = get_n_sym(opt, position[0], position[1], position[2]);
            if (old_tile != TILE_AIR) released[old_tile] += n_sym;
            if (new_tiles[step] != TILE_AIR) consumed[new_tiles[step]] += n_sym;
        }
        bool feasible_move = true;
        for (int tile = 0; tile < TILE_COUNT; ++tile) {
            if (sample->limit[tile] >= 0 &&
                sample->limit[tile] + released[tile] - consumed[tile] < 0) {
                feasible_move = false;
                break;
            }
        }
        if (!feasible_move) continue;
        for (int tile = 0; tile < TILE_COUNT; ++tile)
            sample->limit[tile] = (int)((int64_t)sample->limit[tile] +
                released[tile] - consumed[tile]);
        for (size_t i = 0; i < count; ++i)
            set_tile_with_sym(opt, sample, coords[i].x, coords[i].y,
                coords[i].z, new_tiles[i]);
        return 1;
    }
    return 0;
}

enum {
    SA_MOVE_SINGLE = 0,
    SA_MOVE_SWAP = 1,
    SA_MOVE_CLUSTER = 2,
    SA_MOVE_FUEL_LINE = 3,
    SA_MOVE_COOLER = 4,
    SA_MOVE_COOLER_RELOCATE = 5
};

static int apply_search_move(Opt *opt, Sample *sample, size_t move,
        size_t *executed_move) {
    if (opt->settings->algorithm == ALGORITHM_OVERHAUL) {
        const Coord c = opt->allowed_coords[(size_t)pcg32_bounded(&opt->rng, (uint32_t)opt->allowed_count)];
        const int changed = mutate_coordinate(opt, sample, c);
        if (executed_move) *executed_move = SA_MOVE_SINGLE;
        return changed;
    }
    int changed = 0;
    size_t actual_move = move;
    switch (move) {
        case SA_MOVE_SINGLE: {
            const Coord c = opt->allowed_coords[(size_t)pcg32_bounded(&opt->rng,
                (uint32_t)opt->allowed_count)];
            changed = mutate_coordinate(opt, sample, c);
            break;
        }
        case SA_MOVE_SWAP: changed = mutate_swap_orbits(opt, sample); break;
        case SA_MOVE_CLUSTER: changed = mutate_cluster(opt, sample); break;
        case SA_MOVE_FUEL_LINE: changed = mutate_fuel_line(opt, sample); break;
        case SA_MOVE_COOLER: changed = mutate_cooler(opt, sample); break;
        case SA_MOVE_COOLER_RELOCATE: changed = mutate_cooler_relocation(opt, sample); break;
        default: break;
    }
    if (!changed) {
        const Coord c = opt->allowed_coords[(size_t)pcg32_bounded(&opt->rng,
            (uint32_t)opt->allowed_count)];
        changed = mutate_coordinate(opt, sample, c);
        actual_move = SA_MOVE_SINGLE;
    }
    if (executed_move) *executed_move = actual_move;
    return changed;
}

static void adapt_search_temperature(Opt *opt, double target_acceptance) {
    if (opt->sa_window_steps < (uint64_t)opt->settings->sa_acceptance_window) return;
    const double rate = (double)opt->sa_window_accepted /
        (double)opt->sa_window_steps;
    double factor = exp((target_acceptance - rate) * 0.75);
    if (factor < 0.75) factor = 0.75;
    if (factor > 1.25) factor = 1.25;
    opt->sa_temperature *= factor;
    const double floor_temperature = opt->sa_initial_temperature * 1e-8;
    const double ceiling_temperature = opt->sa_initial_temperature * 4.0;
    if (opt->sa_temperature < floor_temperature) opt->sa_temperature = floor_temperature;
    if (opt->sa_temperature > ceiling_temperature) opt->sa_temperature = ceiling_temperature;
    opt->sa_window_steps = 0U;
    opt->sa_window_accepted = 0U;
}

static int append_guided_tile_candidate(Opt *opt, const Sample *sample, Coord c,
        int tile, int *candidates, size_t *count, size_t capacity) {
    if (*count >= capacity || tile < 0 || tile >= TILE_COUNT) return 0;
    for (size_t i = 0; i < *count; ++i) if (candidates[i] == tile) return 0;
    const int n_sym = get_n_sym(opt, c.x, c.y, c.z);
    if (sample->limit[tile] >= 0 && sample->limit[tile] < n_sym) return 0;
    candidates[(*count)++] = tile;
    return 1;
}

static bool has_adjacent_tile(const Opt *opt, const Sample *sample, Coord c, int tile) {
    static const int dx[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy[6] = {0, 0, -1, 1, 0, 0};
    static const int dz[6] = {0, 0, 0, 0, -1, 1};
    for (int d = 0; d < 6; ++d) {
        const int x = c.x + dx[d], y = c.y + dy[d], z = c.z + dz[d];
        if (coordinate_in_bounds(opt->settings, x, y, z) &&
            sample->state[state_index(opt->settings, x, y, z)] == tile) return true;
    }
    return false;
}

static size_t guided_cooler_candidates(Opt *opt, const Sample *sample, Coord c,
        int *candidates, size_t capacity) {
    size_t count = 0U;
    (void)append_guided_tile_candidate(opt, sample, c, TILE_CELL,
        candidates, &count, capacity);
    (void)append_guided_tile_candidate(opt, sample, c, TILE_MODERATOR,
        candidates, &count, capacity);

    const bool near_cell = has_adjacent_tile(opt, sample, c, TILE_CELL);
    const bool near_moderator = has_adjacent_tile(opt, sample, c, TILE_MODERATOR);
    const bool near_water = has_adjacent_tile(opt, sample, c, TILE_WATER);
    const bool near_redstone = has_adjacent_tile(opt, sample, c, TILE_REDSTONE);
    const int casing = (int)!coordinate_in_bounds(opt->settings, c.x - 1, c.y, c.z)
        + (int)!coordinate_in_bounds(opt->settings, c.x + 1, c.y, c.z)
        + (int)!coordinate_in_bounds(opt->settings, c.x, c.y - 1, c.z)
        + (int)!coordinate_in_bounds(opt->settings, c.x, c.y + 1, c.z)
        + (int)!coordinate_in_bounds(opt->settings, c.x, c.y, c.z - 1)
        + (int)!coordinate_in_bounds(opt->settings, c.x, c.y, c.z + 1);

    if (near_cell) {
        (void)append_guided_tile_candidate(opt, sample, c, TILE_WATER,
            candidates, &count, capacity);
        (void)append_guided_tile_candidate(opt, sample, c, TILE_REDSTONE,
            candidates, &count, capacity);
        (void)append_guided_tile_candidate(opt, sample, c, TILE_CRYOTHEUM,
            candidates, &count, capacity);
    }
    if (near_moderator) {
        (void)append_guided_tile_candidate(opt, sample, c, TILE_QUARTZ,
            candidates, &count, capacity);
        (void)append_guided_tile_candidate(opt, sample, c, TILE_GLOWSTONE,
            candidates, &count, capacity);
        (void)append_guided_tile_candidate(opt, sample, c, TILE_MAGNESIUM,
            candidates, &count, capacity);
    }
    if (casing > 0) {
        (void)append_guided_tile_candidate(opt, sample, c, TILE_LAPIS,
            candidates, &count, capacity);
        (void)append_guided_tile_candidate(opt, sample, c, TILE_MAGNESIUM,
            candidates, &count, capacity);
        if (casing >= 3)
            (void)append_guided_tile_candidate(opt, sample, c, TILE_ENDERIUM,
                candidates, &count, capacity);
    }
    if (near_water && near_redstone)
        (void)append_guided_tile_candidate(opt, sample, c, TILE_GOLD,
            candidates, &count, capacity);
    if (count == 2U && !near_cell && !near_moderator && casing == 0) {
        (void)append_guided_tile_candidate(opt, sample, c, TILE_WATER,
            candidates, &count, capacity);
        (void)append_guided_tile_candidate(opt, sample, c, TILE_QUARTZ,
            candidates, &count, capacity);
    }
    return count;
}

static double mga_sample_distance(const Opt *opt, const Sample *a, const Sample *b) {
    double different = 0.0;
    double total = 0.0;
    for (size_t i = 0; i < opt->allowed_count; ++i) {
        const Coord c = opt->allowed_coords[i];
        const double weight = (double)get_n_sym(opt, c.x, c.y, c.z);
        total += weight;
        if (a->state[state_index(opt->settings, c.x, c.y, c.z)] !=
            b->state[state_index(opt->settings, c.x, c.y, c.z)]) different += weight;
    }
    return total > 0.0 ? different / total : 0.0;
}

static double mga_population_diversity(const Opt *opt) {
    if (opt->population_count < 2U || !opt->allowed_count) return 0.0;
    double total = 0.0;
    size_t pairs = 0U;
    for (size_t i = 0; i < opt->population_count; ++i) {
        for (size_t j = i + 1U; j < opt->population_count; ++j) {
            total += mga_sample_distance(opt, &opt->population[i],
                &opt->population[j]);
            ++pairs;
        }
    }
    return pairs ? total / (double)pairs : 0.0;
}

static double mga_selection_scores(const Opt *opt,
        double scores[FISSION_MGA_POPULATION]) {
    double fitness[FISSION_MGA_POPULATION];
    double novelty[FISSION_MGA_POPULATION];
    double total_distance = 0.0;
    size_t pairs = 0U;
    for (size_t i = 0U; i < opt->population_count; ++i) {
        fitness[i] = heuristic_fitness(opt, &opt->population[i]);
        novelty[i] = opt->allowed_count ? 1.0 : 0.0;
    }
    for (size_t i = 0U; i < opt->population_count; ++i) {
        for (size_t j = i + 1U; j < opt->population_count; ++j) {
            const double distance = mga_sample_distance(opt, &opt->population[i],
                &opt->population[j]);
            if (distance < novelty[i]) novelty[i] = distance;
            if (distance < novelty[j]) novelty[j] = distance;
            total_distance += distance;
            ++pairs;
        }
    }
    for (size_t i = 0U; i < opt->population_count; ++i) {
        size_t better_count = 0U;
        size_t tied_count = 0U;
        for (size_t j = 0U; j < opt->population_count; ++j) {
            if (i == j) continue;
            if (fitness[j] < fitness[i]) ++better_count;
            else if (fitness[j] == fitness[i]) ++tied_count;
        }
        const double denominator = opt->population_count > 1U
            ? (double)(opt->population_count - 1U) : 1.0;
        const double fitness_rank = ((double)better_count +
            0.5 * (double)tied_count) / denominator;
        scores[i] = (1.0 - opt->settings->mga_novelty_weight) * fitness_rank +
            opt->settings->mga_novelty_weight * novelty[i];
    }
    return pairs ? total_distance / (double)pairs : 0.0;
}

static size_t mga_tournament(Opt *opt,
        const double scores[FISSION_MGA_POPULATION]) {
    size_t selected = (size_t)pcg32_bounded(&opt->rng,
        (uint32_t)opt->population_count);
    double selected_score = scores[selected];
    for (int i = 0; i < 3; ++i) {
        const size_t candidate = (size_t)pcg32_bounded(&opt->rng,
            (uint32_t)opt->population_count);
        if (scores[candidate] > selected_score) {
            selected = candidate;
            selected_score = scores[candidate];
        }
    }
    return selected;
}

static int mga_crossover(Opt *opt, Sample *child, const Sample *a, const Sample *b) {
    const Settings *s = opt->settings;
    if (s->algorithm == ALGORITHM_OVERHAUL) {
        (void)b;
        if (sample_copy(child, a, s)) return -1;
        const size_t mutations = 1U + (size_t)pcg32_bounded(&opt->rng, 4U);
        for (size_t i = 0U; i < mutations; ++i) {
            const size_t at = (size_t)pcg32_bounded(&opt->rng, (uint32_t)opt->allowed_count);
            (void)mutate_coordinate(opt, child, opt->allowed_coords[at]);
        }
        return 0;
    }
    const int starts[3] = {
        s->sym_x ? s->size_x / 2 : 0,
        s->sym_y ? s->size_y / 2 : 0,
        s->sym_z ? s->size_z / 2 : 0
    };
    const int dimensions[3] = {s->size_x, s->size_y, s->size_z};
    int lo[3], hi[3];

    if (sample_copy(child, a, s)) return -1;
    for (int axis = 0; axis < 3; ++axis) {
        const int available = dimensions[axis] - starts[axis];
        int span = available;
        if (available > 2) {
            const int min_span = available / 3;
            const int span_range = available - min_span + 1;
            span = min_span + (int)pcg32_bounded(&opt->rng,
                (uint32_t)span_range);
        }
        if (span < 1) span = 1;
        const int offset_range = available - span + 1;
        const int offset = offset_range > 1
            ? (int)pcg32_bounded(&opt->rng, (uint32_t)offset_range) : 0;
        lo[axis] = starts[axis] + offset;
        hi[axis] = lo[axis] + span - 1;
    }

    for (size_t i = 0; i < opt->allowed_count; ++i) {
        const Coord c = opt->allowed_coords[i];
        if (!coord_in_box(c, lo, hi)) continue;
        const int tile = b->state[state_index(s, c.x, c.y, c.z)];
        set_tile_with_sym(opt, child, c.x, c.y, c.z, tile);
    }
    return rebuild_sample_limits(opt, child, lo, hi);
}

static size_t mga_adaptive_mutation_count(Opt *opt, double diversity) {
    const double collapse_pressure = fmax(0.0, fmin(1.0,
        (0.24 - diversity) / 0.24));
    const double stagnation_pressure = opt->max_converge > 0
        ? fmax(0.0, fmin(1.0,
            (double)opt->n_converge / (double)opt->max_converge)) : 0.0;
    const double pressure = fmax(collapse_pressure, stagnation_pressure);
    size_t maximum = opt->allowed_count / 8U;
    if (maximum < 2U) maximum = 2U;
    if (maximum > 12U) maximum = 12U;
    size_t minimum = 1U + (size_t)floor(pressure * 2.0);
    if (minimum > maximum) minimum = maximum;
    size_t available = maximum - minimum + 1U;
    size_t span = available < 3U ? available : 3U;
    span += (size_t)floor(pressure * (double)(available - span));
    if (span > available) span = available;
    return minimum + (size_t)pcg32_bounded(&opt->rng, (uint32_t)span);
}

static int compare_double(const void *a, const void *b) {
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static int calibrate_sa_temperature(Opt *opt) {
    const int calibration_samples = opt->settings->sa_calibration_samples;
    double drops[FISSION_SA_MAX_CALIBRATION_SAMPLES];
    size_t drop_count = 0U;
    size_t candidate_count = 0U;
    if (ensure_batch_capacity(opt, (size_t)calibration_samples)) return -1;

    const int base_samples = calibration_samples / (int)FISSION_SA_OPERATORS;
    const int remainder = calibration_samples % (int)FISSION_SA_OPERATORS;
    for (size_t move = 0U; move < FISSION_SA_OPERATORS; ++move) {
        const int move_samples = base_samples + ((int)move < remainder ? 1 : 0);
        for (int sample_index = 0; sample_index < move_samples; ++sample_index) {
            Sample *candidate = &opt->batch_candidates[candidate_count];
            if (sample_copy(candidate, &opt->parent, opt->settings)) return -1;
            if (!apply_search_move(opt, candidate, move, nullptr)) continue;
            ++candidate_count;
        }
    }
    if (evaluate_sample_batch(opt, opt->batch_candidates, candidate_count)) return -1;
    if (update_best_batch(opt, opt->batch_candidates, candidate_count) < 0) return -1;
    for (size_t i = 0U; i < candidate_count; ++i) {
        Sample *candidate = &opt->batch_candidates[i];
        const double candidate_fitness = heuristic_fitness(opt, candidate);
        if (candidate_fitness < opt->parent_fitness &&
            drop_count < FISSION_SA_MAX_CALIBRATION_SAMPLES) {
            drops[drop_count++] = opt->parent_fitness - candidate_fitness;
        }
    }

    double typical_drop = 0.01 * (1.0 + fabs(opt->parent_fitness));
    if (drop_count) {
        qsort(drops, drop_count, sizeof(drops[0]), compare_double);
        typical_drop = drops[drop_count / 2U];
    }
    opt->sa_initial_temperature = typical_drop / 1.6094379124341003;
    if (!isfinite(opt->sa_initial_temperature) || opt->sa_initial_temperature < 1e-12)
        opt->sa_initial_temperature = 1e-6 * (1.0 + fabs(opt->parent_fitness));
    opt->sa_temperature = opt->sa_initial_temperature;
    opt->sa_stagnation = 0U;
    return 0;
}

int opt_init(Opt **out, const Settings *settings, uint64_t seed) {
    return opt_init_heuristic(out, settings, seed, HEURISTIC_MLP);
}

int opt_init_heuristic(Opt **out, const Settings *settings, uint64_t seed,
        Heuristic heuristic) {
    return opt_init_heuristic_with_gpu(out, settings, seed, heuristic,
        false, nullptr, 0U);
}

int opt_init_heuristic_with_gpu(Opt **out, const Settings *settings,
        uint64_t seed, Heuristic heuristic, bool use_gpu,
        char *gpu_error, size_t gpu_error_size) {
    if (!out || !settings) return -1;
    *out = nullptr;
    if (gpu_error && gpu_error_size) gpu_error[0] = '\0';
    if (heuristic < HEURISTIC_MLP || heuristic > HEURISTIC_TABU) return -1;

    Opt *opt = calloc(1, sizeof(*opt));
    if (!opt) return -1;
    opt->settings = settings;
    opt->heuristic = heuristic;
    opt->seed = seed;
    pcg32_seed(&opt->rng, seed, UINT64_C(0xda3e39cb94b95bdb));
    if (evaluator_create(&opt->evaluator, settings)) goto fail;
    /* OpenCL is optional: failed initialisation leaves the CPU evaluator ready. */
    if (use_gpu) (void)evaluator_gpu_init(opt->evaluator, gpu_error, gpu_error_size);
    const size_t volume = volume_of(settings);
    const int mx = settings->sym_x ? settings->size_x / 2 : 0;
    const int my = settings->sym_y ? settings->size_y / 2 : 0;
    const int mz = settings->sym_z ? settings->size_z / 2 : 0;
    opt->allowed_count = (size_t)(settings->size_x - mx) * (size_t)(settings->size_y - my) * (size_t)(settings->size_z - mz);
    opt->allowed_coords = malloc(opt->allowed_count * sizeof(*opt->allowed_coords));
    if (!opt->allowed_coords) goto fail;
    size_t p = 0U;
    for (int x = mx; x < settings->size_x; ++x)
        for (int y = my; y < settings->size_y; ++y)
            for (int z = mz; z < settings->size_z; ++z)
                opt->allowed_coords[p++] = (Coord){x, y, z};
    if (sample_init(&opt->parent, settings) || sample_init(&opt->best, settings)) goto fail;
    memcpy(opt->best.limit, settings->limit, sizeof(opt->best.limit));
    for (int i = 0; i < FISSION_MAX_OVERHAUL_FUELS; ++i)
        opt->best.fuel_limit[i] = i < settings->overhaul_fuel_count ? settings->overhaul_fuels[i].limit : -1;
    memcpy(opt->best.source_limit, settings->overhaul_source_limit, sizeof(opt->best.source_limit));
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) if (sample_init(&opt->children[i], settings)) goto fail;
    const int cap = volume < 343U ? (int)volume : 343;
    opt->max_converge = cap * 16;
    for (size_t i = 0; i < FISSION_SA_OPERATORS; ++i)
        opt->sa_operator_weights[i] = 1.0;
    opt->best_changed = true;
    if (restart(opt)) goto fail;
    if (heuristic == HEURISTIC_MLP && settings->use_neural_net) {
        int n_features = 0;
        int n_mapped = 1;
        if (settings->algorithm == ALGORITHM_OVERHAUL) {
            for (int i = 0; i < OV_AIR; ++i) if (settings->limit[i] != 0) ++n_mapped;
            for (int fuel = 0; fuel < settings->overhaul_fuel_count; ++fuel) {
                const int variants = settings->overhaul_fuels[fuel].self_priming ? 1 : 4;
                if (settings->overhaul_fuels[fuel].limit == 0) continue;
                for (int source = 0; source < variants; ++source)
                    if (source == 0 || settings->overhaul_source_limit[source - 1] != 0) ++n_mapped;
            }
        } else {
            for (int i = 0; i < TILE_COUNT; ++i) if (settings->limit[i] != 0) ++n_mapped;
        }
        n_features = n_mapped * 2 - 1 + 5 + FISSION_NET_SPATIAL_FEATURES;
        if (net_create(&opt->net, n_features, &opt->rng)) goto fail;
        if (net_configure_map(opt->net, settings)) goto fail;
        if (net_append_trajectory(opt->net, &opt->parent, settings)) goto fail;
    }
    opt->parent_fitness = heuristic == HEURISTIC_MLP
        ? current_fitness(opt, &opt->parent)
        : heuristic_fitness(opt, &opt->parent);
    for (size_t i = 0; i < volume; ++i) opt->best.state[i] = settings_tile_air(settings);
    if (evaluate_sample(opt, &opt->best)) goto fail;
    if (heuristic != HEURISTIC_MLP && update_best(opt, &opt->parent) < 0) goto fail;

    if (heuristic == HEURISTIC_MGA) {
        opt->population = calloc(FISSION_MGA_POPULATION, sizeof(*opt->population));
        if (!opt->population) goto fail;
        for (size_t i = 0; i < FISSION_MGA_POPULATION; ++i) {
            if (sample_init(&opt->population[i], settings)) goto fail;
            ++opt->population_count;
            if (i == 0U) {
                if (sample_copy(&opt->population[i], &opt->parent, settings)) goto fail;
            } else if (randomize_sample_unscored(opt, &opt->population[i])) {
                goto fail;
            }
        }
        if (evaluate_sample_batch(opt, opt->population, opt->population_count)) goto fail;
        if (update_best_batch(opt, opt->population, opt->population_count) < 0) goto fail;
        size_t elite = 0U;
        double elite_fitness = heuristic_fitness(opt, &opt->population[0]);
        for (size_t i = 1; i < opt->population_count; ++i) {
            const double fitness = heuristic_fitness(opt, &opt->population[i]);
            if (fitness > elite_fitness) {
                elite = i;
                elite_fitness = fitness;
            }
        }
        if (sample_copy(&opt->parent, &opt->population[elite], settings)) goto fail;
        opt->parent_fitness = elite_fitness;

        const size_t derived_count = opt->population_count / 6U;
        const size_t derived_start = opt->population_count - derived_count;
        if (ensure_batch_capacity(opt, derived_count)) goto fail;
        for (size_t j = 0U; j < derived_count; ++j) {
            Sample *candidate = &opt->batch_candidates[j];
            if (sample_copy(candidate, &opt->parent, settings)) goto fail;
            const size_t point_mutations = 2U +
                (size_t)pcg32_bounded(&opt->rng, 4U);
            for (size_t mutation = 0U; mutation < point_mutations; ++mutation) {
                const size_t index = (size_t)pcg32_bounded(&opt->rng,
                    (uint32_t)opt->allowed_count);
                (void)mutate_coordinate(opt, candidate, opt->allowed_coords[index]);
            }
            const size_t move = (size_t)pcg32_bounded(&opt->rng,
                FISSION_SA_OPERATORS);
            (void)apply_search_move(opt, candidate, move, nullptr);
        }
        if (evaluate_sample_batch(opt, opt->batch_candidates, derived_count)) goto fail;
        for (size_t j = 0U; j < derived_count; ++j) {
            if (sample_copy(&opt->population[derived_start + j],
                    &opt->batch_candidates[j], settings)) goto fail;
        }
        if (update_best_batch(opt, &opt->population[derived_start],
                derived_count) < 0) goto fail;
        elite = 0U;
        elite_fitness = heuristic_fitness(opt, &opt->population[0]);
        for (size_t i = 1U; i < opt->population_count; ++i) {
            const double fitness = heuristic_fitness(opt, &opt->population[i]);
            if (fitness > elite_fitness) {
                elite = i;
                elite_fitness = fitness;
            }
        }
        if (sample_copy(&opt->parent, &opt->population[elite], settings)) goto fail;
        opt->parent_fitness = elite_fitness;
    } else if (heuristic == HEURISTIC_TABU) {
        opt->tabu_capacity = opt->allowed_count;
        opt->tabu_tile = malloc(opt->tabu_capacity * sizeof(*opt->tabu_tile));
        opt->tabu_until = calloc(opt->tabu_capacity, sizeof(*opt->tabu_until));
        if (!opt->tabu_tile || !opt->tabu_until) goto fail;
        for (size_t i = 0; i < opt->tabu_capacity; ++i)
            opt->tabu_tile[i] = settings_tile_air(settings);
    }

    if (heuristic == HEURISTIC_SA && calibrate_sa_temperature(opt)) goto fail;
    *out = opt;
    return 0;
fail:
    opt_destroy(opt);
    return -1;
}

void opt_destroy(Opt *opt) {
    if (!opt) return;
    net_destroy(opt->net);
    for (size_t i = 0; i < opt->population_count; ++i)
        sample_destroy(&opt->population[i]);
    free(opt->population);
    for (size_t i = 0U; i < opt->batch_capacity; ++i)
        sample_destroy(&opt->batch_candidates[i]);
    free(opt->batch_candidates);
    for (size_t i = 0U; i < opt->clean_batch_capacity; ++i)
        sample_destroy(&opt->clean_batch_candidates[i]);
    free(opt->clean_batch_candidates);
    free(opt->tabu_tile);
    free(opt->tabu_until);
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) sample_destroy(&opt->children[i]);
    sample_destroy(&opt->parent);
    sample_destroy(&opt->best);
    evaluator_destroy(opt->evaluator);
    free(opt->allowed_coords);
    free(opt);
}

int opt_enable_gpu(Opt *opt, char *error, size_t error_size) {
    return opt && opt->evaluator
        ? evaluator_gpu_init(opt->evaluator, error, error_size)
        : -1;
}

int opt_switch_to_power(Opt *opt, Settings *settings) {
    if (!opt || !settings || opt->settings != settings ||
        settings->algorithm != ALGORITHM_PRE_OVERHAUL ||
        settings->goal != GOAL_EFFICIENCY || opt->efficiency_floor_enabled ||
        !isfinite(opt->best.value.efficiency)) return -1;

    const double floor = opt->best.value.efficiency;
    Net *replacement_net = nullptr;
    Pcg32 replacement_rng = opt->rng;
    if (opt->net) {
        const size_t feature_count = net_feature_count(opt->net);
        if (feature_count == 0U || feature_count > (size_t)INT32_MAX ||
            net_create(&replacement_net, (int)feature_count, &replacement_rng) ||
            net_configure_map(replacement_net, settings) ||
            net_append_trajectory(replacement_net, &opt->parent, settings)) {
            net_destroy(replacement_net);
            return -1;
        }
    }

    settings->goal = GOAL_POWER;
    opt->efficiency_floor_enabled = true;
    opt->efficiency_floor = floor;
    if (replacement_net) {
        net_destroy(opt->net);
        opt->net = replacement_net;
        opt->rng = replacement_rng;
        opt->n_stage = 0;
        opt->n_iteration = 0;
        opt->n_converge = 0;
        opt->infeasibility_penalty = 0.0;
        opt->inference_failed = false;
        opt->loss_pos = 0U;
        opt->loss_count = 0U;
        memset(opt->loss_history, 0, sizeof(opt->loss_history));
    }
    opt->parent_fitness = opt->heuristic == HEURISTIC_MLP
        ? current_fitness(opt, &opt->parent)
        : heuristic_fitness(opt, &opt->parent);
    opt->sa_stagnation = 0U;
    opt->sa_window_steps = 0U;
    opt->sa_window_accepted = 0U;
    opt->best_changed = true;
    return 0;
}

OptStatus opt_get_status(const Opt *opt) {
    if (!opt) return (OptStatus){};
    return (OptStatus){
        .best = &opt->best,
        .loss_history = opt->loss_history,
        .loss_history_count = opt->loss_count,
        .loss_history_next = opt->loss_pos,
        .seed = opt->seed,
        .total_steps = opt->total_steps,
        .total_evaluations = opt->total_evaluations,
        .episode = opt->n_episode,
        .stage = opt->n_stage,
        .iteration = opt->n_iteration,
        .heuristic = opt->heuristic,
        .power_mode = opt->efficiency_floor_enabled,
        .efficiency_floor = opt->efficiency_floor,
        .neural_net_enabled = opt->net != nullptr,
        .gpu_enabled = evaluator_gpu_enabled(opt->evaluator),
        .accessibility_profile_enabled = opt->evaluator &&
            opt->evaluator->accessibility_profile_enabled,
        .sa_temperature = opt->sa_temperature,
        .sa_stagnation = opt->sa_stagnation,
        .sa_window_steps = opt->sa_window_steps,
        .sa_window_accepted = opt->sa_window_accepted,
        .accessibility = opt->evaluator
            ? opt->evaluator->accessibility_stats : (CoolerAccessibilityStats){}
    };
}

const char *heuristic_name(Heuristic heuristic) {
    switch (heuristic) {
        case HEURISTIC_MLP: return "mlp";
        case HEURISTIC_SA: return "sa";
        case HEURISTIC_MGA: return "mga";
        case HEURISTIC_TABU: return "tabu";
    }
    return "unknown";
}

static int opt_step_sa(Opt *opt) {
    const Settings *s = opt->settings;
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) {
        Sample *candidate = &opt->children[i];
        if (sample_copy(candidate, &opt->parent, s)) return -1;
        const size_t move = weighted_choice(opt, opt->sa_operator_weights,
            FISSION_SA_OPERATORS);
        size_t executed_move = move;
        if (!apply_search_move(opt, candidate, move, &executed_move)) continue;
        if (evaluate_sample(opt, candidate)) return -1;

        const int improved_best = update_best(opt, candidate);
        if (improved_best < 0) return -1;
        if (improved_best) opt->sa_stagnation = 0U;
        else if (opt->sa_stagnation != UINT64_MAX) ++opt->sa_stagnation;

        const double candidate_fitness = heuristic_fitness(opt, candidate);
        const double delta = candidate_fitness - opt->parent_fitness;
        bool accept = delta >= 0.0;
        if (!accept && opt->sa_temperature > 0.0) {
            const double probability = exp(delta / opt->sa_temperature);
            accept = pcg32_unit(&opt->rng) < probability;
        }
        if (accept) {
            swap_samples(&opt->parent, candidate);
            opt->parent_fitness = candidate_fitness;
        }

        if (opt->sa_window_steps != UINT64_MAX) ++opt->sa_window_steps;
        if (accept && opt->sa_window_accepted != UINT64_MAX)
            ++opt->sa_window_accepted;
        const double scale = 1.0 + fabs(opt->parent_fitness);
        const double reward = improved_best ? 8.0 :
            (delta > 0.0 ? 3.0 + fmin(2.0, (delta / scale) * 20.0) :
                (accept ? 1.0 : 0.10));
        update_operator_weight(&opt->sa_operator_weights[executed_move], reward);

        opt->sa_temperature *= 0.99995;
        adapt_search_temperature(opt, opt->settings->sa_target_acceptance);
        const double temperature_floor = opt->sa_initial_temperature * 1e-8;
        if (opt->sa_temperature < temperature_floor)
            opt->sa_temperature = temperature_floor;
        uint64_t reheating_interval = (uint64_t)opt->allowed_count * 8U;
        if (reheating_interval < 4096U) reheating_interval = 4096U;
        if (opt->sa_stagnation >= reheating_interval) {
            const double reheated = opt->sa_initial_temperature * 0.25;
            if (opt->sa_temperature < reheated) opt->sa_temperature = reheated;
            opt->sa_stagnation = 0U;
        }
    }
    if (opt->n_iteration < INT32_MAX) ++opt->n_iteration;
    else opt->n_iteration = 0;
    if (opt->n_converge < opt->max_converge) ++opt->n_converge;
    else opt->n_converge = 0;
    ++opt->total_steps;
    return 0;
}

static int mga_refine_offspring(Opt *opt, Sample *offspring, bool *improved_global) {
    Sample *trial = &opt->children[1];
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (sample_copy(trial, offspring, opt->settings)) return -1;
        const size_t move = weighted_choice(opt, opt->sa_operator_weights,
            FISSION_SA_OPERATORS);
        size_t executed_move = move;
        if (!apply_search_move(opt, trial, move, &executed_move)) continue;
        if (evaluate_sample(opt, trial)) return -1;
        const int improved = update_best(opt, trial);
        if (improved < 0) return -1;
        if (improved) *improved_global = true;
        const double before = heuristic_fitness(opt, offspring);
        const double after = heuristic_fitness(opt, trial);
        const bool accepted = after > before;
        if (accepted) swap_samples(offspring, trial);
        const double reward = improved ? 8.0 : (accepted ? 3.0 : 0.10);
        update_operator_weight(&opt->sa_operator_weights[executed_move], reward);
    }
    return 0;
}

static size_t mga_elite_index(const Opt *opt, double *elite_fitness_out) {
    size_t elite = 0U;
    double elite_fitness = heuristic_fitness(opt, &opt->population[0]);
    for (size_t i = 1; i < opt->population_count; ++i) {
        const double fitness = heuristic_fitness(opt, &opt->population[i]);
        if (fitness > elite_fitness) {
            elite = i;
            elite_fitness = fitness;
        }
    }
    if (elite_fitness_out) *elite_fitness_out = elite_fitness;
    return elite;
}

static int opt_step_mga(Opt *opt) {
    Sample *offspring = &opt->children[0];
    double selection_scores[FISSION_MGA_POPULATION] = {0.0};
    const double diversity_before = mga_selection_scores(opt, selection_scores);
    const size_t parent_a = mga_tournament(opt, selection_scores);
    size_t parent_b = mga_tournament(opt, selection_scores);
    if (opt->population_count > 1U) {
        for (int retry = 0; parent_b == parent_a && retry < 4; ++retry)
            parent_b = mga_tournament(opt, selection_scores);
    }
    if (mga_crossover(opt, offspring, &opt->population[parent_a],
            &opt->population[parent_b])) return -1;

    const size_t mutation_count = mga_adaptive_mutation_count(opt, diversity_before);
    for (size_t i = 0; i < mutation_count; ++i) {
        const size_t index = (size_t)pcg32_bounded(&opt->rng,
            (uint32_t)opt->allowed_count);
        (void)mutate_coordinate(opt, offspring, opt->allowed_coords[index]);
    }
    const size_t structural_move = (size_t)pcg32_bounded(&opt->rng,
        FISSION_SA_OPERATORS);
    (void)apply_search_move(opt, offspring, structural_move, nullptr);
    if (evaluate_sample(opt, offspring)) return -1;

    bool improved_global = false;
    const int improved = update_best(opt, offspring);
    if (improved < 0) return -1;
    if (improved) improved_global = true;
    if (mga_refine_offspring(opt, offspring, &improved_global)) return -1;

    double elite_fitness = 0.0;
    const size_t elite = mga_elite_index(opt, &elite_fitness);
    size_t closest = SIZE_MAX;
    double closest_distance = INFINITY;
    size_t worst = SIZE_MAX;
    double worst_fitness = INFINITY;
    double population_fitness[FISSION_MGA_POPULATION];
    for (size_t i = 0; i < opt->population_count; ++i) {
        const double fitness = heuristic_fitness(opt, &opt->population[i]);
        population_fitness[i] = fitness;
        if (i == elite) continue;
        const double distance = mga_sample_distance(opt, offspring,
            &opt->population[i]);
        if (distance < closest_distance) {
            closest_distance = distance;
            closest = i;
        }
        if (fitness < worst_fitness) {
            worst = i;
            worst_fitness = fitness;
        }
    }

    const double child_fitness = heuristic_fitness(opt, offspring);
    qsort(population_fitness, opt->population_count,
        sizeof(population_fitness[0]), compare_double);
    const double lower_quartile = population_fitness[opt->population_count / 3U];
    const double duplicate_threshold = opt->allowed_count
        ? fmax(2.0, (double)opt->allowed_count / 24.0) /
            (double)opt->allowed_count : 0.0;
    bool replaced = false;
    if (closest != SIZE_MAX && closest_distance <= duplicate_threshold) {
        if (child_fitness > heuristic_fitness(opt, &opt->population[closest])) {
            if (sample_copy(&opt->population[closest], offspring, opt->settings)) return -1;
            replaced = true;
        }
    } else if (worst != SIZE_MAX && child_fitness >= lower_quartile) {
        if (sample_copy(&opt->population[worst], offspring, opt->settings)) return -1;
        replaced = true;
    }

    if (!replaced && worst != SIZE_MAX) {
        const uint32_t immigrant_denominator = diversity_before < 0.12 ? 12U : 64U;
        if (pcg32_bounded(&opt->rng, immigrant_denominator) == 0U) {
            if (randomize_sample(opt, &opt->population[worst])) return -1;
            const int immigrant_best = update_best(opt, &opt->population[worst]);
            if (immigrant_best < 0) return -1;
            if (immigrant_best) improved_global = true;
        }
    }

    size_t current_elite = mga_elite_index(opt, &elite_fitness);
    if (sample_copy(&opt->parent, &opt->population[current_elite], opt->settings)) return -1;
    opt->parent_fitness = elite_fitness;

    if (improved_global) opt->n_converge = 0;
    else if (opt->n_converge < opt->max_converge) ++opt->n_converge;

    if (opt->n_converge >= opt->max_converge) {
        bool already_replaced[FISSION_MGA_POPULATION] = {false};
        const double diversity = mga_population_diversity(opt);
        for (size_t n = 0; n < opt->population_count / 2U; ++n) {
            size_t weakest = SIZE_MAX;
            double weakest_fitness = INFINITY;
            for (size_t i = 0; i < opt->population_count; ++i) {
                if (i == current_elite || already_replaced[i]) continue;
                const double fitness = heuristic_fitness(opt, &opt->population[i]);
                if (weakest == SIZE_MAX || fitness < weakest_fitness) {
                    weakest = i;
                    weakest_fitness = fitness;
                }
            }
            if (weakest == SIZE_MAX) break;
            already_replaced[weakest] = true;
            if (n % 3U == 0U) {
                if (randomize_sample(opt, &opt->population[weakest])) return -1;
            } else {
                if (sample_copy(&opt->population[weakest], &opt->parent,
                        opt->settings)) return -1;
                size_t reseed_count = mga_adaptive_mutation_count(opt, diversity);
                if (reseed_count < 3U) reseed_count = 3U;
                for (size_t m = 0; m < reseed_count; ++m) {
                    const size_t index = (size_t)pcg32_bounded(&opt->rng,
                        (uint32_t)opt->allowed_count);
                    (void)mutate_coordinate(opt, &opt->population[weakest],
                        opt->allowed_coords[index]);
                }
                if (evaluate_sample(opt, &opt->population[weakest])) return -1;
            }
            const int immigrant_best = update_best(opt, &opt->population[weakest]);
            if (immigrant_best < 0) return -1;
            if (immigrant_best) improved_global = true;
        }
        current_elite = mga_elite_index(opt, &elite_fitness);
        if (sample_copy(&opt->parent, &opt->population[current_elite], opt->settings)) return -1;
        opt->parent_fitness = elite_fitness;
        opt->n_converge = 0;
        ++opt->n_episode;
    }

    if (opt->n_iteration < INT32_MAX) ++opt->n_iteration;
    else opt->n_iteration = 0;
    if ((uint64_t)opt->n_iteration >= (uint64_t)FISSION_MGA_POPULATION) {
        opt->n_iteration = 0;
        ++opt->n_episode;
    }
    ++opt->total_steps;
    return 0;
}

static bool tabu_candidate_blocked(const Opt *opt, const Sample *candidate) {
    for (size_t i = 0; i < opt->allowed_count; ++i) {
        if (opt->tabu_until[i] <= opt->total_steps) continue;
        const Coord c = opt->allowed_coords[i];
        const size_t index = state_index(opt->settings, c.x, c.y, c.z);
        if (candidate->state[index] != opt->parent.state[index] &&
            candidate->state[index] == opt->tabu_tile[i]) return true;
    }
    return false;
}

static int opt_step_tabu(Opt *opt) {
    Sample *candidate = &opt->children[0];
    Sample *best_admissible = &opt->children[1];
    Sample *best_overall = &opt->children[2];
    const double global_best_fitness = heuristic_fitness(opt, &opt->best);
    const double global_best_raw = raw_fitness(opt, &opt->best.value);
    double admissible_fitness = -INFINITY;
    double overall_fitness = -INFINITY;
    bool found_admissible = false;
    bool found_any = false;
    bool improved_global = false;
    size_t candidate_moves[FISSION_SA_OPERATORS];
    for (size_t i = 0U; i < FISSION_SA_OPERATORS; ++i) candidate_moves[i] = i;
    for (size_t i = FISSION_SA_OPERATORS; i > 1U; --i) {
        const size_t j = (size_t)pcg32_bounded(&opt->rng, (uint32_t)i);
        const size_t tmp = candidate_moves[i - 1U];
        candidate_moves[i - 1U] = candidate_moves[j];
        candidate_moves[j] = tmp;
    }

    const size_t candidate_count = (size_t)opt->settings->tabu_candidates;
    if (ensure_batch_capacity(opt, candidate_count)) return -1;
    size_t batch_count = 0U;
    for (size_t attempt = 0U; attempt < candidate_count; ++attempt) {
        Sample *proposal = &opt->batch_candidates[batch_count];
        if (sample_copy(proposal, &opt->parent, opt->settings)) return -1;
        const size_t move = attempt < FISSION_SA_OPERATORS
            ? candidate_moves[attempt]
            : (size_t)pcg32_bounded(&opt->rng, FISSION_SA_OPERATORS);
        if (!apply_search_move(opt, proposal, move, nullptr)) continue;
        ++batch_count;
    }
    if (evaluate_sample_batch(opt, opt->batch_candidates, batch_count)) return -1;
    const int improved_batch = update_best_batch(opt, opt->batch_candidates, batch_count);
    if (improved_batch < 0) return -1;
    if (improved_batch) improved_global = true;
    for (size_t attempt = 0U; attempt < batch_count; ++attempt) {
        candidate = &opt->batch_candidates[attempt];
        const double fitness = heuristic_fitness(opt, candidate);
        const bool aspiration = optimizer_feasible(opt, &candidate->value) &&
            raw_fitness(opt, &candidate->value) > global_best_raw &&
            fitness > global_best_fitness;
        const bool blocked = !aspiration && tabu_candidate_blocked(opt, candidate);

        if (!found_any || fitness > overall_fitness) {
            if (sample_copy(best_overall, candidate, opt->settings)) return -1;
            overall_fitness = fitness;
            found_any = true;
        }
        if (!blocked && (!found_admissible || fitness > admissible_fitness)) {
            if (sample_copy(best_admissible, candidate, opt->settings)) return -1;
            admissible_fitness = fitness;
            found_admissible = true;
        }
    }

    if (!found_any) {
        if (sample_copy(candidate, &opt->parent, opt->settings)) return -1;
        const Coord c = opt->allowed_coords[(size_t)pcg32_bounded(&opt->rng,
            (uint32_t)opt->allowed_count)];
        (void)mutate_coordinate(opt, candidate, c);
        if (evaluate_sample(opt, candidate)) return -1;
        const int improved = update_best(opt, candidate);
        if (improved < 0) return -1;
        if (improved) improved_global = true;
        if (sample_copy(best_overall, candidate, opt->settings)) return -1;
        overall_fitness = heuristic_fitness(opt, candidate);
        found_any = true;
    }

    Sample *selected = found_admissible ? best_admissible : best_overall;
    const double selected_fitness = found_admissible
        ? admissible_fitness : overall_fitness;

    for (size_t i = 0; i < opt->allowed_count; ++i) {
        const Coord c = opt->allowed_coords[i];
        const size_t index = state_index(opt->settings, c.x, c.y, c.z);
        const int old_tile = opt->parent.state[index];
        if (selected->state[index] == old_tile) continue;
        opt->tabu_tile[i] = old_tile;
        uint64_t tenure_pressure = opt->sa_stagnation /
            (opt->allowed_count ? (uint64_t)opt->allowed_count : 1U);
        const uint64_t min_tenure = (uint64_t)opt->settings->tabu_min_tenure;
        const uint64_t max_tenure = (uint64_t)opt->settings->tabu_max_tenure;
        if (tenure_pressure > max_tenure - min_tenure)
            tenure_pressure = max_tenure - min_tenure;
        const uint64_t random_span = max_tenure - min_tenure - tenure_pressure + 1U;
        const uint64_t tenure = min_tenure + tenure_pressure +
            (uint64_t)pcg32_bounded(&opt->rng, (uint32_t)random_span);
        opt->tabu_until[i] = opt->total_steps > UINT64_MAX - tenure - 1U
            ? UINT64_MAX : opt->total_steps + tenure + 1U;
    }
    if (sample_copy(&opt->parent, selected, opt->settings)) return -1;
    opt->parent_fitness = selected_fitness;

    if (improved_global) opt->sa_stagnation = 0U;
    else if (opt->sa_stagnation != UINT64_MAX) ++opt->sa_stagnation;

    uint64_t restart_interval = (uint64_t)opt->allowed_count * 12U;
    if (restart_interval < 4096U) restart_interval = 4096U;
    if (opt->sa_stagnation >= restart_interval) {
        size_t diversification_moves = opt->allowed_count / 16U;
        if (diversification_moves < 4U) diversification_moves = 4U;
        if (diversification_moves > 24U) diversification_moves = 24U;
        for (size_t i = 0U; i < diversification_moves; ++i) {
            const size_t move = weighted_choice(opt, opt->sa_operator_weights,
                FISSION_SA_OPERATORS);
            (void)apply_search_move(opt, &opt->parent, move, nullptr);
        }
        if (evaluate_sample(opt, &opt->parent)) return -1;
        const int improved = update_best(opt, &opt->parent);
        if (improved < 0) return -1;
        opt->parent_fitness = heuristic_fitness(opt, &opt->parent);
        memset(opt->tabu_until, 0, opt->tabu_capacity * sizeof(*opt->tabu_until));
        for (size_t i = 0; i < opt->tabu_capacity; ++i)
            opt->tabu_tile[i] = settings_tile_air(opt->settings);
        opt->sa_stagnation = 0U;
        ++opt->n_episode;
    }

    if (opt->n_iteration < INT32_MAX) ++opt->n_iteration;
    else opt->n_iteration = 0;
    ++opt->total_steps;
    return 0;
}

int opt_step(Opt *opt, double *loss_out) {
    if (!opt || !opt->settings) return -1;
    const Settings *s = opt->settings;
    if (loss_out) *loss_out = NAN;
    if (opt->heuristic == HEURISTIC_SA) return opt_step_sa(opt);
    if (opt->heuristic == HEURISTIC_MGA) return opt_step_mga(opt);
    if (opt->heuristic == HEURISTIC_TABU) return opt_step_tabu(opt);

    if (opt->n_stage == -2) {
        if (!opt->n_iteration) {
            opt->n_stage = -1;
            double prediction = 0.0;
            if (net_infer(opt->net, &opt->parent, s, &prediction) != 0) return -1;
            opt->parent_fitness = prediction;
            opt->inference_failed = true;
        } else {
            double loss = NAN;
            if (net_train(opt->net, &opt->rng, &loss)) return -1;
            opt->loss_history[opt->loss_pos] = loss;
            opt->loss_pos = (opt->loss_pos + 1U) % FISSION_LOSS_HISTORY;
            if (opt->loss_count < FISSION_LOSS_HISTORY) ++opt->loss_count;
            if (loss_out) *loss_out = loss;
            --opt->n_iteration;
            ++opt->total_steps;
            return 0;
        }
    }

    if (opt->n_converge == opt->max_converge) {
        opt->n_iteration = 0;
        opt->n_converge = 0;
        if (opt->n_stage == -1) {
            opt->n_stage = 0;
            ++opt->n_episode;
            if (opt->inference_failed && restart(opt)) return -1;
            net_new_trajectory(opt->net);
            if (net_append_trajectory(opt->net, &opt->parent, s)) return -1;
        } else if (optimizer_feasible(opt, &opt->parent.value) || opt->infeasibility_penalty > 1e8) {
            opt->infeasibility_penalty = 0.0;
            if (opt->net) {
                opt->n_stage = -2;
                const double target = optimizer_feasible(opt, &opt->parent.value) ? raw_fitness(opt, &opt->parent.value) : 0.0;
                if (net_finish_trajectory(opt->net, target)) return -1;
                opt->n_iteration = (int)((net_trajectory_length(opt->net) * (size_t)FISSION_N_EPOCH +
                    (size_t)FISSION_N_MINIBATCH - 1U) / (size_t)FISSION_N_MINIBATCH);
                ++opt->total_steps;
                return 0;
            }
            opt->n_stage = 0;
            ++opt->n_episode;
            if (restart(opt)) return -1;
        } else {
            ++opt->n_stage;
            if (opt->infeasibility_penalty != 0.0) opt->infeasibility_penalty *= 2.0;
            else opt->infeasibility_penalty = pcg32_unit(&opt->rng);
        }
        opt->parent_fitness = current_fitness(opt, &opt->parent);
    }

    if (!opt->n_episode && !opt->n_stage && !opt->n_iteration &&
        optimizer_feasible(opt, &opt->parent.value)) {
        if (update_best(opt, &opt->parent) < 0) return -1;
    }

    int best_child = 0;
    double best_fitness = -INFINITY;
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) {
        Sample *child = &opt->children[i];
        if (sample_copy(child, &opt->parent, s)) return -1;
        const double baseline_quality = heuristic_fitness(opt, &opt->parent);
        size_t executed_move = 0U;
        int changed = apply_search_move(opt, child,
            weighted_choice(opt, opt->sa_operator_weights, FISSION_SA_OPERATORS),
            &executed_move);
        if (!changed) {
            const Coord c = opt->allowed_coords[(size_t)pcg32_bounded(&opt->rng,
                (uint32_t)opt->allowed_count)];
            changed = mutate_coordinate(opt, child, c);
            executed_move = SA_MOVE_SINGLE;
        }
        if (!changed) continue;
        if (evaluate_sample(opt, child)) return -1;
        if (update_best(opt, child) < 0) return -1;
        const double measured_quality = heuristic_fitness(opt, child);
        update_operator_weight(&opt->sa_operator_weights[executed_move],
            measured_quality > baseline_quality ? 3.0 : 0.10);
        const double fitness = current_fitness(opt, child);
        if (!i || fitness > best_fitness) {
            best_child = i;
            best_fitness = fitness;
        }
    }

    Sample *child = &opt->children[best_child];
    if (best_fitness >= opt->parent_fitness) {
        if (best_fitness > opt->parent_fitness) {
            opt->parent_fitness = best_fitness;
            opt->n_converge = 0;
            if (opt->n_stage == -1) opt->inference_failed = false;
        }
        swap_samples(&opt->parent, child);
        if (opt->net && opt->n_stage != -1 && net_append_trajectory(opt->net, &opt->parent, s)) return -1;
    }
    ++opt->n_converge;
    ++opt->n_iteration;
    ++opt->total_steps;
    return 0;
}
