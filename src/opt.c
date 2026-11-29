#include "fission.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static size_t volume_of(const Settings *s) {
    return (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
}

static int evaluate_sample(Opt *opt, Sample *sample) {
    if (opt->total_evaluations != UINT64_MAX) ++opt->total_evaluations;
    return evaluator_run(&opt->evaluator, sample->state, &sample->value);
}

static bool feasible(const Opt *opt, const Evaluation *x) {
    return !opt->settings->ensure_heat_neutral || x->net_heat <= 0.0;
}

static double raw_fitness(const Opt *opt, const Evaluation *x) {
    switch (opt->settings->goal) {
        case GOAL_BREEDER: return x->avg_breed;
        case GOAL_EFFICIENCY:
            return opt->settings->ensure_heat_neutral ? (x->efficiency - 1.0) * x->duty_cycle : x->efficiency - 1.0;
        case GOAL_POWER:
        default: return x->avg_mult;
    }
}

static double feasible_fitness(const Opt *opt, const Evaluation *value) {
    const double score = raw_fitness(opt, value);
    const double scale = fmax(opt->settings->fuel_base_heat, value->heat);
    const double excess_cooling = fmax(0.0, -value->net_heat) / scale;
    const double waste = (double)value->invalid_count + excess_cooling;
    return score - waste * (1.0 + fabs(score)) * 1e-9;
}

static double current_fitness(Opt *opt, const Sample *x) {
    if (opt->n_stage == -1) {
        double prediction = 0.0;
        if (net_infer(opt->net, x, opt->settings, &prediction) == 0) return prediction;
        return 0.0;
    }
    if (opt->n_stage == -2) return 0.0;
    if (feasible(opt, &x->value)) return feasible_fitness(opt, &x->value);
    const double scale = fmax(opt->settings->fuel_base_heat, x->value.heat);
    return raw_fitness(opt, &x->value) -
        x->value.net_heat / scale * opt->infeasibility_penalty;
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

static int choose_random_allowed_tile_except(Opt *opt, const Sample *sample, int n_sym,
        bool include_air, int excluded_tile) {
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

static int choose_random_allowed_tile(Opt *opt, const Sample *sample, int n_sym, bool include_air) {
    return choose_random_allowed_tile_except(opt, sample, n_sym, include_air, -1);
}

static int mutate_fuel_line(Opt *opt, Sample *sample);

/* Initialization deliberately samples by tile family rather than uniformly
   across all 32 non-air tile IDs. A uniform tile draw overwhelmingly favours
   coolers (30 of the 32 IDs), leaving too few fuel cells and moderators for
   useful starting geometries. */
static int choose_initial_tile(Opt *opt, const Sample *sample, int n_sym) {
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
    const int n_sym = get_n_sym(opt, c.x, c.y, c.z);
    const int old_tile = sample->state[state_index(opt->settings, c.x, c.y, c.z)];
    if (old_tile != TILE_AIR) sample->limit[old_tile] += n_sym;

    const int new_tile = choose_random_allowed_tile_except(opt, sample, n_sym, true, old_tile);
    if (new_tile < 0) {
        if (old_tile != TILE_AIR) sample->limit[old_tile] -= n_sym;
        return 0;
    }
    if (new_tile != TILE_AIR) sample->limit[new_tile] -= n_sym;
    set_tile_with_sym(opt, sample, c.x, c.y, c.z, new_tile);
    return 1;
}

static void swap_samples(Sample *a, Sample *b) {
    int *state_tmp = a->state;
    a->state = b->state;
    b->state = state_tmp;

    int limits_tmp[TILE_COUNT];
    memcpy(limits_tmp, a->limit, sizeof(limits_tmp));
    memcpy(a->limit, b->limit, sizeof(a->limit));
    memcpy(b->limit, limits_tmp, sizeof(b->limit));

    Evaluation value_tmp = a->value;
    a->value = b->value;
    b->value = value_tmp;
}

static int randomize_sample(Opt *opt, Sample *sample) {
    const Settings *s = opt->settings;
    shuffle_coords(opt);
    memcpy(sample->limit, s->limit, sizeof(sample->limit));
    const size_t volume = volume_of(s);
    for (size_t i = 0; i < volume; ++i) sample->state[i] = TILE_AIR;
    const double density = s->init_min_occupancy +
        pcg32_unit(&opt->rng) * (s->init_max_occupancy - s->init_min_occupancy);
    for (size_t i = 0; i < opt->allowed_count; ++i) {
        if (pcg32_unit(&opt->rng) >= density) continue;
        const Coord c = opt->allowed_coords[i];
        const int n_sym = get_n_sym(opt, c.x, c.y, c.z);
        const int new_tile = choose_initial_tile(opt, sample, n_sym);
        if (new_tile < 0) continue;
        sample->limit[new_tile] -= n_sym;
        set_tile_with_sym(opt, sample, c.x, c.y, c.z, new_tile);
    }
    /* One quarter of random starts receive a small fuel/moderator seed. This
       supplies a minority of structurally informed starts without making the
       whole population converge on the same initial geometry. */
    if (pcg32_bounded(&opt->rng, 4U) == 0U) {
        const int line_seeds = 1 + (int)pcg32_bounded(&opt->rng, 2U);
        for (int i = 0; i < line_seeds; ++i) (void)mutate_fuel_line(opt, sample);
    }
    return evaluate_sample(opt, sample);
}

static int restart(Opt *opt) {
    return randomize_sample(opt, &opt->parent);
}

static double heuristic_fitness(const Opt *opt, const Sample *sample) {
    const double score = raw_fitness(opt, &sample->value);
    const double scale = fmax(opt->settings->fuel_base_heat, sample->value.heat);
    if (!feasible(opt, &sample->value)) {
        const double violation = fmax(0.0, sample->value.net_heat) / scale;
        const double stagnation = opt->max_converge > 0
            ? fmin(1.0, (double)opt->n_converge / (double)opt->max_converge) : 0.0;
        const double penalty = 2.0 + 8.0 * stagnation;
        return score - violation * (1.0 + fabs(score)) * penalty;
    }

    /* Preserve the requested objective as the dominant term, but break exact
       score plateaus in favour of fewer inactive moderators and less unused
       cooling. This is intentionally too small to trade away real output. */
    return feasible_fitness(opt, &sample->value);
}

static double secondary_waste(const Settings *settings, const Evaluation *value) {
    const double scale = fmax(settings->fuel_base_heat, value->heat);
    return (double)value->invalid_count + fmax(0.0, -value->net_heat) / scale;
}

static int update_best(Opt *opt, const Sample *candidate) {
    /* Child 4 is reserved as incumbent-cleanup scratch space. Ranking the
       cleaned candidate matters because removing an inactive block can open
       an accessibility path and change the final cooling/duty-cycle metrics. */
    Sample *cleaned = &opt->children[3];
    if (sample_copy(cleaned, candidate, opt->settings)) return -1;
    for (size_t i = 0; i < cleaned->value.invalid_count; ++i) {
        const Coord c = cleaned->value.invalid_tiles[i];
        const size_t index = state_index(opt->settings, c.x, c.y, c.z);
        const int tile = cleaned->state[index];
        if (tile != TILE_AIR) {
            ++cleaned->limit[tile];
            cleaned->state[index] = TILE_AIR;
        }
    }
    if (evaluator_run(&opt->evaluator, cleaned->state, &cleaned->value)) return -1;
    if (!feasible(opt, &cleaned->value)) return 0;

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


static int set_coordinate_tile(Opt *opt, Sample *sample, Coord c, int new_tile) {
    const int n_sym = get_n_sym(opt, c.x, c.y, c.z);
    const size_t index = state_index(opt->settings, c.x, c.y, c.z);
    const int old_tile = sample->state[index];
    if (old_tile == new_tile) return 1;

    if (old_tile != TILE_AIR) sample->limit[old_tile] += n_sym;
    if (new_tile != TILE_AIR &&
        sample->limit[new_tile] >= 0 && sample->limit[new_tile] < n_sym) {
        if (old_tile != TILE_AIR) sample->limit[old_tile] -= n_sym;
        return 0;
    }
    if (new_tile != TILE_AIR) sample->limit[new_tile] -= n_sym;
    set_tile_with_sym(opt, sample, c.x, c.y, c.z, new_tile);
    return 1;
}

static bool coord_in_box(Coord c, const int lo[3], const int hi[3]) {
    return c.x >= lo[0] && c.x <= hi[0] &&
        c.y >= lo[1] && c.y <= hi[1] &&
        c.z >= lo[2] && c.z <= hi[2];
}

/* Rebuild block counters after crossover. When a mixed child exceeds a finite
   inventory, trim inherited blocks outside the donor's spatial module first.
   This preserves useful fuel/moderator/cooler subassemblies whenever possible. */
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
        /* Pass zero removes from outside the inherited module; pass one is a
           last resort when the donor module itself exceeds the inventory. */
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
    /* Keep a long memory of operator quality, but cap the range so one early
       lucky result cannot permanently starve the other operators. */
    if (reward < 0.10) reward = 0.10;
    if (reward > 8.0) reward = 8.0;
    *weight = 0.90 * *weight + 0.10 * reward;
    if (!isfinite(*weight) || *weight < 0.10) *weight = 0.10;
    if (*weight > 8.0) *weight = 8.0;
}

static void remove_coordinate(Opt *opt, Sample *sample, Coord c, size_t *removed_count) {
    const size_t index = state_index(opt->settings, c.x, c.y, c.z);
    const int old_tile = sample->state[index];
    if (old_tile == TILE_AIR) return;
    sample->limit[old_tile] += get_n_sym(opt, c.x, c.y, c.z);
    set_tile_with_sym(opt, sample, c.x, c.y, c.z, TILE_AIR);
    if (*removed_count < opt->alns_removed_capacity)
        opt->alns_removed[(*removed_count)++] = c;
}

static size_t alns_target_removals(Opt *opt) {
    const uint64_t interval = (uint64_t)opt->allowed_count * 8U;
    const double stagnation = interval
        ? fmin(1.0, (double)opt->sa_stagnation / (double)interval) : 0.0;
    const size_t base_pct = 5U + (size_t)pcg32_bounded(&opt->rng, 11U); /* 5..15% */
    const size_t extra_pct = (size_t)floor(stagnation * 15.0 + 0.5);
    size_t pct = base_pct + extra_pct;
    if (pct > 30U) pct = 30U;
    size_t target = (opt->allowed_count * pct + 99U) / 100U;
    if (!target) target = 1U;
    if (target > opt->allowed_count) target = opt->allowed_count;
    return target;
}

static size_t alns_destroy_random(Opt *opt, Sample *sample) {
    size_t removed = 0U;
    const size_t target = alns_target_removals(opt);
    for (size_t i = opt->allowed_count; i > 1U; --i) {
        const size_t j = (size_t)pcg32_bounded(&opt->rng, (uint32_t)i);
        const Coord tmp = opt->allowed_coords[i - 1U];
        opt->allowed_coords[i - 1U] = opt->allowed_coords[j];
        opt->allowed_coords[j] = tmp;
    }
    for (size_t i = 0; i < opt->allowed_count && removed < target; ++i)
        remove_coordinate(opt, sample, opt->allowed_coords[i], &removed);
    return removed;
}

static size_t alns_destroy_region(Opt *opt, Sample *sample) {
    const Settings *s = opt->settings;
    const Coord center = opt->allowed_coords[
        (size_t)pcg32_bounded(&opt->rng, (uint32_t)opt->allowed_count)];
    const int rx = 1 + (int)pcg32_bounded(&opt->rng, 2U);
    const int ry = 1 + (int)pcg32_bounded(&opt->rng, 2U);
    const int rz = 1 + (int)pcg32_bounded(&opt->rng, 2U);
    const size_t target = alns_target_removals(opt);
    size_t removed = 0U;

    for (size_t i = 0; i < opt->allowed_count && removed < target; ++i) {
        const Coord c = opt->allowed_coords[i];
        if (abs(c.x - center.x) <= rx && abs(c.y - center.y) <= ry &&
            abs(c.z - center.z) <= rz)
            remove_coordinate(opt, sample, c, &removed);
    }
    (void)s;
    if (!removed) return alns_destroy_random(opt, sample);
    return removed;
}

static size_t alns_destroy_tile_group(Opt *opt, Sample *sample) {
    const Settings *s = opt->settings;
    int selected_tile = TILE_AIR;
    for (size_t tries = 0; tries < opt->allowed_count; ++tries) {
        const Coord c = opt->allowed_coords[
            (size_t)pcg32_bounded(&opt->rng, (uint32_t)opt->allowed_count)];
        const int tile = sample->state[state_index(s, c.x, c.y, c.z)];
        if (tile != TILE_AIR) {
            selected_tile = tile;
            break;
        }
    }
    if (selected_tile == TILE_AIR) return alns_destroy_random(opt, sample);

    size_t removed = 0U;
    const size_t target = alns_target_removals(opt);
    for (size_t i = 0; i < opt->allowed_count && removed < target; ++i) {
        const Coord c = opt->allowed_coords[i];
        if (sample->state[state_index(s, c.x, c.y, c.z)] == selected_tile &&
            pcg32_bounded(&opt->rng, 3U) != 0U)
            remove_coordinate(opt, sample, c, &removed);
    }
    if (!removed) return alns_destroy_random(opt, sample);
    return removed;
}

static bool coordinate_in_bounds(const Settings *s, int x, int y, int z) {
    return x >= 0 && x < s->size_x && y >= 0 && y < s->size_y &&
        z >= 0 && z < s->size_z;
}

/* Swap complete symmetry orbits. The capacity check accounts for different
   orbit sizes (for example, a centre-plane orbit versus an off-centre orbit),
   so this move preserves inventory feasibility rather than assuming the two
   orbit sizes are equal. */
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

/* Change a small connected group of symmetry orbits in one evaluated move.
   This provides a controlled escape from layouts that require coordinated
   changes but would be difficult to traverse one block at a time. */
static int mutate_cluster(Opt *opt, Sample *sample) {
    enum { MAX_CLUSTER = 6 };
    const Coord center = opt->allowed_coords[(size_t)pcg32_bounded(&opt->rng,
        (uint32_t)opt->allowed_count)];
    Coord selected[MAX_CLUSTER];
    size_t selected_count = 1U;
    selected[0] = center;
    const size_t target = 2U + (size_t)pcg32_bounded(&opt->rng, MAX_CLUSTER - 1U);

    /* Grow a six-connected cluster instead of sampling an arbitrary set of
       coordinates from the centre's 3x3x3 box. Reservoir sampling selects
       uniformly from the current frontier without allocating a candidate list. */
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

/* Replace a cooler without disturbing the surrounding fuel/moderator layout.
   Prefer cooler candidates whose local activation conditions match the
   evaluator's adjacency rules, while retaining a random fallback for sites
   that do not match one of the guided normal-cooler patterns. */
static size_t alns_guided_candidates(Opt *opt, const Sample *sample, Coord c,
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
    const size_t guided_count = alns_guided_candidates(opt, sample, c,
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

/* Relocate an existing cooler orbit into an air orbit. Because symmetry
   orbits can represent different numbers of physical blocks, account for
   their multiplicity before committing the move. */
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

        /* Even unlimited inventories retain a negative remaining-count
           counter (configured -1 minus placed blocks) for checkpoint
           consistency, so update it for every relocation. */
        sample->limit[tile] = (int)remaining;
        set_tile_with_sym(opt, sample, from.x, from.y, from.z, TILE_AIR);
        set_tile_with_sym(opt, sample, to.x, to.y, to.z, tile);
        return 1;
    }
    return 0;
}

/* Build a cell--moderator--cell ray along a canonical positive axis. Before
   applying the change, verify all tile inventories so a failed proposal never
   leaves a partially modified candidate. */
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

/* Keep the proposal acceptance rate near a useful target. A bounded
   multiplicative controller adapts to score scale and move size without
   requiring a hand-tuned cooling schedule for every reactor configuration. */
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

/* Remove a fuel-cell/moderator ray as one structural unit. The evaluator
   grants a fuel-cell multiplier only when another cell is visible through a
   contiguous moderator run, so removing these pieces independently is a
   poor destroy move. */
static size_t alns_destroy_fuel_line(Opt *opt, Sample *sample) {
    const Settings *s = opt->settings;
    Coord seed = {0, 0, 0};
    bool found = false;
    for (size_t tries = 0; tries < opt->allowed_count; ++tries) {
        const Coord c = opt->allowed_coords[
            (size_t)pcg32_bounded(&opt->rng, (uint32_t)opt->allowed_count)];
        if (sample->state[state_index(s, c.x, c.y, c.z)] == TILE_CELL) {
            seed = c;
            found = true;
            break;
        }
    }
    if (!found) return alns_destroy_random(opt, sample);

    size_t removed = 0U;
    remove_coordinate(opt, sample, seed, &removed);
    static const int dx[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy[6] = {0, 0, -1, 1, 0, 0};
    static const int dz[6] = {0, 0, 0, 0, -1, 1};
    for (int direction = 0; direction < 6; ++direction) {
        int x = seed.x, y = seed.y, z = seed.z;
        for (int distance = 1; distance <= FISSION_NEUTRON_REACH + 1; ++distance) {
            x += dx[direction];
            y += dy[direction];
            z += dz[direction];
            if (!coordinate_in_bounds(s, x, y, z)) break;
            const int tile = sample->state[state_index(s, x, y, z)];
            if (tile == TILE_MODERATOR) {
                remove_coordinate(opt, sample, (Coord){x, y, z}, &removed);
                continue;
            }
            if (tile == TILE_CELL) remove_coordinate(opt, sample,
                (Coord){x, y, z}, &removed);
            break;
        }
    }
    return removed ? removed : alns_destroy_random(opt, sample);
}

/* Destroy a local group of cooling blocks independently of their exact tile
   subtype. This lets repair reconsider cooler choice and adjacency together,
   instead of preserving a potentially unproductive cooler arrangement. */
static size_t alns_destroy_cooler_cluster(Opt *opt, Sample *sample) {
    const Settings *s = opt->settings;
    size_t seed_index = SIZE_MAX;
    size_t seen = 0U;
    for (size_t i = 0; i < opt->allowed_count; ++i) {
        const Coord c = opt->allowed_coords[i];
        const int tile = sample->state[state_index(s, c.x, c.y, c.z)];
        if (tile >= TILE_CELL) continue;
        ++seen;
        if ((size_t)pcg32_bounded(&opt->rng, (uint32_t)seen) == 0U) seed_index = i;
    }
    if (seed_index == SIZE_MAX) return alns_destroy_random(opt, sample);

    const Coord center = opt->allowed_coords[seed_index];
    const size_t target = alns_target_removals(opt);
    size_t removed = 0U;
    for (size_t i = 0; i < opt->allowed_count && removed < target; ++i) {
        const Coord c = opt->allowed_coords[i];
        if (abs(c.x - center.x) > 1 || abs(c.y - center.y) > 1 ||
            abs(c.z - center.z) > 1) continue;
        const int tile = sample->state[state_index(s, c.x, c.y, c.z)];
        if (tile < TILE_CELL) remove_coordinate(opt, sample, c, &removed);
    }
    if (!removed) return alns_destroy_random(opt, sample);
    return removed;
}

static int alns_repair_random(Opt *opt, Sample *sample, size_t removed_count) {
    for (size_t i = 0; i < removed_count; ++i) {
        const Coord c = opt->alns_removed[i];
        const int n_sym = get_n_sym(opt, c.x, c.y, c.z);
        const int tile = choose_random_allowed_tile(opt, sample, n_sym, false);
        if (tile >= 0 && !set_coordinate_tile(opt, sample, c, tile)) return -1;
    }
    return evaluate_sample(opt, sample);
}

static int append_repair_candidate(Opt *opt, const Sample *sample, Coord c,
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

static size_t alns_guided_candidates(Opt *opt, const Sample *sample, Coord c,
        int *candidates, size_t capacity) {
    size_t count = 0U;
    (void)append_repair_candidate(opt, sample, c, TILE_CELL,
        candidates, &count, capacity);
    (void)append_repair_candidate(opt, sample, c, TILE_MODERATOR,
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

    /* These choices follow the evaluator's actual local activation rules.
       Normal coolers are used here so this operator does not introduce the
       separate accessibility requirement of the active variants. */
    if (near_cell) {
        (void)append_repair_candidate(opt, sample, c, TILE_WATER,
            candidates, &count, capacity);
        (void)append_repair_candidate(opt, sample, c, TILE_REDSTONE,
            candidates, &count, capacity);
        (void)append_repair_candidate(opt, sample, c, TILE_CRYOTHEUM,
            candidates, &count, capacity);
    }
    if (near_moderator) {
        (void)append_repair_candidate(opt, sample, c, TILE_QUARTZ,
            candidates, &count, capacity);
        (void)append_repair_candidate(opt, sample, c, TILE_GLOWSTONE,
            candidates, &count, capacity);
        (void)append_repair_candidate(opt, sample, c, TILE_MAGNESIUM,
            candidates, &count, capacity);
    }
    if (casing > 0) {
        (void)append_repair_candidate(opt, sample, c, TILE_LAPIS,
            candidates, &count, capacity);
        (void)append_repair_candidate(opt, sample, c, TILE_MAGNESIUM,
            candidates, &count, capacity);
        if (casing >= 3)
            (void)append_repair_candidate(opt, sample, c, TILE_ENDERIUM,
                candidates, &count, capacity);
    }
    if (near_water && near_redstone)
        (void)append_repair_candidate(opt, sample, c, TILE_GOLD,
            candidates, &count, capacity);
    if (count == 2U && !near_cell && !near_moderator && casing == 0) {
        (void)append_repair_candidate(opt, sample, c, TILE_WATER,
            candidates, &count, capacity);
        (void)append_repair_candidate(opt, sample, c, TILE_QUARTZ,
            candidates, &count, capacity);
    }
    return count;
}

static int alns_repair_greedy(Opt *opt, Sample *sample, size_t removed_count,
        bool *improved_global) {
    enum { MAX_REPAIR_CANDIDATES = 8, MAX_GUIDED_EVALUATIONS = 20,
           MAX_GUIDED_POSITIONS = 8 };
    Sample *trial = &opt->children[1];
    size_t evaluations = 0U;
    size_t positions = removed_count < MAX_GUIDED_POSITIONS
        ? removed_count : MAX_GUIDED_POSITIONS;
    if (positions == 0U) return 0;

    /* Visit a random subset of removed orbits. A hard evaluation budget keeps
       ALNS from spending dozens of full reactor evaluations on every step. */
    const size_t offset = (size_t)pcg32_bounded(&opt->rng, (uint32_t)removed_count);
    for (size_t p = 0; p < positions && evaluations < MAX_GUIDED_EVALUATIONS; ++p) {
        const Coord c = opt->alns_removed[(offset + p) % removed_count];
        if (sample->state[state_index(opt->settings, c.x, c.y, c.z)] != TILE_AIR) continue;
        int candidates[MAX_REPAIR_CANDIDATES];
        const size_t candidate_count = alns_guided_candidates(opt, sample, c,
            candidates, MAX_REPAIR_CANDIDATES);
        double best_fitness = heuristic_fitness(opt, sample);
        bool found = false;
        for (size_t j = 0; j < candidate_count && evaluations < MAX_GUIDED_EVALUATIONS; ++j) {
            if (sample_copy(trial, sample, opt->settings)) return -1;
            if (!set_coordinate_tile(opt, trial, c, candidates[j])) continue;
            if (evaluate_sample(opt, trial)) return -1;
            ++evaluations;
            const int improved_best = update_best(opt, trial);
            if (improved_best < 0) return -1;
            if (improved_best) *improved_global = true;
            const double fitness = heuristic_fitness(opt, trial);
            if (fitness > best_fitness) {
                best_fitness = fitness;
                if (sample_copy(sample, trial, opt->settings)) return -1;
                found = true;
            }
        }
        (void)found;
    }
    return 0;
}

/* Regret repair compares the best and second-best placements at several
   removed positions. It commits the position whose second-best alternative
   is most damaging, which helps reserve scarce, high-value placements for
   the coordinates where they matter most. The full-evaluation budget is
   deliberately bounded because each trial evaluates the entire reactor. */
static int alns_repair_regret(Opt *opt, Sample *sample, size_t removed_count,
        bool *improved_global) {
    enum { MAX_REPAIR_CANDIDATES = 8, MAX_POSITIONS = 3,
           MAX_GUIDED_EVALUATIONS = 20 };
    Sample *trial = &opt->children[1];
    if (!removed_count) return 0;

    size_t evaluations = 0U;
    const size_t positions = removed_count < MAX_POSITIONS
        ? removed_count : MAX_POSITIONS;
    const size_t offset = (size_t)pcg32_bounded(&opt->rng, (uint32_t)removed_count);
    size_t chosen_removed_index = SIZE_MAX;
    int chosen_tile = -1;
    double greatest_regret = -INFINITY;

    for (size_t p = 0; p < positions && evaluations < MAX_GUIDED_EVALUATIONS; ++p) {
        const size_t removed_index = (offset + p) % removed_count;
        const Coord c = opt->alns_removed[removed_index];
        if (sample->state[state_index(opt->settings, c.x, c.y, c.z)] != TILE_AIR)
            continue;

        int candidates[MAX_REPAIR_CANDIDATES];
        const size_t candidate_count = alns_guided_candidates(opt, sample, c,
            candidates, MAX_REPAIR_CANDIDATES);
        const double base_fitness = heuristic_fitness(opt, sample);
        double best_fitness = -INFINITY;
        double second_fitness = -INFINITY;
        int best_tile = -1;
        for (size_t j = 0; j < candidate_count &&
                evaluations < MAX_GUIDED_EVALUATIONS; ++j) {
            if (sample_copy(trial, sample, opt->settings)) return -1;
            if (!set_coordinate_tile(opt, trial, c, candidates[j])) continue;
            if (evaluate_sample(opt, trial)) return -1;
            ++evaluations;
            const int improved = update_best(opt, trial);
            if (improved < 0) return -1;
            if (improved) *improved_global = true;
            const double fitness = heuristic_fitness(opt, trial);
            if (fitness > best_fitness) {
                second_fitness = best_fitness;
                best_fitness = fitness;
                best_tile = candidates[j];
            } else if (fitness > second_fitness) {
                second_fitness = fitness;
            }
        }
        if (best_tile < 0 || best_fitness <= base_fitness) continue;
        const double alternative = isfinite(second_fitness)
            ? second_fitness : base_fitness;
        const double regret = best_fitness - alternative;
        if (regret > greatest_regret) {
            greatest_regret = regret;
            chosen_removed_index = removed_index;
            chosen_tile = best_tile;
        }
    }

    if (chosen_removed_index != SIZE_MAX) {
        const Coord c = opt->alns_removed[chosen_removed_index];
        if (!set_coordinate_tile(opt, sample, c, chosen_tile)) return -1;
        if (evaluate_sample(opt, sample)) return -1;
        const int improved = update_best(opt, sample);
        if (improved < 0) return -1;
        if (improved) *improved_global = true;
    }
    return 0;
}

/* Reconstruct a coherent fuel-cell line. A pair of cells separated by zero or
   more contiguous moderators is evaluated as a single move, which allows the
   search to cross the plateaus that defeat single-block greedy repair. */
static int alns_repair_fuel_lines(Opt *opt, Sample *sample, size_t removed_count,
        bool *improved_global) {
    enum { MAX_LINE_TRIALS = 24 };
    const Settings *s = opt->settings;
    Sample *trial = &opt->children[1];
    Sample *best_trial = &opt->children[2];
    const double base_fitness = heuristic_fitness(opt, sample);
    double best_fitness = base_fitness;
    bool found = false;
    size_t trials = 0U;
    static const int dx[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy[6] = {0, 0, -1, 1, 0, 0};
    static const int dz[6] = {0, 0, 0, 0, -1, 1};

    if (!removed_count) return 0;
    const size_t offset = (size_t)pcg32_bounded(&opt->rng, (uint32_t)removed_count);
    for (size_t p = 0; p < removed_count && trials < MAX_LINE_TRIALS; ++p) {
        const Coord start = opt->alns_removed[(offset + p) % removed_count];
        if (sample->state[state_index(s, start.x, start.y, start.z)] != TILE_AIR) continue;
        for (int direction = 0; direction < 6 && trials < MAX_LINE_TRIALS; ++direction) {
            for (int distance = 1; distance <= FISSION_NEUTRON_REACH + 1 &&
                    trials < MAX_LINE_TRIALS; ++distance) {
                const int end_x = start.x + dx[direction] * distance;
                const int end_y = start.y + dy[direction] * distance;
                const int end_z = start.z + dz[direction] * distance;
                if (!coordinate_in_bounds(s, end_x, end_y, end_z)) break;

                if (sample_copy(trial, sample, s)) return -1;
                bool valid = set_coordinate_tile(opt, trial, start, TILE_CELL) != 0;
                for (int step = 1; valid && step < distance; ++step) {
                    const Coord middle = {
                        start.x + dx[direction] * step,
                        start.y + dy[direction] * step,
                        start.z + dz[direction] * step
                    };
                    const int tile = trial->state[state_index(s, middle.x, middle.y, middle.z)];
                    if (tile == TILE_AIR) valid = set_coordinate_tile(opt, trial,
                        middle, TILE_MODERATOR) != 0;
                    else if (tile != TILE_MODERATOR) valid = false;
                }
                if (valid) {
                    const Coord end = {end_x, end_y, end_z};
                    const int tile = trial->state[state_index(s, end_x, end_y, end_z)];
                    if (tile == TILE_AIR) valid = set_coordinate_tile(opt, trial,
                        end, TILE_CELL) != 0;
                    else if (tile != TILE_CELL) valid = false;
                }
                if (!valid) continue;
                if (evaluate_sample(opt, trial)) return -1;
                ++trials;
                const int improved = update_best(opt, trial);
                if (improved < 0) return -1;
                if (improved) *improved_global = true;
                const double fitness = heuristic_fitness(opt, trial);
                if (fitness > best_fitness) {
                    best_fitness = fitness;
                    if (sample_copy(best_trial, trial, s)) return -1;
                    found = true;
                }
            }
        }
    }
    if (found && sample_copy(sample, best_trial, s)) return -1;
    return 0;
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
    const int starts[3] = {
        s->sym_x ? s->size_x / 2 : 0,
        s->sym_y ? s->size_y / 2 : 0,
        s->sym_z ? s->size_z / 2 : 0
    };
    const int dimensions[3] = {s->size_x, s->size_y, s->size_z};
    int lo[3], hi[3];

    if (sample_copy(child, a, s)) return -1;
    /* Copy a bounded 3-D module from the second parent rather than a global
       half-space. This is more likely to retain complete local arrangements
       of cells, moderator runs, and neighbouring coolers. */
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
    Sample *candidate = &opt->children[0];

    /* Give each move family an equal calibration budget. A purely random
       operator draw can otherwise miss rare structural moves entirely. */
    const int base_samples = calibration_samples / (int)FISSION_SA_OPERATORS;
    const int remainder = calibration_samples % (int)FISSION_SA_OPERATORS;
    for (size_t move = 0U; move < FISSION_SA_OPERATORS; ++move) {
        const int move_samples = base_samples + ((int)move < remainder ? 1 : 0);
        for (int sample_index = 0; sample_index < move_samples; ++sample_index) {
            if (sample_copy(candidate, &opt->parent, opt->settings)) return -1;
            if (!apply_search_move(opt, candidate, move, NULL)) continue;
            if (evaluate_sample(opt, candidate)) return -1;
            const int improved_best = update_best(opt, candidate);
            if (improved_best < 0) return -1;
            const double candidate_fitness = heuristic_fitness(opt, candidate);
            if (candidate_fitness < opt->parent_fitness &&
                drop_count < FISSION_SA_MAX_CALIBRATION_SAMPLES) {
                drops[drop_count++] = opt->parent_fitness - candidate_fitness;
            }
        }
    }

    double typical_drop = 0.01 * (1.0 + fabs(opt->parent_fitness));
    if (drop_count) {
        qsort(drops, drop_count, sizeof(drops[0]), compare_double);
        typical_drop = drops[drop_count / 2U];
    }
    opt->sa_initial_temperature = typical_drop / 1.6094379124341003; /* 80% acceptance at the typical loss. */
    if (!isfinite(opt->sa_initial_temperature) || opt->sa_initial_temperature < 1e-12)
        opt->sa_initial_temperature = 1e-6 * (1.0 + fabs(opt->parent_fitness));
    opt->sa_temperature = opt->sa_initial_temperature;
    opt->sa_stagnation = 0U;
    return 0;
}

static int calibrate_alns_temperature(Opt *opt) {
    enum { CALIBRATION_SAMPLES =
        FISSION_ALNS_DESTROY_OPERATORS * FISSION_ALNS_REPAIR_OPERATORS };
    double drops[CALIBRATION_SAMPLES];
    size_t drop_count = 0U;
    Sample *candidate = &opt->children[0];

    /* Sample every destroy/repair pairing once. ALNS moves can be much larger
       than SA mutations, so calibrate against the actual ruin-and-recreate
       operators used during search. */
    for (size_t i = 0; i < CALIBRATION_SAMPLES; ++i) {
        if (sample_copy(candidate, &opt->parent, opt->settings)) return -1;
        const size_t destroy_operator = i / FISSION_ALNS_REPAIR_OPERATORS;
        const size_t repair_operator = i % FISSION_ALNS_REPAIR_OPERATORS;
        size_t removed = 0U;
        switch (destroy_operator) {
            case 0U: removed = alns_destroy_random(opt, candidate); break;
            case 1U: removed = alns_destroy_region(opt, candidate); break;
            case 2U: removed = alns_destroy_tile_group(opt, candidate); break;
            case 3U: removed = alns_destroy_fuel_line(opt, candidate); break;
            case 4U: removed = alns_destroy_cooler_cluster(opt, candidate); break;
            default: return -1;
        }

        if (repair_operator == 0U) {
            if (alns_repair_random(opt, candidate, removed)) return -1;
        } else {
            if (evaluate_sample(opt, candidate)) return -1;
            bool ignored_improvement = false;
            if (repair_operator == 1U) {
                if (alns_repair_greedy(opt, candidate, removed,
                        &ignored_improvement)) return -1;
            } else if (repair_operator == 2U) {
                if (alns_repair_fuel_lines(opt, candidate, removed,
                        &ignored_improvement)) return -1;
            } else if (repair_operator == 3U) {
                if (alns_repair_regret(opt, candidate, removed,
                        &ignored_improvement)) return -1;
            }
        }
        const int improved = update_best(opt, candidate);
        if (improved < 0) return -1;
        const double candidate_fitness = heuristic_fitness(opt, candidate);
        if (candidate_fitness < opt->parent_fitness)
            drops[drop_count++] = opt->parent_fitness - candidate_fitness;
    }

    double typical_drop = 0.01 * (1.0 + fabs(opt->parent_fitness));
    if (drop_count) {
        qsort(drops, drop_count, sizeof(drops[0]), compare_double);
        typical_drop = drops[drop_count / 2U];
    }
    /* Start with roughly 50% acceptance for a typical ruin-and-repair loss. */
    opt->sa_initial_temperature = typical_drop / 0.6931471805599453;
    if (!isfinite(opt->sa_initial_temperature) || opt->sa_initial_temperature < 1e-12)
        opt->sa_initial_temperature = 1e-6 * (1.0 + fabs(opt->parent_fitness));
    opt->sa_temperature = opt->sa_initial_temperature;
    opt->sa_stagnation = 0U;
    return 0;
}

int opt_init(Opt *opt, const Settings *settings, uint64_t seed) {
    return opt_init_heuristic(opt, settings, seed, HEURISTIC_MLP);
}

int opt_init_heuristic(Opt *opt, const Settings *settings, uint64_t seed, Heuristic heuristic) {
    memset(opt, 0, sizeof(*opt));
    if (heuristic < HEURISTIC_MLP || heuristic > HEURISTIC_TABU) return -1;
    opt->settings = settings;
    opt->heuristic = heuristic;
    opt->seed = seed;
    pcg32_seed(&opt->rng, seed, UINT64_C(0xda3e39cb94b95bdb));
    if (evaluator_init(&opt->evaluator, settings)) goto fail;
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
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) if (sample_init(&opt->children[i], settings)) goto fail;
    const int cap = volume < 343U ? (int)volume : 343;
    opt->max_converge = cap * 16;
    for (size_t i = 0; i < FISSION_ALNS_DESTROY_OPERATORS; ++i)
        opt->alns_destroy_weights[i] = 1.0;
    for (size_t i = 0; i < FISSION_ALNS_REPAIR_OPERATORS; ++i)
        opt->alns_repair_weights[i] = 1.0;
    for (size_t i = 0; i < FISSION_SA_OPERATORS; ++i)
        opt->sa_operator_weights[i] = 1.0;
    opt->best_changed = true;
    if (restart(opt)) goto fail;
    if (heuristic == HEURISTIC_MLP && settings->use_neural_net) {
        int n_features = 0;
        /* two block histograms (minus Air), five evaluator statistics, and
           four tile families across three coarse spatial shells. */
        int n_mapped = 1;
        for (int i = 0; i < TILE_COUNT; ++i) if (settings->limit[i] != 0) ++n_mapped;
        n_features = n_mapped * 2 - 1 + 5 + FISSION_NET_SPATIAL_FEATURES;
        if (net_create(&opt->net, n_features, &opt->rng)) goto fail;
        if (net_configure_map(opt->net, settings)) goto fail;
        if (net_append_trajectory(opt->net, &opt->parent, settings)) goto fail;
    }
    opt->parent_fitness = heuristic == HEURISTIC_MLP
        ? current_fitness(opt, &opt->parent)
        : heuristic_fitness(opt, &opt->parent);
    for (size_t i = 0; i < volume; ++i) opt->best.state[i] = TILE_AIR;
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
            } else if (randomize_sample(opt, &opt->population[i])) {
                goto fail;
            }
            if (update_best(opt, &opt->population[i]) < 0) goto fail;
        }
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

        /* Keep two population members as descendants of the best initial
           layout. The remaining members stay independently randomized. */
        const size_t derived_count = opt->population_count / 6U;
        for (size_t i = opt->population_count - derived_count;
                i < opt->population_count; ++i) {
            if (sample_copy(&opt->population[i], &opt->parent, settings)) goto fail;
            const size_t point_mutations = 2U +
                (size_t)pcg32_bounded(&opt->rng, 4U);
            for (size_t mutation = 0U; mutation < point_mutations; ++mutation) {
                const size_t index = (size_t)pcg32_bounded(&opt->rng,
                    (uint32_t)opt->allowed_count);
                (void)mutate_coordinate(opt, &opt->population[i],
                    opt->allowed_coords[index]);
            }
            const size_t move = (size_t)pcg32_bounded(&opt->rng,
                FISSION_SA_OPERATORS);
            (void)apply_search_move(opt, &opt->population[i], move, NULL);
            if (evaluate_sample(opt, &opt->population[i])) goto fail;
            if (update_best(opt, &opt->population[i]) < 0) goto fail;
        }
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
    } else if (heuristic == HEURISTIC_ALNS) {
        opt->alns_removed_capacity = opt->allowed_count;
        opt->alns_removed = malloc(opt->alns_removed_capacity * sizeof(*opt->alns_removed));
        if (!opt->alns_removed) goto fail;
    } else if (heuristic == HEURISTIC_TABU) {
        opt->tabu_capacity = opt->allowed_count;
        opt->tabu_tile = malloc(opt->tabu_capacity * sizeof(*opt->tabu_tile));
        opt->tabu_until = calloc(opt->tabu_capacity, sizeof(*opt->tabu_until));
        if (!opt->tabu_tile || !opt->tabu_until) goto fail;
        for (size_t i = 0; i < opt->tabu_capacity; ++i)
            opt->tabu_tile[i] = TILE_AIR;
    }

    if (heuristic == HEURISTIC_SA && calibrate_sa_temperature(opt)) goto fail;
    if (heuristic == HEURISTIC_ALNS && calibrate_alns_temperature(opt)) goto fail;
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
    free(opt->alns_removed);
    free(opt->tabu_tile);
    free(opt->tabu_until);
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) sample_destroy(&opt->children[i]);
    sample_destroy(&opt->parent);
    sample_destroy(&opt->best);
    evaluator_destroy(&opt->evaluator);
    free(opt->allowed_coords);
    memset(opt, 0, sizeof(*opt));
}

const char *heuristic_name(Heuristic heuristic) {
    switch (heuristic) {
        case HEURISTIC_MLP: return "mlp";
        case HEURISTIC_SA: return "sa";
        case HEURISTIC_MGA: return "mga";
        case HEURISTIC_ALNS: return "alns";
        case HEURISTIC_TABU: return "tabu";
        default: return "unknown";
    }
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
    /* Add one coordinated proposal after the ordinary point mutations. */
    const size_t structural_move = (size_t)pcg32_bounded(&opt->rng,
        FISSION_SA_OPERATORS);
    (void)apply_search_move(opt, offspring, structural_move, NULL);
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
        if (i == elite) continue; /* Always preserve the current elite. */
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
        /* A near-duplicate only enters by actually improving the existing
           member; otherwise it contributes no useful genetic material. */
        if (child_fitness > heuristic_fitness(opt, &opt->population[closest])) {
            if (sample_copy(&opt->population[closest], offspring, opt->settings)) return -1;
            replaced = true;
        }
    } else if (worst != SIZE_MAX && child_fitness >= lower_quartile) {
        /* Novel children may replace a weak member even when they are not the
           single best candidate, preventing premature population collapse. */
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
        /* Preserve the elite and vary weaker members from its building blocks.
           A third are fresh immigrants; the rest are mutated elite descendants. */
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

/* Tabu Search evaluates a bounded candidate list at each iteration, chooses
   the best admissible candidate, and records the inverse assignment for every
   changed symmetry orbit. Aspiration permits a tabu move when it beats the
   incumbent global best. */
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
    for (size_t attempt = 0U; attempt < candidate_count; ++attempt) {
        if (sample_copy(candidate, &opt->parent, opt->settings)) return -1;
        const size_t move = attempt < FISSION_SA_OPERATORS
            ? candidate_moves[attempt]
            : (size_t)pcg32_bounded(&opt->rng, FISSION_SA_OPERATORS);
        if (!apply_search_move(opt, candidate, move, NULL)) continue;
        if (evaluate_sample(opt, candidate)) return -1;

        const int improved = update_best(opt, candidate);
        if (improved < 0) return -1;
        if (improved) improved_global = true;
        const double fitness = heuristic_fitness(opt, candidate);
        const bool aspiration = feasible(opt, &candidate->value) &&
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

    /* Forbid reverting each changed orbit to the tile it previously held.
       A random tenure reduces cycling caused by synchronized short cycles. */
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
            (void)apply_search_move(opt, &opt->parent, move, NULL);
        }
        if (evaluate_sample(opt, &opt->parent)) return -1;
        const int improved = update_best(opt, &opt->parent);
        if (improved < 0) return -1;
        opt->parent_fitness = heuristic_fitness(opt, &opt->parent);
        memset(opt->tabu_until, 0, opt->tabu_capacity * sizeof(*opt->tabu_until));
        for (size_t i = 0; i < opt->tabu_capacity; ++i)
            opt->tabu_tile[i] = TILE_AIR;
        opt->sa_stagnation = 0U;
        ++opt->n_episode;
    }

    if (opt->n_iteration < INT32_MAX) ++opt->n_iteration;
    else opt->n_iteration = 0;
    ++opt->total_steps;
    return 0;
}

static int opt_step_alns(Opt *opt) {
    Sample *candidate = &opt->children[0];
    if (sample_copy(candidate, &opt->parent, opt->settings)) return -1;

    const size_t destroy_operator = weighted_choice(opt,
        opt->alns_destroy_weights, FISSION_ALNS_DESTROY_OPERATORS);
    const size_t repair_operator = weighted_choice(opt,
        opt->alns_repair_weights, FISSION_ALNS_REPAIR_OPERATORS);
    size_t removed_count = 0U;
    switch (destroy_operator) {
        case 0U: removed_count = alns_destroy_random(opt, candidate); break;
        case 1U: removed_count = alns_destroy_region(opt, candidate); break;
        case 2U: removed_count = alns_destroy_tile_group(opt, candidate); break;
        case 3U: removed_count = alns_destroy_fuel_line(opt, candidate); break;
        case 4U: removed_count = alns_destroy_cooler_cluster(opt, candidate); break;
        default: return -1;
    }

    bool improved_global = false;
    if (repair_operator == 0U) {
        /* Random repair performs its own final evaluation. */
        if (alns_repair_random(opt, candidate, removed_count)) return -1;
    } else {
        /* Guided and structural repair compare candidate placements against
           the post-destroy layout, so evaluate that layout exactly once. */
        if (evaluate_sample(opt, candidate)) return -1;
        if (repair_operator == 1U) {
            if (alns_repair_greedy(opt, candidate, removed_count,
                    &improved_global)) return -1;
        } else if (repair_operator == 2U) {
            if (alns_repair_fuel_lines(opt, candidate, removed_count,
                    &improved_global)) return -1;
        } else if (repair_operator == 3U) {
            if (alns_repair_regret(opt, candidate, removed_count,
                    &improved_global)) return -1;
        } else {
            return -1;
        }
    }

    const int improved = update_best(opt, candidate);
    if (improved < 0) return -1;
    if (improved) improved_global = true;
    if (improved_global) opt->sa_stagnation = 0U;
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
    adapt_search_temperature(opt, 0.22);

    const double scale = 1.0 + fabs(opt->parent_fitness);
    const double relative_gain = delta > 0.0 ? delta / scale : 0.0;
    const double reward = improved_global ? 8.0 :
        (delta > 0.0 ? 3.0 + fmin(2.0, relative_gain * 20.0) :
            (accept ? 1.0 : 0.10));
    update_operator_weight(&opt->alns_destroy_weights[destroy_operator], reward);
    update_operator_weight(&opt->alns_repair_weights[repair_operator], reward);

    opt->sa_temperature *= 0.9999;
    const double temperature_floor = opt->sa_initial_temperature * 1e-8;
    if (opt->sa_temperature < temperature_floor)
        opt->sa_temperature = temperature_floor;
    uint64_t reheating_interval = (uint64_t)opt->allowed_count * 8U;
    if (reheating_interval < 4096U) reheating_interval = 4096U;
    if (opt->sa_stagnation >= reheating_interval) {
        const double reheated = opt->sa_initial_temperature * 0.25;
        if (opt->sa_temperature < reheated) opt->sa_temperature = reheated;
        opt->sa_stagnation = 0U;
        ++opt->n_episode;
    }

    if (opt->n_iteration < INT32_MAX) ++opt->n_iteration;
    else opt->n_iteration = 0;
    if (opt->n_converge < opt->max_converge) ++opt->n_converge;
    else opt->n_converge = 0;
    ++opt->total_steps;
    return 0;
}

int opt_step(Opt *opt, double *loss_out) {
    if (!opt || !opt->settings) return -1;
    const Settings *s = opt->settings;
    if (loss_out) *loss_out = NAN;
    if (opt->heuristic == HEURISTIC_SA) return opt_step_sa(opt);
    if (opt->heuristic == HEURISTIC_MGA) return opt_step_mga(opt);
    if (opt->heuristic == HEURISTIC_ALNS) return opt_step_alns(opt);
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
        } else if (feasible(opt, &opt->parent.value) || opt->infeasibility_penalty > 1e8) {
            opt->infeasibility_penalty = 0.0;
            if (opt->net) {
                opt->n_stage = -2;
                const double target = feasible(opt, &opt->parent.value) ? raw_fitness(opt, &opt->parent.value) : 0.0;
                if (net_finish_trajectory(opt->net, target)) return -1;
                opt->n_iteration = (int)((net_trajectory_length(opt->net) * FISSION_N_EPOCH + FISSION_N_MINIBATCH - 1U) / FISSION_N_MINIBATCH);
                ++opt->total_steps;
                return 0;
            }
            opt->n_stage = 0;
            ++opt->n_episode;
            if (restart(opt)) return -1;
        } else {
            ++opt->n_stage;
            if (opt->infeasibility_penalty) opt->infeasibility_penalty *= 2.0;
            else opt->infeasibility_penalty = pcg32_unit(&opt->rng);
        }
        opt->parent_fitness = current_fitness(opt, &opt->parent);
    }

    if (!opt->n_episode && !opt->n_stage && !opt->n_iteration &&
        feasible(opt, &opt->parent.value)) {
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
        /* Parent and selected child have separate allocated buffers; swap contents. */
        swap_samples(&opt->parent, child);
        if (opt->net && opt->n_stage != -1 && net_append_trajectory(opt->net, &opt->parent, s)) return -1;
    }
    ++opt->n_converge;
    ++opt->n_iteration;
    ++opt->total_steps;
    return 0;
}
