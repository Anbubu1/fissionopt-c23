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

static double current_fitness(Opt *opt, const Sample *x) {
    if (opt->n_stage == -1) {
        double prediction = 0.0;
        if (net_infer(opt->net, x, opt->settings, &prediction) == 0) return prediction;
        return 0.0;
    }
    if (opt->n_stage == -2) return 0.0;
    if (feasible(opt, &x->value)) return raw_fitness(opt, &x->value);
    return raw_fitness(opt, &x->value) - x->value.net_heat / opt->settings->fuel_base_heat * opt->infeasibility_penalty;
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

static int restart(Opt *opt) {
    const Settings *s = opt->settings;
    shuffle_coords(opt);
    memcpy(opt->parent.limit, s->limit, sizeof(opt->parent.limit));
    const size_t volume = volume_of(s);
    for (size_t i = 0; i < volume; ++i) opt->parent.state[i] = TILE_AIR;
    for (size_t i = 0; i < opt->allowed_count; ++i) {
        const Coord c = opt->allowed_coords[i];
        const int n_sym = get_n_sym(opt, c.x, c.y, c.z);
        const int new_tile = choose_random_allowed_tile(opt, &opt->parent, n_sym, false);
        if (new_tile < 0) break;
        opt->parent.limit[new_tile] -= n_sym;
        set_tile_with_sym(opt, &opt->parent, c.x, c.y, c.z, new_tile);
    }
    return evaluate_sample(opt, &opt->parent);
}

static int mutate_and_evaluate(Opt *opt, Sample *sample, int x, int y, int z) {
    const int n_sym = get_n_sym(opt, x, y, z);
    const int old_tile = sample->state[state_index(opt->settings, x, y, z)];
    if (old_tile != TILE_AIR) sample->limit[old_tile] += n_sym;
    const int new_tile = choose_random_allowed_tile(opt, sample, n_sym, true);
    if (new_tile < 0) return -1;
    if (new_tile != TILE_AIR) sample->limit[new_tile] -= n_sym;
    set_tile_with_sym(opt, sample, x, y, z, new_tile);
    return evaluate_sample(opt, sample);
}

static double heuristic_fitness(const Opt *opt, const Sample *sample) {
    const double score = raw_fitness(opt, &sample->value);
    if (feasible(opt, &sample->value)) return score;
    const double excess = fmax(0.0, sample->value.net_heat) / opt->settings->fuel_base_heat;
    return score - excess * (1.0 + fabs(score)) * 10.0;
}

static int update_best(Opt *opt, const Sample *candidate) {
    if (!feasible(opt, &candidate->value) ||
        raw_fitness(opt, &candidate->value) <= raw_fitness(opt, &opt->best.value)) return 0;
    if (sample_copy(&opt->best, candidate, opt->settings)) return -1;
    for (size_t i = 0; i < opt->best.value.invalid_count; ++i) {
        const Coord c = opt->best.value.invalid_tiles[i];
        opt->best.state[state_index(opt->settings, c.x, c.y, c.z)] = TILE_AIR;
    }
    opt->best_changed = true;
    return 1;
}

static int compare_double(const void *a, const void *b) {
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static int calibrate_sa_temperature(Opt *opt) {
    enum { CALIBRATION_SAMPLES = 32 };
    double drops[CALIBRATION_SAMPLES];
    size_t drop_count = 0U;
    Sample *candidate = &opt->children[0];

    for (int i = 0; i < CALIBRATION_SAMPLES; ++i) {
        if (sample_copy(candidate, &opt->parent, opt->settings)) return -1;
        const size_t index = (size_t)pcg32_bounded(&opt->rng, (uint32_t)opt->allowed_count);
        (void)mutate_coordinate(opt, candidate, opt->allowed_coords[index]);
        if (evaluate_sample(opt, candidate)) return -1;
        const int improved_best = update_best(opt, candidate);
        if (improved_best < 0) return -1;
        const double candidate_fitness = heuristic_fitness(opt, candidate);
        if (candidate_fitness < opt->parent_fitness) {
            drops[drop_count++] = opt->parent_fitness - candidate_fitness;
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

int opt_init(Opt *opt, const Settings *settings, uint64_t seed) {
    return opt_init_heuristic(opt, settings, seed, HEURISTIC_MLP);
}

int opt_init_heuristic(Opt *opt, const Settings *settings, uint64_t seed, Heuristic heuristic) {
    memset(opt, 0, sizeof(*opt));
    opt->settings = settings;
    opt->heuristic = heuristic;
    opt->vns_neighborhood = 1;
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
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) if (sample_init(&opt->children[i], settings)) goto fail;
    const int cap = volume < 343U ? (int)volume : 343;
    opt->max_converge = cap * 16;
    opt->best_changed = true;
    if (restart(opt)) goto fail;
    if (heuristic == HEURISTIC_MLP && settings->use_neural_net) {
        int n_features = 0;
        /* feature count = two block histograms (minus Air) + five statistics */
        int n_mapped = 1;
        for (int i = 0; i < TILE_COUNT; ++i) if (settings->limit[i] != 0) ++n_mapped;
        n_features = n_mapped * 2 - 1 + 5;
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
    if (heuristic == HEURISTIC_SA && calibrate_sa_temperature(opt)) goto fail;
    return 0;
fail:
    opt_destroy(opt);
    return -1;
}

void opt_destroy(Opt *opt) {
    if (!opt) return;
    net_destroy(opt->net);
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
        case HEURISTIC_VNS: return "vns";
        default: return "unknown";
    }
}

static int opt_step_sa(Opt *opt) {
    const Settings *s = opt->settings;
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) {
        Sample *candidate = &opt->children[i];
        if (sample_copy(candidate, &opt->parent, s)) return -1;
        const size_t index = (size_t)pcg32_bounded(&opt->rng, (uint32_t)opt->allowed_count);
        (void)mutate_coordinate(opt, candidate, opt->allowed_coords[index]);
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

        opt->sa_temperature *= 0.9999;
        if (opt->sa_temperature < opt->sa_initial_temperature * 1e-8)
            opt->sa_temperature = opt->sa_initial_temperature * 1e-8;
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

static int opt_step_vns_shake(Opt *opt) {
    Sample *candidate = &opt->children[0];
    if (sample_copy(candidate, &opt->parent, opt->settings)) return -1;

    size_t count = (size_t)opt->vns_neighborhood;
    if (count > opt->allowed_count) count = opt->allowed_count;
    for (size_t i = 0; i < count; ++i) {
        const size_t remaining = opt->allowed_count - i;
        const size_t j = i + (size_t)pcg32_bounded(&opt->rng, (uint32_t)remaining);
        const Coord tmp = opt->allowed_coords[i];
        opt->allowed_coords[i] = opt->allowed_coords[j];
        opt->allowed_coords[j] = tmp;
        (void)mutate_coordinate(opt, candidate, opt->allowed_coords[i]);
    }
    if (evaluate_sample(opt, candidate)) return -1;
    const int improved_best = update_best(opt, candidate);
    if (improved_best < 0) return -1;

    /* A VNS shake is deliberately accepted even when it worsens the score. */
    swap_samples(&opt->parent, candidate);
    opt->parent_fitness = heuristic_fitness(opt, &opt->parent);
    opt->vns_shake_pending = false;
    opt->n_converge = 0;
    return 0;
}

static int opt_step_vns_descent(Opt *opt) {
    const Settings *s = opt->settings;
    int best_child = -1;
    double best_fitness = opt->parent_fitness;

    for (int i = 0; i < FISSION_N_CHILDREN; ++i) {
        Sample *candidate = &opt->children[i];
        if (sample_copy(candidate, &opt->parent, s)) return -1;
        const size_t index = (size_t)pcg32_bounded(&opt->rng, (uint32_t)opt->allowed_count);
        (void)mutate_coordinate(opt, candidate, opt->allowed_coords[index]);
        if (evaluate_sample(opt, candidate)) return -1;
        const int improved_best = update_best(opt, candidate);
        if (improved_best < 0) return -1;

        const double fitness = heuristic_fitness(opt, candidate);
        if (fitness > best_fitness) {
            best_fitness = fitness;
            best_child = i;
        }
    }

    if (best_child >= 0) {
        swap_samples(&opt->parent, &opt->children[best_child]);
        opt->parent_fitness = best_fitness;
        opt->n_converge = 0;
    } else {
        if ((size_t)opt->vns_neighborhood >= opt->allowed_count) {
            opt->vns_neighborhood = 1;
            if (restart(opt)) return -1;
            if (update_best(opt, &opt->parent) < 0) return -1;
            opt->parent_fitness = heuristic_fitness(opt, &opt->parent);
        } else {
            const size_t doubled = (size_t)opt->vns_neighborhood * 2U;
            opt->vns_neighborhood = (int)(doubled > opt->allowed_count ? opt->allowed_count : doubled);
        }
        opt->vns_shake_pending = true;
        ++opt->n_converge;
    }
    return 0;
}

static int opt_step_vns(Opt *opt) {
    const int status = opt->vns_shake_pending ? opt_step_vns_shake(opt) : opt_step_vns_descent(opt);
    if (status) return status;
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
    if (opt->heuristic == HEURISTIC_VNS) return opt_step_vns(opt);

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

    bool best_changed_local = (!opt->n_episode && !opt->n_stage && !opt->n_iteration && feasible(opt, &opt->parent.value));
    if (best_changed_local && sample_copy(&opt->best, &opt->parent, s)) return -1;

    int best_child = 0;
    double best_fitness = -INFINITY;
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) {
        Sample *child = &opt->children[i];
        if (sample_copy(child, &opt->parent, s)) return -1;
        const int x = (int)pcg32_bounded(&opt->rng, (uint32_t)s->size_x);
        const int y = (int)pcg32_bounded(&opt->rng, (uint32_t)s->size_y);
        const int z = (int)pcg32_bounded(&opt->rng, (uint32_t)s->size_z);
        if (mutate_and_evaluate(opt, child, x, y, z)) return -1;
        const double fitness = current_fitness(opt, child);
        if (!i || fitness > best_fitness) {
            best_child = i;
            best_fitness = fitness;
        }
        if (feasible(opt, &child->value) && raw_fitness(opt, &child->value) > raw_fitness(opt, &opt->best.value)) {
            best_changed_local = true;
            if (sample_copy(&opt->best, child, s)) return -1;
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
    if (best_changed_local) {
        for (size_t i = 0; i < opt->best.value.invalid_count; ++i) {
            const Coord c = opt->best.value.invalid_tiles[i];
            opt->best.state[state_index(s, c.x, c.y, c.z)] = TILE_AIR;
        }
        opt->best_changed = true;
    }
    return 0;
}
