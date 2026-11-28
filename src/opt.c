#include "fission.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static size_t volume_of(const Settings *s) {
    return (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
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
        if (dib_network_infer(opt->net, x, opt->settings, &prediction) == 0) return prediction;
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

static int choose_random_allowed_tile(Opt *opt, const Sample *sample, int n_sym, bool include_air) {
    int choices[TILE_COUNT + 1];
    int count = 0;
    if (include_air) choices[count++] = TILE_AIR;
    for (int tile = 0; tile < TILE_COUNT; ++tile) {
        if (sample->limit[tile] < 0 || sample->limit[tile] >= n_sym) choices[count++] = tile;
    }
    if (count == 0) return -1;
    return choices[pcg32_bounded(&opt->rng, (uint32_t)count)];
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
    return evaluator_run(&opt->evaluator, opt->parent.state, &opt->parent.value);
}

static int mutate_and_evaluate(Opt *opt, Sample *sample, int x, int y, int z) {
    const int n_sym = get_n_sym(opt, x, y, z);
    const int old_tile = sample->state[state_index(opt->settings, x, y, z)];
    if (old_tile != TILE_AIR) sample->limit[old_tile] += n_sym;
    const int new_tile = choose_random_allowed_tile(opt, sample, n_sym, true);
    if (new_tile < 0) return -1;
    if (new_tile != TILE_AIR) sample->limit[new_tile] -= n_sym;
    set_tile_with_sym(opt, sample, x, y, z, new_tile);
    return evaluator_run(&opt->evaluator, sample->state, &sample->value);
}

int opt_init(Opt *opt, const Settings *settings, uint64_t seed) {
    memset(opt, 0, sizeof(*opt));
    opt->settings = settings;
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
    if (settings->use_neural_net) {
        int n_features = 0;
        /* feature count = two block histograms (minus Air) + five statistics */
        int n_mapped = 1;
        for (int i = 0; i < TILE_COUNT; ++i) if (settings->limit[i] != 0) ++n_mapped;
        n_features = n_mapped * 2 - 1 + 5;
        if (dib_network_create(&opt->net, n_features, &opt->rng)) goto fail;
        if (dib_network_configure_map(opt->net, settings)) goto fail;
        if (dib_network_append_trajectory(opt->net, &opt->parent, settings)) goto fail;
    }
    opt->parent_fitness = current_fitness(opt, &opt->parent);
    for (size_t i = 0; i < volume; ++i) opt->best.state[i] = TILE_AIR;
    if (evaluator_run(&opt->evaluator, opt->best.state, &opt->best.value)) goto fail;
    return 0;
fail:
    opt_destroy(opt);
    return -1;
}

void opt_destroy(Opt *opt) {
    if (!opt) return;
    dib_network_destroy(opt->net);
    for (int i = 0; i < FISSION_N_CHILDREN; ++i) sample_destroy(&opt->children[i]);
    sample_destroy(&opt->parent);
    sample_destroy(&opt->best);
    evaluator_destroy(&opt->evaluator);
    free(opt->allowed_coords);
    memset(opt, 0, sizeof(*opt));
}

int opt_step(Opt *opt, double *loss_out) {
    if (!opt || !opt->settings) return -1;
    const Settings *s = opt->settings;
    if (loss_out) *loss_out = NAN;

    if (opt->n_stage == -2) {
        if (!opt->n_iteration) {
            opt->n_stage = -1;
            double prediction = 0.0;
            if (dib_network_infer(opt->net, &opt->parent, s, &prediction) != 0) return -1;
            opt->parent_fitness = prediction;
            opt->inference_failed = true;
        } else {
            double loss = NAN;
            if (dib_network_train(opt->net, &opt->rng, &loss)) return -1;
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
            dib_network_new_trajectory(opt->net);
            if (dib_network_append_trajectory(opt->net, &opt->parent, s)) return -1;
        } else if (feasible(opt, &opt->parent.value) || opt->infeasibility_penalty > 1e8) {
            opt->infeasibility_penalty = 0.0;
            if (opt->net) {
                opt->n_stage = -2;
                const double target = feasible(opt, &opt->parent.value) ? raw_fitness(opt, &opt->parent.value) : 0.0;
                if (dib_network_finish_trajectory(opt->net, target)) return -1;
                opt->n_iteration = (int)((dib_network_trajectory_length(opt->net) * FISSION_N_EPOCH + FISSION_N_MINIBATCH - 1U) / FISSION_N_MINIBATCH);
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
        /* parent and selected child have separate allocated buffers; swap contents. */
        int *state_tmp = opt->parent.state;
        opt->parent.state = child->state;
        child->state = state_tmp;
        int limits_tmp[TILE_COUNT];
        memcpy(limits_tmp, opt->parent.limit, sizeof(limits_tmp));
        memcpy(opt->parent.limit, child->limit, sizeof(opt->parent.limit));
        memcpy(child->limit, limits_tmp, sizeof(child->limit));
        Evaluation value_tmp = opt->parent.value;
        opt->parent.value = child->value;
        child->value = value_tmp;
        if (opt->net && opt->n_stage != -1 && dib_network_append_trajectory(opt->net, &opt->parent, s)) return -1;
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
