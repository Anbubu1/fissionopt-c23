#pragma once

#include "optimizer.h"
#include "evaluator_internal.h"
#include "net.h"
#include "rng.h"

struct Opt {
    const Settings *settings;
    Evaluator *evaluator;
    Coord *allowed_coords;
    size_t allowed_count;
    int n_episode;
    int n_stage;
    int n_iteration;
    int n_converge;
    int max_converge;
    double infeasibility_penalty;
    double parent_fitness;
    Sample parent;
    Sample best;
    Sample children[FISSION_N_CHILDREN];
    Pcg32 rng;
    uint64_t seed;
    Net *net;
    Sample *population;
    size_t population_count;
    Sample *batch_candidates;
    size_t batch_capacity;
    Sample *clean_batch_candidates;
    size_t clean_batch_capacity;
    int *tabu_tile;
    uint64_t *tabu_until;
    size_t tabu_capacity;
    bool inference_failed;
    bool best_changed;
    double loss_history[FISSION_LOSS_HISTORY];
    size_t loss_pos;
    size_t loss_count;
    uint64_t total_steps;
    uint64_t total_evaluations;
    Heuristic heuristic;
    bool efficiency_floor_enabled;
    double efficiency_floor;
    double sa_temperature;
    double sa_initial_temperature;
    uint64_t sa_stagnation;
    uint64_t sa_window_steps;
    uint64_t sa_window_accepted;
    double sa_operator_weights[FISSION_SA_OPERATORS];
};
