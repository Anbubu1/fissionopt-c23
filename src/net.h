#pragma once

#include "evaluation.h"
#include "rng.h"

#include <stdio.h>

struct Net;
typedef struct Net Net;

[[nodiscard]] int net_create(Net **out, int feature_count, Pcg32 *rng);
[[nodiscard]] int net_configure_map(Net *net, const Settings *settings);
void net_destroy(Net *net);
[[nodiscard]] int net_infer(Net *net, const Sample *sample,
    const Settings *settings, double *prediction);
[[nodiscard]] int net_train(Net *net, Pcg32 *rng, double *loss_out);
[[nodiscard]] int net_append_trajectory(Net *net, const Sample *sample,
    const Settings *settings);
void net_new_trajectory(Net *net);
[[nodiscard]] int net_finish_trajectory(Net *net, double target);
size_t net_trajectory_length(const Net *net);
size_t net_feature_count(const Net *net);
[[nodiscard]] int net_save(FILE *stream, const Net *net);
[[nodiscard]] int net_load(FILE *stream, Net **out, int feature_count);
