#include "fission.h"

#include "dib_defs.h"
#include "dib_ff.h"
#include "dib_ff_tools.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define DIBNN_HIDDEN1_NODES 128
#define DIBNN_HIDDEN2_NODES 64
#define DIBNN_LEARNING_RATE 0.01
#define DIBNN_BETA1 0.9
#define DIBNN_BETA2 0.999
#define DIBNN_EPSILON 1e-8

struct DibNetwork {
    dib_ml_t *model;
    int n_features;
    int n_coefficients;
    int map_size;
    int tile_map[TILE_AIR + 1];
    double *coefficients;
    double *moment1;
    double *moment2;
    double m_corrector;
    double r_corrector;
    uint64_t training_steps;
    double *pool_features;
    double *pool_targets;
    size_t pool_count;
    size_t pool_capacity;
    size_t trajectory_length;
    size_t write_position;
};

static void activation_leaky_clamp(dib_real x, dib_real *y, dib_real *dy, dib_real *d2y) {
    if (x < -1.0) {
        *y = 0.1 * x - 1.0;
        if (dy) *dy = 0.1;
    } else if (x > 1.0) {
        *y = 0.1 * x + 1.0;
        if (dy) *dy = 0.1;
    } else {
        *y = 1.1 * x;
        if (dy) *dy = fabs(x) < 1.0 ? 1.1 : 0.1;
    }
    if (d2y) *d2y = 0.0;
}

static void activation_linear(dib_real x, dib_real *y, dib_real *dy, dib_real *d2y) {
    *y = x;
    if (dy) *dy = 1.0;
    if (d2y) *d2y = 0.0;
}

static int build_feature_map(DibNetwork *net, const Settings *settings) {
    int expected[TILE_AIR + 1];
    for (int i = 0; i <= TILE_AIR; ++i) expected[i] = -1;
    int map_size = 0;
    for (int i = 0; i < TILE_COUNT; ++i) {
        if (settings->limit[i] != 0) expected[i] = map_size++;
    }
    expected[TILE_AIR] = map_size++;
    const int n_features = map_size * 2 - 1 + 5;
    if (n_features <= 0 || n_features != net->n_features) return -1;

    if (net->map_size != 0) {
        if (net->map_size != map_size || memcmp(net->tile_map, expected, sizeof(expected))) return -1;
        return 0;
    }
    memcpy(net->tile_map, expected, sizeof(expected));
    net->map_size = map_size;
    return 0;
}

/* dib_ff_add_layer computes later-layer node offsets without accounting for
 * the constant input slot used when const_val is positive. Its own evaluator
 * reserves that slot after the ordinary inputs. Correct the newly-created
 * layer's ordinary-parent indices by one; keep each bias parent at ff->nin. */
static int add_dense_layer(dib_ff *ff, dib_int nin, dib_int nout, dib_act_fn activation, bool first_layer) {
    const dib_int first_node = ff->n;
    if (dib_ff_add_layer(ff, nin, nout, activation, 0, 1)) return -1;
    if (!first_layer) {
        for (dib_int i = first_node; i < ff->n; ++i) {
            for (dib_int j = 0; j < nin; ++j) ++ff->node[i].parent_ind[j];
        }
    }
    return 0;
}

static double random_normal(Pcg32 *rng) {
    const double u1 = ((double)pcg32_next(rng) + 0.5) / 4294967296.0;
    const double u2 = pcg32_unit(rng);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586476925286766559 * u2);
}

static int initialize_coefficients(DibNetwork *net, Pcg32 *rng) {
    size_t p = 0U;
    const int layer_inputs[3] = {net->n_features, DIBNN_HIDDEN1_NODES, DIBNN_HIDDEN2_NODES};
    const int layer_outputs[3] = {DIBNN_HIDDEN1_NODES, DIBNN_HIDDEN2_NODES, 1};
    for (int layer = 0; layer < 3; ++layer) {
        const double scale = 1.0 / sqrt((double)layer_inputs[layer]);
        for (int node = 0; node < layer_outputs[layer]; ++node) {
            for (int input = 0; input < layer_inputs[layer]; ++input) {
                if (p >= (size_t)net->n_coefficients) return -1;
                net->coefficients[p++] = random_normal(rng) * scale;
            }
            if (p >= (size_t)net->n_coefficients) return -1;
            net->coefficients[p++] = 0.0; /* bias */
        }
    }
    return p == (size_t)net->n_coefficients ? 0 : -1;
}

static int prepare_dibnn_workspace(dib_ml_t *model, int ncoef) {
    dib_ff *ff = model ? (dib_ff *)model->param : NULL;
    if (!ff || ff->ws || ff->n <= ff->nout || ff->nout <= 0 || ncoef != ff->ncoef) return -1;

    dib_ff_workspace *ws = calloc(1U, sizeof(*ws));
    if (!ws) return -1;
    const size_t node_count = (size_t)ff->n;
    const size_t hidden_count = (size_t)(ff->n - ff->nout);
    const size_t input_count = (size_t)ff->nin + (ff->const_val > 0.0 ? 1U : 0U);
    if (node_count > SIZE_MAX / sizeof(*ws->dzdc) ||
        node_count > SIZE_MAX - input_count - 1U ||
        node_count + input_count + 1U > SIZE_MAX / sizeof(*ws->val) ||
        hidden_count > SIZE_MAX / (size_t)ncoef / sizeof(*ws->dzdc_dealloc)) {
        free(ws);
        return -1;
    }
    ws->val = malloc((node_count + input_count + 1U) * sizeof(*ws->val));
    ws->dzdc = malloc(node_count * sizeof(*ws->dzdc));
    ws->dzdc_dealloc = malloc(hidden_count * (size_t)ncoef * sizeof(*ws->dzdc_dealloc));
    if (!ws->val || !ws->dzdc || !ws->dzdc_dealloc) {
        free(ws->val);
        free(ws->dzdc);
        free(ws->dzdc_dealloc);
        free(ws);
        return -1;
    }
    for (size_t i = 0; i < hidden_count; ++i)
        ws->dzdc[i] = ws->dzdc_dealloc + i * (size_t)ncoef;
    ws->nextra = ff->maxnsave - ff->nout;
    ws->offset = 0;
    ws->d2zdc2 = NULL;
    if (ff->const_val > 0.0) ws->val[ff->nin] = ff->const_val;
    ff->ws = ws;
    return 0;
}

static int make_features(const DibNetwork *net, const Sample *sample, const Settings *settings, double *features) {
    if (!sample || !sample->state || !features) return -1;
    memset(features, 0, (size_t)net->n_features * sizeof(*features));
    const size_t volume = (size_t)settings->size_x * (size_t)settings->size_y * (size_t)settings->size_z;
    for (size_t i = 0; i < volume; ++i) {
        const int tile = sample->state[i];
        if (tile < 0 || tile > TILE_AIR || net->tile_map[tile] < 0) return -1;
        features[net->tile_map[tile]] += 1.0;
    }
    for (size_t i = 0; i < sample->value.invalid_count; ++i) {
        const Coord c = sample->value.invalid_tiles[i];
        const int tile = sample->state[state_index(settings, c.x, c.y, c.z)];
        if (tile >= 0 && tile < TILE_AIR && net->tile_map[tile] >= 0) {
            features[net->map_size + net->tile_map[tile]] += 1.0;
        }
    }
    const size_t stats = (size_t)(net->map_size * 2 - 1);
    /* Match FissionNet.cpp: power, heat, cooling, duty cycle, efficiency. */
    features[stats + 0U] = sample->value.power_mult;
    features[stats + 1U] = sample->value.heat_mult;
    features[stats + 2U] = sample->value.cooling / settings->fuel_base_heat;
    features[stats + 3U] = sample->value.duty_cycle;
    features[stats + 4U] = sample->value.efficiency;
    for (int i = 0; i < net->n_features; ++i) features[i] /= (double)volume;
    /* These two scalar features are deliberately not normalized. */
    features[stats + 3U] = sample->value.duty_cycle;
    features[stats + 4U] = sample->value.efficiency;
    return 0;
}

static int pool_reserve(DibNetwork *net, size_t need) {
    if (need <= net->pool_capacity) return 0;
    size_t capacity = net->pool_capacity ? net->pool_capacity : 1024U;
    while (capacity < need) {
        if (capacity > FISSION_N_POOL / 2U) {
            capacity = FISSION_N_POOL;
            break;
        }
        capacity *= 2U;
    }
    if (capacity > FISSION_N_POOL) capacity = FISSION_N_POOL;
    if ((size_t)net->n_features > SIZE_MAX / sizeof(double) / capacity) return -1;
    const size_t old_capacity = net->pool_capacity;
    double *features = realloc(net->pool_features, capacity * (size_t)net->n_features * sizeof(*features));
    if (!features) return -1;
    net->pool_features = features;
    double *targets = realloc(net->pool_targets, capacity * sizeof(*targets));
    if (!targets) return -1;
    net->pool_targets = targets;
    memset(net->pool_targets + old_capacity, 0, (capacity - old_capacity) * sizeof(*net->pool_targets));
    net->pool_capacity = capacity;
    return 0;
}

static int model_predict(DibNetwork *net, const double *features, double *prediction, double *gradient) {
    double y[1] = {0.0};
    double *dy_rows[1] = {gradient};
    const int status = dib_ml_model_func(net->model, net->coefficients,
        (dib_real *)features, y, gradient ? dy_rows : NULL, NULL);
    if (status) return -1;
    *prediction = y[0];
    return 0;
}

int dib_network_create(DibNetwork **out, int n_features, Pcg32 *rng) {
    if (!out || n_features <= 0 || !rng) return -1;
    *out = NULL;
    DibNetwork *net = calloc(1U, sizeof(*net));
    if (!net) return -1;
    net->n_features = n_features;
    net->m_corrector = 1.0;
    net->r_corrector = 1.0;
    net->model = dib_ff_alloc(0);
    if (!net->model || !net->model->param) goto fail;
    dib_ff *ff = (dib_ff *)net->model->param;
    ff->const_val = 1.0;
    if (add_dense_layer(ff, (dib_int)n_features, DIBNN_HIDDEN1_NODES, activation_leaky_clamp, true) ||
        add_dense_layer(ff, DIBNN_HIDDEN1_NODES, DIBNN_HIDDEN2_NODES, activation_leaky_clamp, false) ||
        add_dense_layer(ff, DIBNN_HIDDEN2_NODES, 1, activation_linear, false)) goto fail;
    dib_int nin = 0, nout = 0, ncoef = 0;
    dib_ml_info(net->model, &nin, &nout, &ncoef);
    if (nin != n_features || nout != 1 || ncoef <= 0) goto fail;
    net->n_coefficients = (int)ncoef;
    net->coefficients = calloc((size_t)ncoef, sizeof(*net->coefficients));
    net->moment1 = calloc((size_t)ncoef, sizeof(*net->moment1));
    net->moment2 = calloc((size_t)ncoef, sizeof(*net->moment2));
    if (!net->coefficients || !net->moment1 || !net->moment2) goto fail;
    if (initialize_coefficients(net, rng) || prepare_dibnn_workspace(net->model, net->n_coefficients)) goto fail;
    *out = net;
    return 0;
fail:
    dib_network_destroy(net);
    return -1;
}

void dib_network_destroy(DibNetwork *net) {
    if (!net) return;
    if (net->model) dib_ml_free(net->model);
    free(net->coefficients);
    free(net->moment1);
    free(net->moment2);
    free(net->pool_features);
    free(net->pool_targets);
    free(net);
}

size_t dib_network_feature_count(const DibNetwork *net) {
    return net ? (size_t)net->n_features : 0U;
}

int dib_network_infer(DibNetwork *net, const Sample *sample, const Settings *settings, double *prediction) {
    if (!net || !sample || !settings || !prediction) return -1;
    double *features = malloc((size_t)net->n_features * sizeof(*features));
    if (!features) return -1;
    const int status = make_features(net, sample, settings, features) || model_predict(net, features, prediction, NULL);
    free(features);
    return status ? -1 : 0;
}

int dib_network_append_trajectory(DibNetwork *net, const Sample *sample, const Settings *settings) {
    if (!net || !sample || !settings) return -1;
    if (net->pool_count < FISSION_N_POOL && pool_reserve(net, net->pool_count + 1U)) return -1;
    size_t pos;
    if (net->pool_count == FISSION_N_POOL) pos = net->write_position;
    else pos = net->pool_count;
    double *dst = net->pool_features + pos * (size_t)net->n_features;
    if (make_features(net, sample, settings, dst)) return -1;
    net->pool_targets[pos] = 0.0;
    if (net->pool_count < FISSION_N_POOL) ++net->pool_count;
    net->write_position = (net->write_position + 1U) % FISSION_N_POOL;
    ++net->trajectory_length;
    return 0;
}

void dib_network_new_trajectory(DibNetwork *net) {
    if (net) net->trajectory_length = 0U;
}

int dib_network_finish_trajectory(DibNetwork *net, double target) {
    if (!net || !net->pool_count || net->trajectory_length > net->pool_count) return -1;
    size_t pos = net->write_position;
    for (size_t i = 0; i < net->trajectory_length; ++i) {
        if (pos == 0U) pos = FISSION_N_POOL;
        --pos;
        if (pos >= net->pool_count) return -1;
        net->pool_targets[pos] = target;
    }
    return 0;
}

size_t dib_network_trajectory_length(const DibNetwork *net) {
    return net ? net->trajectory_length : 0U;
}

int dib_network_train(DibNetwork *net, Pcg32 *rng, double *loss_out) {
    if (!net || !rng || net->pool_count == 0U) return -1;
    double *gradient = calloc((size_t)net->n_coefficients, sizeof(*gradient));
    double *jacobian = malloc((size_t)net->n_coefficients * sizeof(*jacobian));
    double *input = malloc((size_t)net->n_features * sizeof(*input));
    if (!gradient || !jacobian || !input) {
        free(gradient); free(jacobian); free(input);
        return -1;
    }
    double loss = 0.0;
    for (int i = 0; i < FISSION_N_MINIBATCH; ++i) {
        const size_t row = (size_t)pcg32_bounded(rng, (uint32_t)net->pool_count);
        const double *source = net->pool_features + row * (size_t)net->n_features;
        memcpy(input, source, (size_t)net->n_features * sizeof(*input));
        double prediction = 0.0;
        if (model_predict(net, input, &prediction, jacobian)) {
            free(gradient); free(jacobian); free(input);
            return -1;
        }
        const double difference = prediction - net->pool_targets[row];
        loss += difference * difference / (double)FISSION_N_MINIBATCH;
        const double factor = 2.0 * difference / (double)FISSION_N_MINIBATCH;
        for (int j = 0; j < net->n_coefficients; ++j) gradient[j] += factor * jacobian[j];
    }
    net->m_corrector *= DIBNN_BETA1;
    net->r_corrector *= DIBNN_BETA2;
    ++net->training_steps;
    for (int j = 0; j < net->n_coefficients; ++j) {
        const double g = gradient[j];
        net->moment1[j] = DIBNN_BETA1 * net->moment1[j] + (1.0 - DIBNN_BETA1) * g;
        net->moment2[j] = DIBNN_BETA2 * net->moment2[j] + (1.0 - DIBNN_BETA2) * g * g;
        const double m_hat = net->moment1[j] / (1.0 - net->m_corrector);
        const double v_hat = net->moment2[j] / (1.0 - net->r_corrector);
        net->coefficients[j] -= DIBNN_LEARNING_RATE * m_hat / (sqrt(v_hat) + DIBNN_EPSILON);
    }
    free(gradient); free(jacobian); free(input);
    if (loss_out) *loss_out = loss;
    return 0;
}

static int write_block(FILE *stream, const void *ptr, size_t size, size_t count) {
    if (count == 0U) return 0;
    return fwrite(ptr, size, count, stream) == count ? 0 : -1;
}

static int read_block(FILE *stream, void *ptr, size_t size, size_t count) {
    if (count == 0U) return 0;
    return fread(ptr, size, count, stream) == count ? 0 : -1;
}

int dib_network_save(FILE *stream, const DibNetwork *net) {
    if (!stream || !net) return -1;
    const uint64_t pool_count = (uint64_t)net->pool_count;
    const uint64_t trajectory_length = (uint64_t)net->trajectory_length;
    const uint64_t write_position = (uint64_t)net->write_position;
    const uint64_t training_steps = net->training_steps;
    if (write_block(stream, &net->n_features, sizeof(net->n_features), 1U) ||
        write_block(stream, &net->n_coefficients, sizeof(net->n_coefficients), 1U) ||
        write_block(stream, &net->map_size, sizeof(net->map_size), 1U) ||
        write_block(stream, net->tile_map, sizeof(net->tile_map), 1U) ||
        write_block(stream, &net->m_corrector, sizeof(net->m_corrector), 1U) ||
        write_block(stream, &net->r_corrector, sizeof(net->r_corrector), 1U) ||
        write_block(stream, &training_steps, sizeof(training_steps), 1U) ||
        write_block(stream, &pool_count, sizeof(pool_count), 1U) ||
        write_block(stream, &trajectory_length, sizeof(trajectory_length), 1U) ||
        write_block(stream, &write_position, sizeof(write_position), 1U) ||
        write_block(stream, net->coefficients, sizeof(double), (size_t)net->n_coefficients) ||
        write_block(stream, net->moment1, sizeof(double), (size_t)net->n_coefficients) ||
        write_block(stream, net->moment2, sizeof(double), (size_t)net->n_coefficients) ||
        write_block(stream, net->pool_features, sizeof(double), net->pool_count * (size_t)net->n_features) ||
        write_block(stream, net->pool_targets, sizeof(double), net->pool_count)) return -1;
    return 0;
}

int dib_network_load(FILE *stream, DibNetwork **out, int n_features) {
    if (!stream || !out) return -1;
    *out = NULL;
    int stored_features = 0, stored_coefficients = 0, stored_map_size = 0;
    int tile_map[TILE_AIR + 1];
    double m_corrector = 0.0, r_corrector = 0.0;
    uint64_t training_steps = 0U, pool_count = 0U, trajectory_length = 0U, write_position = 0U;
    if (read_block(stream, &stored_features, sizeof(stored_features), 1U) ||
        read_block(stream, &stored_coefficients, sizeof(stored_coefficients), 1U) ||
        read_block(stream, &stored_map_size, sizeof(stored_map_size), 1U) ||
        read_block(stream, tile_map, sizeof(tile_map), 1U) ||
        read_block(stream, &m_corrector, sizeof(m_corrector), 1U) ||
        read_block(stream, &r_corrector, sizeof(r_corrector), 1U) ||
        read_block(stream, &training_steps, sizeof(training_steps), 1U) ||
        read_block(stream, &pool_count, sizeof(pool_count), 1U) ||
        read_block(stream, &trajectory_length, sizeof(trajectory_length), 1U) ||
        read_block(stream, &write_position, sizeof(write_position), 1U)) return -1;
    if ((n_features > 0 && stored_features != n_features) || stored_features <= 0 ||
        stored_coefficients <= 0 || stored_map_size <= 0 || stored_map_size > TILE_AIR + 1 ||
        stored_features != stored_map_size * 2 - 1 + 5 ||
        pool_count > FISSION_N_POOL || trajectory_length > pool_count ||
        write_position >= FISSION_N_POOL ||
        (pool_count < FISSION_N_POOL && write_position != pool_count) ||
        !isfinite(m_corrector) || !isfinite(r_corrector) ||
        m_corrector <= 0.0 || m_corrector > 1.0 || r_corrector <= 0.0 || r_corrector > 1.0) return -1;
    n_features = stored_features;
    DibNetwork *net = NULL;
    Pcg32 dummy;
    pcg32_seed(&dummy, 1U, 1U);
    if (dib_network_create(&net, n_features, &dummy)) return -1;
    if (net->n_coefficients != stored_coefficients) {
        dib_network_destroy(net);
        return -1;
    }
    net->map_size = stored_map_size;
    memcpy(net->tile_map, tile_map, sizeof(tile_map));
    net->m_corrector = m_corrector;
    net->r_corrector = r_corrector;
    net->training_steps = training_steps;
    net->pool_count = (size_t)pool_count;
    net->trajectory_length = (size_t)trajectory_length;
    net->write_position = (size_t)write_position;
    if (net->pool_count && pool_reserve(net, net->pool_count)) {
        dib_network_destroy(net);
        return -1;
    }
    if (read_block(stream, net->coefficients, sizeof(double), (size_t)net->n_coefficients) ||
        read_block(stream, net->moment1, sizeof(double), (size_t)net->n_coefficients) ||
        read_block(stream, net->moment2, sizeof(double), (size_t)net->n_coefficients) ||
        read_block(stream, net->pool_features, sizeof(double), net->pool_count * (size_t)net->n_features) ||
        read_block(stream, net->pool_targets, sizeof(double), net->pool_count)) {
        dib_network_destroy(net);
        return -1;
    }
    for (int i = 0; i < net->n_coefficients; ++i) {
        if (!isfinite(net->coefficients[i]) || !isfinite(net->moment1[i]) || !isfinite(net->moment2[i])) {
            dib_network_destroy(net);
            return -1;
        }
    }
    const size_t feature_values = net->pool_count * (size_t)net->n_features;
    for (size_t i = 0; i < feature_values; ++i) {
        if (!isfinite(net->pool_features[i])) {
            dib_network_destroy(net);
            return -1;
        }
    }
    for (size_t i = 0; i < net->pool_count; ++i) {
        if (!isfinite(net->pool_targets[i])) {
            dib_network_destroy(net);
            return -1;
        }
    }
    *out = net;
    return 0;
}

/* Called by the checkpoint loader once dimensions and settings are known. */
int dib_network_configure_map(DibNetwork *net, const Settings *settings) {
    return build_feature_map(net, settings);
}
