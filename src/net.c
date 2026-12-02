#include "fission.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NET_H1 128
#define NET_H2 64
#define NET_LEAK 0.1
#define NET_LEARNING_RATE 0.01
#define NET_BETA1 0.9
#define NET_BETA2 0.999
#define NET_EPSILON 1e-8

typedef struct {
    size_t w1, b1, w2, b2, w3, b3, total;
} NetLayout;

struct Net {
    int n_features;
    int n_coefficients;
    int map_size;
    int tile_map[TILE_STORAGE_COUNT];
    NetLayout layout;
    double *coefficients;
    double *moment1;
    double *moment2;
    double *gradient;
    double *features;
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

static NetLayout make_layout(size_t nf) {
    NetLayout l;
    l.w1 = 0U;
    l.b1 = l.w1 + (size_t)NET_H1 * nf;
    l.w2 = l.b1 + NET_H1;
    l.b2 = l.w2 + (size_t)NET_H2 * NET_H1;
    l.w3 = l.b2 + NET_H2;
    l.b3 = l.w3 + NET_H2;
    l.total = l.b3 + 1U;
    return l;
}

static inline double act(double x) {
    return NET_LEAK * x + (x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x));
}

static inline double dact(double x) {
    return NET_LEAK + (fabs(x) < 1.0 ? 1.0 : 0.0);
}

typedef struct {
    double z1[NET_H1], a1[NET_H1];
    double z2[NET_H2], a2[NET_H2];
} NetScratch;

static double net_forward(const Net *net, const double *x, NetScratch *s) {
    const NetLayout *l = &net->layout;
    const double *p = net->coefficients;
    const size_t nf = (size_t)net->n_features;
    for (size_t i = 0U; i < NET_H1; ++i) {
        const double *w = p + l->w1 + i * nf;
        double sum = p[l->b1 + i];
        for (size_t j = 0U; j < nf; ++j) sum += w[j] * x[j];
        s->z1[i] = sum;
        s->a1[i] = act(sum);
    }
    for (size_t i = 0U; i < NET_H2; ++i) {
        const double *w = p + l->w2 + i * NET_H1;
        double sum = p[l->b2 + i];
        for (size_t j = 0U; j < NET_H1; ++j) sum += w[j] * s->a1[j];
        s->z2[i] = sum;
        s->a2[i] = act(sum);
    }
    double out = p[l->b3];
    for (size_t i = 0U; i < NET_H2; ++i) out += p[l->w3 + i] * s->a2[i];
    return out;
}

static double net_backward(const Net *net, const double *x, double target, double scale, double *grad) {
    const NetLayout *l = &net->layout;
    const double *p = net->coefficients;
    const size_t nf = (size_t)net->n_features;
    NetScratch s;
    const double out = net_forward(net, x, &s);
    const double g = scale * 2.0 * (out - target);
    double d1[NET_H1] = {0.0};
    double d2[NET_H2];

    grad[l->b3] += g;
    for (size_t i = 0U; i < NET_H2; ++i) {
        grad[l->w3 + i] += g * s.a2[i];
        d2[i] = g * p[l->w3 + i] * dact(s.z2[i]);
        grad[l->b2 + i] += d2[i];
    }
    for (size_t i = 0U; i < NET_H2; ++i) {
        const double *w = p + l->w2 + i * NET_H1;
        double *gw = grad + l->w2 + i * NET_H1;
        const double di = d2[i];
        for (size_t j = 0U; j < NET_H1; ++j) {
            gw[j] += di * s.a1[j];
            d1[j] += di * w[j];
        }
    }
    for (size_t j = 0U; j < NET_H1; ++j) {
        const double dj = d1[j] * dact(s.z1[j]);
        double *gw = grad + l->w1 + j * nf;
        grad[l->b1 + j] += dj;
        for (size_t k = 0U; k < nf; ++k) gw[k] += dj * x[k];
    }
    return out;
}

static int build_feature_map(Net *net, const Settings *settings) {
    int expected[TILE_STORAGE_COUNT];
    for (int i = 0; i < TILE_STORAGE_COUNT; ++i) expected[i] = -1;
    const int air = settings_tile_air(settings);
    int map_size = 0;
    if (settings->algorithm == ALGORITHM_OVERHAUL) {
        for (int i = 0; i < OV_AIR; ++i)
            if (settings->limit[i] != 0) expected[i] = map_size++;
        for (int fuel = 0; fuel < settings->overhaul_fuel_count; ++fuel) {
            if (settings->overhaul_fuels[fuel].limit == 0) continue;
            const int variants = settings->overhaul_fuels[fuel].self_priming ? 1 : 4;
            for (int source = 0; source < variants; ++source) {
                if (source && settings->overhaul_source_limit[source - 1] == 0) continue;
                expected[OV_CELL_BASE + fuel * 4 + source] = map_size++;
            }
        }
    } else {
        for (int i = 0; i < TILE_COUNT; ++i)
            if (settings->limit[i] != 0) expected[i] = map_size++;
    }
    expected[air] = map_size++;
    const int n_features = map_size * 2 - 1 + 5 + FISSION_NET_SPATIAL_FEATURES;
    if (n_features <= 0 || n_features != net->n_features) return -1;

    if (net->map_size != 0) {
        if (net->map_size != map_size || memcmp(net->tile_map, expected, sizeof(expected))) return -1;
        return 0;
    }
    memcpy(net->tile_map, expected, sizeof(expected));
    net->map_size = map_size;
    return 0;
}

static double random_normal(Pcg32 *rng) {
    const double u1 = ((double)pcg32_next(rng) + 0.5) / 4294967296.0;
    const double u2 = pcg32_unit(rng);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586476925286766559 * u2);
}

static void init_weights(double *w, size_t count, size_t fan_in, Pcg32 *rng) {
    const double scale = 1.0 / sqrt((double)fan_in);
    for (size_t i = 0U; i < count; ++i) w[i] = random_normal(rng) * scale;
}

static void initialize_coefficients(Net *net, Pcg32 *rng) {
    const NetLayout *l = &net->layout;
    const size_t nf = (size_t)net->n_features;

    init_weights(net->coefficients + l->w1, (size_t)NET_H1 * nf, nf, rng);
    init_weights(net->coefficients + l->w2, (size_t)NET_H2 * NET_H1, NET_H1, rng);
    init_weights(net->coefficients + l->w3, NET_H2, NET_H2, rng);
}

static int make_features(const Net *net, const Sample *sample, const Settings *settings, double *features) {
    if (!sample || !sample->state || !features) return -1;
    memset(features, 0, (size_t)net->n_features * sizeof(*features));
    const size_t volume = (size_t)settings->size_x * (size_t)settings->size_y * (size_t)settings->size_z;
    for (size_t i = 0; i < volume; ++i) {
        const int tile = sample->state[i];
        const int tile_end = settings_overhaul_tile_end(settings);
        if (tile < 0 || tile >= tile_end || net->tile_map[tile] < 0) return -1;
        features[net->tile_map[tile]] += 1.0;

        const int z = (int)(i % (size_t)settings->size_z);
        const size_t yz = i / (size_t)settings->size_z;
        const int y = (int)(yz % (size_t)settings->size_y);
        const int x = (int)(yz / (size_t)settings->size_y);
        const double rx = settings->size_x > 1
            ? fabs((2.0 * (double)x - (double)(settings->size_x - 1)) /
                (double)(settings->size_x - 1)) : 0.0;
        const double ry = settings->size_y > 1
            ? fabs((2.0 * (double)y - (double)(settings->size_y - 1)) /
                (double)(settings->size_y - 1)) : 0.0;
        const double rz = settings->size_z > 1
            ? fabs((2.0 * (double)z - (double)(settings->size_z - 1)) /
                (double)(settings->size_z - 1)) : 0.0;
        const double radius = fmax(rx, fmax(ry, rz));
        const size_t shell = radius < (1.0 / 3.0) ? 0U :
            (radius < (2.0 / 3.0) ? 1U : 2U);
        size_t family = SIZE_MAX;
        if (settings->algorithm == ALGORITHM_OVERHAUL) {
            if (tile >= OV_CELL_BASE) family = 0U;
            else if (tile >= OV_MODERATOR_0 && tile <= OV_MODERATOR_2) family = 1U;
            else if (tile >= 0 && tile < OV_MODERATOR_0) family = 2U;
            else if (tile >= OV_REFLECTOR_0 && tile < OV_AIR) family = 3U;
        } else {
            if (tile == TILE_CELL) family = 0U;
            else if (tile == TILE_MODERATOR) family = 1U;
            else if (tile >= 0 && tile < TILE_ACTIVE_BASE) family = 2U;
            else if (tile >= TILE_ACTIVE_BASE && tile < TILE_CELL) family = 3U;
        }
        if (family != SIZE_MAX) {
            const size_t spatial_offset = (size_t)(net->map_size * 2 - 1 + 5);
            features[spatial_offset + shell * 4U + family] += 1.0;
        }
    }
    for (size_t i = 0; i < sample->value.invalid_count; ++i) {
        const Coord c = sample->value.invalid_tiles[i];
        const int tile = sample->state[state_index(settings, c.x, c.y, c.z)];
        if (tile >= 0 && tile < settings_tile_air(settings) && net->tile_map[tile] >= 0) {
            features[net->map_size + net->tile_map[tile]] += 1.0;
        }
    }
    const size_t stats = (size_t)(net->map_size * 2 - 1);

    features[stats + 0U] = settings->algorithm == ALGORITHM_OVERHAUL
        ? sample->value.power : sample->value.power_mult;
    features[stats + 1U] = settings->algorithm == ALGORITHM_OVERHAUL
        ? sample->value.heat : sample->value.heat_mult;
    double heat_scale = settings->fuel_base_heat;
    if (settings->algorithm == ALGORITHM_OVERHAUL) {
        heat_scale = HUGE_VAL;
        for (int i = 0; i < settings->overhaul_fuel_count; ++i)
            if ((double)settings->overhaul_fuels[i].heat < heat_scale) heat_scale = (double)settings->overhaul_fuels[i].heat;
        if (!isfinite(heat_scale) || heat_scale <= 0.0) heat_scale = 1.0;
    }
    features[stats + 2U] = sample->value.cooling / heat_scale;
    for (size_t i = 0U; i < stats + 3U; ++i) features[i] /= (double)volume;
    features[stats + 3U] = sample->value.duty_cycle;
    features[stats + 4U] = sample->value.efficiency;
    const size_t spatial = stats + 5U;
    for (size_t i = 0U; i < FISSION_NET_SPATIAL_FEATURES; ++i)
        features[spatial + i] /= (double)volume;
    return 0;
}

static int pool_reserve(Net *net, size_t need) {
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

static Net *net_alloc(int n_features) {
    if (n_features <= 0) return nullptr;
    Net *net = calloc(1U, sizeof(*net));
    if (!net) return nullptr;
    net->n_features = n_features;
    net->m_corrector = 1.0;
    net->r_corrector = 1.0;
    net->layout = make_layout((size_t)n_features);
    if (net->layout.total > (size_t)INT32_MAX) { free(net); return nullptr; }
    net->n_coefficients = (int)net->layout.total;
    net->coefficients = calloc(net->layout.total, sizeof(*net->coefficients));
    net->moment1 = calloc(net->layout.total, sizeof(*net->moment1));
    net->moment2 = calloc(net->layout.total, sizeof(*net->moment2));
    net->gradient = calloc(net->layout.total, sizeof(*net->gradient));
    net->features = calloc((size_t)n_features, sizeof(*net->features));
    if (!net->coefficients || !net->moment1 || !net->moment2 || !net->gradient || !net->features) {
        net_destroy(net);
        return nullptr;
    }
    return net;
}

int net_create(Net **out, int n_features, Pcg32 *rng) {
    if (!out || !rng) return -1;
    *out = nullptr;
    Net *net = net_alloc(n_features);
    if (!net) return -1;
    initialize_coefficients(net, rng);
    *out = net;
    return 0;
}

void net_destroy(Net *net) {
    if (!net) return;
    free(net->coefficients);
    free(net->moment1);
    free(net->moment2);
    free(net->gradient);
    free(net->features);
    free(net->pool_features);
    free(net->pool_targets);
    free(net);
}

size_t net_feature_count(const Net *net) {
    return net ? (size_t)net->n_features : 0U;
}

int net_infer(Net *net, const Sample *sample, const Settings *settings, double *prediction) {
    if (!net || !sample || !settings || !prediction) return -1;
    if (make_features(net, sample, settings, net->features)) return -1;
    NetScratch s;
    *prediction = net_forward(net, net->features, &s);
    return 0;
}

int net_append_trajectory(Net *net, const Sample *sample, const Settings *settings) {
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

void net_new_trajectory(Net *net) {
    if (net) net->trajectory_length = 0U;
}

int net_finish_trajectory(Net *net, double target) {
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

size_t net_trajectory_length(const Net *net) {
    return net ? net->trajectory_length : 0U;
}

int net_train(Net *net, Pcg32 *rng, double *loss_out) {
    if (!net || !rng || net->pool_count == 0U) return -1;
    const size_t n = (size_t)net->n_coefficients;
    double *grad = net->gradient;
    memset(grad, 0, n * sizeof(*grad));
    double loss = 0.0;
    const double inv_batch = 1.0 / (double)FISSION_N_MINIBATCH;
    for (int i = 0; i < FISSION_N_MINIBATCH; ++i) {
        const size_t row = (size_t)pcg32_bounded(rng, (uint32_t)net->pool_count);
        const double *x = net->pool_features + row * (size_t)net->n_features;
        const double target = net->pool_targets[row];
        const double prediction = net_backward(net, x, target, inv_batch, grad);
        const double difference = prediction - target;
        loss += difference * difference * inv_batch;
    }
    net->m_corrector *= NET_BETA1;
    net->r_corrector *= NET_BETA2;
    ++net->training_steps;
    const double m_scale = 1.0 / (1.0 - net->m_corrector);
    const double r_scale = 1.0 / (1.0 - net->r_corrector);
    for (size_t j = 0U; j < n; ++j) {
        const double g = grad[j];
        net->moment1[j] = NET_BETA1 * net->moment1[j] + (1.0 - NET_BETA1) * g;
        net->moment2[j] = NET_BETA2 * net->moment2[j] + (1.0 - NET_BETA2) * g * g;
        const double m_hat = net->moment1[j] * m_scale;
        const double v_hat = net->moment2[j] * r_scale;
        net->coefficients[j] -= NET_LEARNING_RATE * m_hat / (sqrt(v_hat) + NET_EPSILON);
    }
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

int net_save(FILE *stream, const Net *net) {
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

int net_load(FILE *stream, Net **out, int n_features) {
    if (!stream || !out) return -1;
    *out = nullptr;
    int stored_features = 0, stored_coefficients = 0, stored_map_size = 0;
    int tile_map[TILE_STORAGE_COUNT];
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
        stored_coefficients <= 0 || stored_map_size <= 0 || stored_map_size > TILE_STORAGE_COUNT ||
        stored_features != stored_map_size * 2 - 1 + 5 + FISSION_NET_SPATIAL_FEATURES ||
        pool_count > FISSION_N_POOL || trajectory_length > pool_count ||
        write_position >= FISSION_N_POOL ||
        (pool_count < FISSION_N_POOL && write_position != pool_count) ||
        !isfinite(m_corrector) || !isfinite(r_corrector) ||
        m_corrector <= 0.0 || m_corrector > 1.0 || r_corrector <= 0.0 || r_corrector > 1.0) return -1;
    n_features = stored_features;
    Net *net = net_alloc(n_features);
    if (!net) return -1;
    if (net->n_coefficients != stored_coefficients) {
        net_destroy(net);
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
        net_destroy(net);
        return -1;
    }
    if (read_block(stream, net->coefficients, sizeof(double), (size_t)net->n_coefficients) ||
        read_block(stream, net->moment1, sizeof(double), (size_t)net->n_coefficients) ||
        read_block(stream, net->moment2, sizeof(double), (size_t)net->n_coefficients) ||
        read_block(stream, net->pool_features, sizeof(double), net->pool_count * (size_t)net->n_features) ||
        read_block(stream, net->pool_targets, sizeof(double), net->pool_count)) {
        net_destroy(net);
        return -1;
    }
    for (int i = 0; i < net->n_coefficients; ++i) {
        if (!isfinite(net->coefficients[i]) || !isfinite(net->moment1[i]) || !isfinite(net->moment2[i])) {
            net_destroy(net);
            return -1;
        }
    }
    const size_t feature_values = net->pool_count * (size_t)net->n_features;
    for (size_t i = 0; i < feature_values; ++i) {
        if (!isfinite(net->pool_features[i])) {
            net_destroy(net);
            return -1;
        }
    }
    for (size_t i = 0; i < net->pool_count; ++i) {
        if (!isfinite(net->pool_targets[i])) {
            net_destroy(net);
            return -1;
        }
    }
    *out = net;
    return 0;
}

int net_configure_map(Net *net, const Settings *settings) {
    return build_feature_map(net, settings);
}
