#include "evaluation.h"

#include <stdlib.h>
#include <string.h>

size_t state_index(const Settings *s, int x, int y, int z) {
    return ((size_t)x * (size_t)s->size_y + (size_t)y) * (size_t)s->size_z + (size_t)z;
}

void evaluation_init(Evaluation *e) {
    memset(e, 0, sizeof(*e));
}

void evaluation_destroy(Evaluation *e) {
    free(e->invalid_tiles);
    memset(e, 0, sizeof(*e));
}

int sample_init(Sample *sample, const Settings *s) {
    memset(sample, 0, sizeof(*sample));
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    sample->state = malloc(volume * sizeof(*sample->state));
    if (!sample->state) return -1;
    evaluation_init(&sample->value);
    for (size_t i = 0; i < volume; ++i) sample->state[i] = settings_tile_air(s);
    return 0;
}

void sample_destroy(Sample *sample) {
    free(sample->state);
    evaluation_destroy(&sample->value);
    memset(sample, 0, sizeof(*sample));
}

int sample_copy(Sample *dst, const Sample *src, const Settings *s) {
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    if (!dst->state || !src->state) return -1;
    memcpy(dst->state, src->state, volume * sizeof(*dst->state));
    memcpy(dst->limit, src->limit, sizeof(dst->limit));
    memcpy(dst->fuel_limit, src->fuel_limit, sizeof(dst->fuel_limit));
    memcpy(dst->source_limit, src->source_limit, sizeof(dst->source_limit));
    dst->value.power_mult = src->value.power_mult;
    dst->value.heat_mult = src->value.heat_mult;
    dst->value.cooling = src->value.cooling;
    dst->value.breed = src->value.breed;
    dst->value.heat = src->value.heat;
    dst->value.net_heat = src->value.net_heat;
    dst->value.duty_cycle = src->value.duty_cycle;
    dst->value.avg_mult = src->value.avg_mult;
    dst->value.power = src->value.power;
    dst->value.avg_power = src->value.avg_power;
    dst->value.avg_breed = src->value.avg_breed;
    dst->value.efficiency = src->value.efficiency;
    dst->value.raw_output = src->value.raw_output;
    dst->value.raw_efficiency = src->value.raw_efficiency;
    dst->value.density = src->value.density;
    dst->value.sparsity_penalty = src->value.sparsity_penalty;
    dst->value.n_functional_blocks = src->value.n_functional_blocks;
    dst->value.total_positive_net_heat = src->value.total_positive_net_heat;
    dst->value.irradiator_flux = src->value.irradiator_flux;
    dst->value.n_active_cells = src->value.n_active_cells;
    dst->value.active_cells_with_shield = src->value.active_cells_with_shield;
    dst->value.total_raw_flux = src->value.total_raw_flux;
    dst->value.max_cell_flux = src->value.max_cell_flux;
    if (src->value.invalid_count > dst->value.invalid_capacity) {
        Coord *p = realloc(dst->value.invalid_tiles, src->value.invalid_count * sizeof(*p));
        if (!p) return -1;
        dst->value.invalid_tiles = p;
        dst->value.invalid_capacity = src->value.invalid_count;
    }
    if (src->value.invalid_count) memcpy(dst->value.invalid_tiles, src->value.invalid_tiles, src->value.invalid_count * sizeof(*dst->value.invalid_tiles));
    dst->value.invalid_count = src->value.invalid_count;
    return 0;
}
