#include "evaluator_internal.h"
#include "tile.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define OV_NEUTRON_REACH 4
#define OV_SHIELD_EFFICIENCY 0.5
#define OV_SHIELD_HEAT_PER_FLUX 5
#define OV_SPARSITY_THRESHOLD 0.75
#define OV_MAX_SPARSITY_PENALTY 0.5
#define OV_COOLING_LENIENCY 10

typedef struct {
    double efficiency;
    int flux;
    int n_moderators;
    bool reflected;
    bool present;
} OvFluxEdge;

typedef struct {
    OvFluxEdge edges[6];
    double positional_efficiency;
    double flux_efficiency;
    double efficiency;
    int neutron_source;
    int flux;
    int heat_mult;
    int cluster;
    int source_blocked;
    int excluded_from_roots;
    int propagated;
    int propagation_cursor;
    int active;
    int functional;
} OvTile;

typedef struct {
    double raw_output;
    double raw_efficiency;
    double output;
    double efficiency;
    int heat;
    int cooling;
    int net_heat;
    int has_casing_connection;
} OvCluster;

typedef struct {
    OvTile *tiles;
    OvCluster *clusters;
    size_t *cells;
    size_t *tier1;
    size_t *tier2;
    size_t *tier3;
    size_t *shields;
    size_t *irradiators;
    size_t *conductors;
    size_t *flux_roots;
    size_t *stack;
    size_t cell_count;
    size_t tier1_count;
    size_t tier2_count;
    size_t tier3_count;
    size_t shield_count;
    size_t irradiator_count;
    size_t conductor_count;
    size_t flux_root_count;
    size_t cluster_count;
    int total_raw_flux;
    bool shield_on;
} OvContext;

static const int ov_directions[6][3] = {
    {-1, 0, 0}, {1, 0, 0}, {0, -1, 0},
    {0, 1, 0}, {0, 0, -1}, {0, 0, 1}
};

static const double ov_moderator_efficiencies[3] = {1.1, 1.05, 1.0};
static const double ov_source_efficiencies[3] = {1.0, 0.95, 0.9};
static const double ov_reflector_efficiencies[2] = {0.5, 0.25};
static const double ov_reflector_flux_mults[2] = {1.0, 0.5};
static const int ov_moderator_fluxes[3] = {10, 22, 36};
static const int ov_cooling_rates[OV_AIR] = {
    55, 50, 85, 80, 70, 105, 90, 100, 110, 115, 145, 65, 95, 200, 195, 75,
    120, 60, 160, 130, 125, 150, 175, 170, 165, 180, 140, 135, 185, 190, 155, 205
};

static size_t ov_index(const Settings *s, int x, int y, int z) {
    return state_index(s, x, y, z);
}

static bool ov_in_bounds(const Settings *s, int x, int y, int z) {
    return x >= 0 && y >= 0 && z >= 0 &&
        x < s->size_x && y < s->size_y && z < s->size_z;
}

static bool ov_is_cell(int tile) {
    return tile >= OV_CELL_BASE;
}

static int ov_cell_fuel(int tile) {
    return (tile - OV_CELL_BASE) / 4;
}

static int ov_cell_source(int tile) {
    return (tile - OV_CELL_BASE) % 4;
}

static const OverhaulFuel *ov_cell_fuel_data(const Settings *s, int tile) {
    const int fuel = ov_cell_fuel(tile);
    return fuel >= 0 && fuel < s->overhaul_fuel_count ? &s->overhaul_fuels[fuel] : nullptr;
}

static int ov_add_index(size_t *items, size_t *count, size_t capacity, size_t index) {
    if (*count >= capacity) return -1;
    items[(*count)++] = index;
    return 0;
}

static int ov_context_init(Evaluator *e) {
    OvContext *ctx = calloc(1U, sizeof(*ctx));
    if (!ctx) return -1;
    const size_t n = e->volume;
    if (n > SIZE_MAX / sizeof(*ctx->tiles) || n > SIZE_MAX / sizeof(*ctx->clusters) ||
        n > SIZE_MAX / sizeof(*ctx->cells)) {
        free(ctx);
        return -1;
    }
    ctx->tiles = calloc(n, sizeof(*ctx->tiles));
    ctx->clusters = calloc(n, sizeof(*ctx->clusters));
    ctx->cells = malloc(n * sizeof(*ctx->cells));
    ctx->tier1 = malloc(n * sizeof(*ctx->tier1));
    ctx->tier2 = malloc(n * sizeof(*ctx->tier2));
    ctx->tier3 = malloc(n * sizeof(*ctx->tier3));
    ctx->shields = malloc(n * sizeof(*ctx->shields));
    ctx->irradiators = malloc(n * sizeof(*ctx->irradiators));
    ctx->conductors = malloc(n * sizeof(*ctx->conductors));
    ctx->flux_roots = malloc(n * sizeof(*ctx->flux_roots));
    ctx->stack = malloc(n * sizeof(*ctx->stack));
    if (!ctx->tiles || !ctx->clusters || !ctx->cells || !ctx->tier1 ||
        !ctx->tier2 || !ctx->tier3 || !ctx->shields || !ctx->irradiators ||
        !ctx->conductors || !ctx->flux_roots || !ctx->stack) {
        free(ctx->tiles); free(ctx->clusters); free(ctx->cells); free(ctx->tier1);
        free(ctx->tier2); free(ctx->tier3); free(ctx->shields); free(ctx->irradiators);
        free(ctx->conductors); free(ctx->flux_roots); free(ctx->stack); free(ctx);
        return -1;
    }
    e->overhaul = ctx;
    return 0;
}

void overhaul_destroy(Evaluator *e) {
    if (!e || !e->overhaul) return;
    OvContext *ctx = e->overhaul;
    free(ctx->tiles); free(ctx->clusters); free(ctx->cells); free(ctx->tier1);
    free(ctx->tier2); free(ctx->tier3); free(ctx->shields); free(ctx->irradiators);
    free(ctx->conductors); free(ctx->flux_roots); free(ctx->stack); free(ctx);
    e->overhaul = nullptr;
}

static bool ov_valid_cell_id(const Settings *s, int tile) {
    if (!ov_is_cell(tile)) return false;
    const int fuel = ov_cell_fuel(tile);
    const int source = ov_cell_source(tile);
    if (fuel < 0 || fuel >= s->overhaul_fuel_count) return false;
    if (source > 3) return false;
    return !s->overhaul_fuels[fuel].self_priming || source == 0;
}

static void ov_check_neutron_source(const Settings *s, const int *state,
        OvContext *ctx, size_t index) {
    OvTile *cell = &ctx->tiles[index];
    if (!cell->neutron_source) return;
    const int z = (int)(index % (size_t)s->size_z);
    const size_t yz = index / (size_t)s->size_z;
    const int y = (int)(yz % (size_t)s->size_y);
    const int x = (int)(yz / (size_t)s->size_y);
    for (int d = 0; d < 6; ++d) {
        int cx = x, cy = y, cz = z;
        bool blocked = false;
        while (!blocked) {
            cx += ov_directions[d][0];
            cy += ov_directions[d][1];
            cz += ov_directions[d][2];
            if (!ov_in_bounds(s, cx, cy, cz)) return;
            const int tile = state[ov_index(s, cx, cy, cz)];
            if (tile == OV_REFLECTOR_0 || tile == OV_IRRADIATOR || ov_is_cell(tile))
                blocked = true;
        }
    }
    cell->neutron_source = 0;
    cell->source_blocked = 1;
}

static void ov_compute_flux_edges(const Settings *s, const int *state,
        OvContext *ctx, size_t index) {
    OvTile *cell = &ctx->tiles[index];
    const int z = (int)(index % (size_t)s->size_z);
    const size_t yz = index / (size_t)s->size_z;
    const int y = (int)(yz % (size_t)s->size_y);
    const int x = (int)(yz / (size_t)s->size_y);
    for (int d = 0; d < 6; ++d) {
        OvFluxEdge edge = {0};
        int cx = x, cy = y, cz = z;
        bool success = false;
        for (edge.n_moderators = 0; edge.n_moderators <= OV_NEUTRON_REACH;
                ++edge.n_moderators) {
            cx += ov_directions[d][0];
            cy += ov_directions[d][1];
            cz += ov_directions[d][2];
            if (!ov_in_bounds(s, cx, cy, cz)) break;
            const int tile = state[ov_index(s, cx, cy, cz)];
            bool stop = false;
            if (tile >= OV_MODERATOR_0 && tile <= OV_MODERATOR_2) {
                const int type = tile - OV_MODERATOR_0;
                edge.efficiency += ov_moderator_efficiencies[type];
                edge.flux += ov_moderator_fluxes[type];
            } else if (tile == OV_SHIELD) {
                if (ctx->shield_on) stop = true;
                else edge.efficiency += OV_SHIELD_EFFICIENCY;
            } else if (ov_is_cell(tile)) {
                stop = true;
                if (edge.n_moderators) {
                    edge.efficiency /= (double)edge.n_moderators;
                    success = true;
                }
            } else if (tile == OV_IRRADIATOR) {
                stop = true;
                if (edge.n_moderators) {
                    edge.efficiency = 0.0;
                    success = true;
                }
            } else if (tile == OV_REFLECTOR_0 || tile == OV_REFLECTOR_1) {
                stop = true;
                if (edge.n_moderators && edge.n_moderators <= OV_NEUTRON_REACH / 2) {
                    const int type = tile - OV_REFLECTOR_0;
                    edge.efficiency = ov_reflector_efficiencies[type] *
                        edge.efficiency / (double)edge.n_moderators;
                    edge.flux = (int)(2.0 * (double)edge.flux * ov_reflector_flux_mults[type]);
                    edge.reflected = true;
                    success = true;
                }
            } else {
                stop = true;
            }
            if (stop) break;
        }
        if (success) {
            edge.present = true;
            cell->edges[d] = edge;
            ctx->total_raw_flux += edge.flux;
        }
    }
}

static void ov_propagate_from(const Settings *s, const int *state,
        OvContext *ctx, size_t root) {
    if (ctx->tiles[root].propagated) return;
    size_t stack_count = 1U;
    ctx->stack[0] = root;
    ctx->tiles[root].propagated = 1;
    ctx->tiles[root].propagation_cursor = 0;
    while (stack_count) {
        const size_t index = ctx->stack[stack_count - 1U];
        OvTile *cell = &ctx->tiles[index];
        if (cell->propagation_cursor >= 6) {
            --stack_count;
            continue;
        }
        const int d = cell->propagation_cursor++;
        OvFluxEdge *edge = &cell->edges[d];
        if (!edge->present) continue;
        if (edge->reflected) {
            cell->flux += edge->flux;
            continue;
        }
        const int z = (int)(index % (size_t)s->size_z);
        const size_t yz = index / (size_t)s->size_z;
        const int y = (int)(yz % (size_t)s->size_y);
        const int x = (int)(yz / (size_t)s->size_y);
        const int cx = x + ov_directions[d][0] * (edge->n_moderators + 1);
        const int cy = y + ov_directions[d][1] * (edge->n_moderators + 1);
        const int cz = z + ov_directions[d][2] * (edge->n_moderators + 1);
        if (!ov_in_bounds(s, cx, cy, cz)) continue;
        const size_t target_index = ov_index(s, cx, cy, cz);
        const int target_type = state[target_index];
        if (!ov_is_cell(target_type)) continue;
        OvTile *target = &ctx->tiles[target_index];
        target->flux += edge->flux;
        const OverhaulFuel *fuel = ov_cell_fuel_data(s, target_type);
        if (fuel && target->flux >= fuel->criticality && !target->propagated &&
            stack_count < (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z) {
            target->propagated = 1;
            target->propagation_cursor = 0;
            ctx->stack[stack_count++] = target_index;
        }
    }
}

static void ov_propagate_flux(const Settings *s, const int *state, OvContext *ctx) {
    bool converged = false;
    while (!converged) {
        ctx->flux_root_count = 0U;
        for (size_t i = 0U; i < ctx->cell_count; ++i) {
            const size_t index = ctx->cells[i];
            const int tile = state[index];
            const OverhaulFuel *fuel = ov_cell_fuel_data(s, tile);
            OvTile *cell = &ctx->tiles[index];
            if (fuel && !cell->excluded_from_roots &&
                (fuel->self_priming || cell->neutron_source ||
                    (ctx->shield_on && cell->flux >= fuel->criticality)))
                (void)ov_add_index(ctx->flux_roots, &ctx->flux_root_count, ctx->cell_count, index);
            cell->propagated = 0;
            cell->flux = 0;
        }
        for (size_t i = 0U; i < ctx->flux_root_count; ++i)
            ov_propagate_from(s, state, ctx, ctx->flux_roots[i]);
        converged = true;
        for (size_t i = 0U; i < ctx->flux_root_count; ++i) {
            const size_t index = ctx->flux_roots[i];
            const OverhaulFuel *fuel = ov_cell_fuel_data(s, state[index]);
            if (fuel && ctx->tiles[index].flux < fuel->criticality) {
                ctx->tiles[index].excluded_from_roots = 1;
                converged = false;
            }
        }
    }
}

static void ov_compute_flux_activation(const Settings *s, const int *state,
        OvContext *ctx, Evaluation *result) {
    result->n_active_cells = 0;
    result->max_cell_flux = 0;
    for (size_t ci = 0U; ci < ctx->cell_count; ++ci) {
        const size_t index = ctx->cells[ci];
        OvTile *cell = &ctx->tiles[index];
        const int tile = state[index];
        const OverhaulFuel *fuel = ov_cell_fuel_data(s, tile);
        if (!fuel) continue;
        if (cell->flux > result->max_cell_flux) result->max_cell_flux = cell->flux;
        cell->active = cell->flux >= fuel->criticality;
        if (!cell->active) continue;
        ++result->n_active_cells;
        const int z = (int)(index % (size_t)s->size_z);
        const size_t yz = index / (size_t)s->size_z;
        const int y = (int)(yz % (size_t)s->size_y);
        const int x = (int)(yz / (size_t)s->size_y);
        for (int d = 0; d < 6; ++d) {
            OvFluxEdge *edge = &cell->edges[d];
            if (!edge->present) continue;
            const int tx = x + ov_directions[d][0] * (edge->n_moderators + 1);
            const int ty = y + ov_directions[d][1] * (edge->n_moderators + 1);
            const int tz = z + ov_directions[d][2] * (edge->n_moderators + 1);
            if (ov_in_bounds(s, tx, ty, tz)) {
                const size_t target_index = ov_index(s, tx, ty, tz);
                const int target_type = state[target_index];
                const OverhaulFuel *target_fuel = ov_cell_fuel_data(s, target_type);
                if (target_fuel && ctx->tiles[target_index].flux < target_fuel->criticality)
                    continue;
            }
            ++cell->heat_mult;
            cell->positional_efficiency += edge->efficiency;
            int cx = x, cy = y, cz = z;
            for (int j = 0; j <= edge->n_moderators; ++j) {
                cx += ov_directions[d][0];
                cy += ov_directions[d][1];
                cz += ov_directions[d][2];
                const int block = state[ov_index(s, cx, cy, cz)];
                if (block >= OV_MODERATOR_0 && block <= OV_MODERATOR_2) {
                    OvTile *mod = &ctx->tiles[ov_index(s, cx, cy, cz)];
                    if (!j) mod->active = 1;
                    mod->functional = 1;
                } else if (block == OV_SHIELD) {
                    if (edge->reflected || (d & 1))
                        ctx->tiles[ov_index(s, cx, cy, cz)].flux += edge->flux;
                } else if (block == OV_IRRADIATOR) {
                    ctx->tiles[ov_index(s, cx, cy, cz)].flux += edge->flux;
                } else if (block == OV_REFLECTOR_0 || block == OV_REFLECTOR_1) {
                    ctx->tiles[ov_index(s, cx, cy, cz)].active = 1;
                }
            }
        }
    }
}

static int ov_count_adjacent_cells(const Settings *s, const int *state,
        const OvContext *ctx, int x, int y, int z) {
    int result = 0;
    for (int d = 0; d < 6; ++d) {
        const int cx = x + ov_directions[d][0], cy = y + ov_directions[d][1];
        const int cz = z + ov_directions[d][2];
        if (ov_in_bounds(s, cx, cy, cz)) {
            const size_t index = ov_index(s, cx, cy, cz);
            result += ov_is_cell(state[index]) && ctx->tiles[index].active;
        }
    }
    return result;
}

static int ov_count_adjacent_casings(const Settings *s, int x, int y, int z) {
    int result = 0;
    for (int d = 0; d < 6; ++d)
        result += !ov_in_bounds(s, x + ov_directions[d][0],
            y + ov_directions[d][1], z + ov_directions[d][2]);
    return result;
}

static int ov_count_adjacent_type(const Settings *s, const int *state,
        const OvContext *ctx, int wanted, int x, int y, int z) {
    int result = 0;
    for (int d = 0; d < 6; ++d) {
        const int cx = x + ov_directions[d][0], cy = y + ov_directions[d][1];
        const int cz = z + ov_directions[d][2];
        if (!ov_in_bounds(s, cx, cy, cz)) continue;
        const size_t index = ov_index(s, cx, cy, cz);
        if (state[index] == wanted && ctx->tiles[index].active) ++result;
    }
    return result;
}

static int ov_count_adjacent_moderators(const Settings *s, const int *state,
        const OvContext *ctx, int x, int y, int z) {
    int result = 0;
    for (int d = 0; d < 6; ++d) {
        const int cx = x + ov_directions[d][0], cy = y + ov_directions[d][1];
        const int cz = z + ov_directions[d][2];
        if (!ov_in_bounds(s, cx, cy, cz)) continue;
        const int type = state[ov_index(s, cx, cy, cz)];
        if (type >= OV_MODERATOR_0 && type <= OV_MODERATOR_2 &&
            ctx->tiles[ov_index(s, cx, cy, cz)].active) ++result;
    }
    return result;
}

static int ov_count_adjacent_reflectors(const Settings *s, const int *state,
        const OvContext *ctx, int x, int y, int z) {
    return ov_count_adjacent_type(s, state, ctx, OV_REFLECTOR_0, x, y, z) +
        ov_count_adjacent_type(s, state, ctx, OV_REFLECTOR_1, x, y, z);
}

static int ov_count_adjacent_heat_sinks(const Settings *s, const int *state,
        const OvContext *ctx, int type, int x, int y, int z) {
    return ov_count_adjacent_type(s, state, ctx, type, x, y, z);
}

static int ov_count_axial_adjacent_heat_sinks(const Settings *s, const int *state,
        const OvContext *ctx, int type, int x, int y, int z) {
    int result = 0;
    for (int d = 0; d < 6; d += 2) {
        bool negative = false, positive = false;
        const int nx = x + ov_directions[d][0], ny = y + ov_directions[d][1];
        const int nz = z + ov_directions[d][2];
        const int px = x + ov_directions[d + 1][0], py = y + ov_directions[d + 1][1];
        const int pz = z + ov_directions[d + 1][2];
        if (ov_in_bounds(s, nx, ny, nz)) {
            const size_t i = ov_index(s, nx, ny, nz);
            negative = state[i] == type && ctx->tiles[i].active;
        }
        if (negative && ov_in_bounds(s, px, py, pz)) {
            const size_t i = ov_index(s, px, py, pz);
            positive = state[i] == type && ctx->tiles[i].active;
        }
        result += negative && positive;
    }
    return result;
}

static bool ov_has_axial_adjacent_reflectors(const Settings *s, const int *state,
        const OvContext *ctx, int x, int y, int z) {
    for (int d = 0; d < 6; d += 2) {
        bool negative = false, positive = false;
        const int nx = x + ov_directions[d][0], ny = y + ov_directions[d][1];
        const int nz = z + ov_directions[d][2];
        const int px = x + ov_directions[d + 1][0], py = y + ov_directions[d + 1][1];
        const int pz = z + ov_directions[d + 1][2];
        if (ov_in_bounds(s, nx, ny, nz)) {
            const size_t i = ov_index(s, nx, ny, nz);
            negative = (state[i] == OV_REFLECTOR_0 || state[i] == OV_REFLECTOR_1) && ctx->tiles[i].active;
        }
        if (negative && ov_in_bounds(s, px, py, pz)) {
            const size_t i = ov_index(s, px, py, pz);
            positive = (state[i] == OV_REFLECTOR_0 || state[i] == OV_REFLECTOR_1) && ctx->tiles[i].active;
        }
        if (negative && positive) return true;
    }
    return false;
}

static void ov_compute_heat_sink_activation(const Settings *s, const int *state,
        OvContext *ctx, size_t index) {
    const int type = state[index];
    const int z = (int)(index % (size_t)s->size_z);
    const size_t yz = index / (size_t)s->size_z;
    const int y = (int)(yz % (size_t)s->size_y);
    const int x = (int)(yz / (size_t)s->size_y);
    switch (type) {
        case OV_WATER:
            ctx->tiles[index].active = ov_count_adjacent_cells(s, state, ctx, x, y, z) != 0;
            break;
        case OV_IRON:
            ctx->tiles[index].active = ov_count_adjacent_moderators(s, state, ctx, x, y, z) != 0;
            break;
        case OV_REDSTONE:
            ctx->tiles[index].active = ov_count_adjacent_cells(s, state, ctx, x, y, z) &&
                ov_count_adjacent_moderators(s, state, ctx, x, y, z);
            break;
        case OV_QUARTZ:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_REDSTONE, x, y, z) != 0;
            break;
        case OV_OBSIDIAN:
            ctx->tiles[index].active = ov_count_axial_adjacent_heat_sinks(s, state, ctx, OV_GLOWSTONE, x, y, z) != 0;
            break;
        case OV_NETHER_BRICK:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_OBSIDIAN, x, y, z) != 0;
            break;
        case OV_GLOWSTONE:
            ctx->tiles[index].active = ov_count_adjacent_moderators(s, state, ctx, x, y, z) >= 2;
            break;
        case OV_LAPIS:
            ctx->tiles[index].active = ov_count_adjacent_cells(s, state, ctx, x, y, z) &&
                ov_count_adjacent_casings(s, x, y, z);
            break;
        case OV_GOLD:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_IRON, x, y, z) == 2;
            break;
        case OV_PRISMARINE:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_WATER, x, y, z) >= 2;
            break;
        case OV_SEA_LANTERN:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_WATER, x, y, z) == 1 &&
                ov_count_adjacent_heat_sinks(s, state, ctx, OV_LEAD, x, y, z) >= 2;
            break;
        case OV_END_STONE:
            ctx->tiles[index].active = ov_count_adjacent_reflectors(s, state, ctx, x, y, z) != 0;
            break;
        case OV_PURPUR:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_IRON, x, y, z) &&
                ov_count_adjacent_reflectors(s, state, ctx, x, y, z);
            break;
        case OV_DIAMOND:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_GOLD, x, y, z) &&
                ov_count_adjacent_cells(s, state, ctx, x, y, z);
            break;
        case OV_EMERALD:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_PRISMARINE, x, y, z) &&
                ov_count_adjacent_moderators(s, state, ctx, x, y, z);
            break;
        case OV_COPPER:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_WATER, x, y, z) != 0;
            break;
        case OV_TIN:
            ctx->tiles[index].active = ov_count_axial_adjacent_heat_sinks(s, state, ctx, OV_LAPIS, x, y, z) != 0;
            break;
        case OV_LEAD:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_IRON, x, y, z) != 0;
            break;
        case OV_BORON:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_QUARTZ, x, y, z) == 1 &&
                ov_count_adjacent_casings(s, x, y, z);
            break;
        case OV_LITHIUM:
            ctx->tiles[index].active = ov_count_axial_adjacent_heat_sinks(s, state, ctx, OV_LEAD, x, y, z) == 1 &&
                ov_count_adjacent_casings(s, x, y, z);
            break;
        case OV_MAGNESIUM:
            ctx->tiles[index].active = ov_count_adjacent_moderators(s, state, ctx, x, y, z) == 1 &&
                ov_count_adjacent_casings(s, x, y, z);
            break;
        case OV_MANGANESE:
            ctx->tiles[index].active = ov_count_adjacent_cells(s, state, ctx, x, y, z) >= 2;
            break;
        case OV_ALUMINUM:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_QUARTZ, x, y, z) &&
                ov_count_adjacent_heat_sinks(s, state, ctx, OV_LAPIS, x, y, z);
            break;
        case OV_SILVER:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_GLOWSTONE, x, y, z) >= 2 &&
                ov_count_adjacent_heat_sinks(s, state, ctx, OV_TIN, x, y, z);
            break;
        case OV_FLUORITE:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_GOLD, x, y, z) &&
                ov_count_adjacent_heat_sinks(s, state, ctx, OV_PRISMARINE, x, y, z);
            break;
        case OV_VILLIAUMITE:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_END_STONE, x, y, z) &&
                ov_count_adjacent_heat_sinks(s, state, ctx, OV_REDSTONE, x, y, z);
            break;
        case OV_COBALT:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_COPPER, x, y, z) &&
                ov_count_adjacent_heat_sinks(s, state, ctx, OV_END_STONE, x, y, z);
            break;
        case OV_ARSENIC:
            ctx->tiles[index].active = ov_has_axial_adjacent_reflectors(s, state, ctx, x, y, z);
            break;
        case OV_NIOBIUM:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_COPPER, x, y, z) >= 2 &&
                ov_count_adjacent_heat_sinks(s, state, ctx, OV_PURPUR, x, y, z);
            break;
        case OV_HELIUM:
            ctx->tiles[index].active = ov_count_adjacent_heat_sinks(s, state, ctx, OV_REDSTONE, x, y, z) == 2;
            break;
        case OV_ENDERIUM:
            ctx->tiles[index].active = ov_count_adjacent_moderators(s, state, ctx, x, y, z) >= 3;
            break;
        case OV_CHROMIUM:
            ctx->tiles[index].active = ov_count_adjacent_cells(s, state, ctx, x, y, z) >= 3;
            break;
        default:
            break;
    }
}

static bool ov_cluster_tile_valid(const int *state, const OvContext *ctx,
        size_t index, bool shield_on) {
    const int type = state[index];
    const OvTile *tile = &ctx->tiles[index];
    if (ov_is_cell(type)) return tile->active && tile->cluster < 0;
    if (type == OV_SHIELD) return !shield_on && tile->flux && tile->cluster < 0;
    if (type < OV_MODERATOR_0) return tile->active && tile->cluster < 0;
    if (type == OV_IRRADIATOR) return tile->flux && tile->cluster < 0;
    if (type == OV_CONDUCTOR) return tile->cluster < 0;
    return false;
}

static int ov_add_cluster(const Settings *s, const int *state, OvContext *ctx,
        size_t root) {
    if (!ov_cluster_tile_valid(state, ctx, root, ctx->shield_on)) return 0;
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    if (ctx->cluster_count >= volume) return -1;
    const size_t id = ctx->cluster_count++;
    size_t stack_count = 0U;
    ctx->stack[stack_count++] = root;
    ctx->tiles[root].cluster = (int)id;
    OvCluster *cluster = &ctx->clusters[id];
    while (stack_count) {
        const size_t index = ctx->stack[--stack_count];
        const int z = (int)(index % (size_t)s->size_z);
        const size_t yz = index / (size_t)s->size_z;
        const int y = (int)(yz % (size_t)s->size_y);
        const int x = (int)(yz / (size_t)s->size_y);
        for (int d = 0; d < 6; ++d) {
            const int cx = x + ov_directions[d][0];
            const int cy = y + ov_directions[d][1];
            const int cz = z + ov_directions[d][2];
            if (!ov_in_bounds(s, cx, cy, cz)) {
                cluster->has_casing_connection = 1;
                continue;
            }
            const size_t next = ov_index(s, cx, cy, cz);
            if (!ov_cluster_tile_valid(state, ctx, next, ctx->shield_on)) continue;
            ctx->tiles[next].cluster = (int)id;
            if (stack_count < volume)
                ctx->stack[stack_count++] = next;
        }
    }
    return 1;
}

static void ov_compute_cluster_stats(const Settings *s, const int *state,
        OvContext *ctx, OvCluster *cluster, size_t id) {
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    for (size_t index = 0U; index < volume; ++index) {
        OvTile *tile = &ctx->tiles[index];
        if (tile->cluster != (int)id) continue;
        const int type = state[index];
        if (type < OV_AIR) {
            cluster->cooling += ov_cooling_rates[type];
        } else if (ov_is_cell(type)) {
            const OverhaulFuel *fuel = ov_cell_fuel_data(s, type);
            if (!fuel) continue;
            const double exponent = fmax(-700.0, fmin(700.0,
                2.0 * ((double)tile->flux - 2.0 * (double)fuel->criticality)));
            tile->flux_efficiency = 1.0 / (1.0 + exp(exponent));
            tile->efficiency = tile->positional_efficiency * fuel->efficiency * tile->flux_efficiency;
            const int source = tile->neutron_source;
            if (source > 0 && source <= FISSION_OVERHAUL_SOURCE_TYPES)
                tile->efficiency *= ov_source_efficiencies[source - 1];
            cluster->raw_efficiency += tile->efficiency;
            cluster->raw_output += tile->efficiency * (double)fuel->heat;
            cluster->heat += tile->heat_mult * fuel->heat;
        } else if (type == OV_SHIELD) {
            cluster->heat += tile->flux * OV_SHIELD_HEAT_PER_FLUX;
        }
    }
    cluster->net_heat = cluster->heat - cluster->cooling;
    const double cooling_penalty = cluster->cooling > 0
        ? fmin(1.0, (double)(cluster->heat + OV_COOLING_LENIENCY) / (double)cluster->cooling)
        : 1.0;
    cluster->output = cluster->raw_output * cooling_penalty;
    cluster->efficiency = cluster->raw_efficiency * cooling_penalty;
}

static void ov_compute_sparsity(const Settings *s, const int *state,
        OvContext *ctx, Evaluation *result) {
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    result->n_functional_blocks = 0;
    for (size_t i = 0U; i < volume; ++i) {
        const OvTile *tile = &ctx->tiles[i];
        const int type = state[i];
        if (ov_is_cell(type)) result->n_functional_blocks += tile->active;
        else if (type >= OV_MODERATOR_0 && type <= OV_MODERATOR_2) result->n_functional_blocks += tile->functional;
        else if (type == OV_REFLECTOR_0 || type == OV_REFLECTOR_1) result->n_functional_blocks += tile->active;
        else if (type == OV_SHIELD || type == OV_IRRADIATOR) result->n_functional_blocks += tile->flux != 0;
        else if (type < OV_AIR) result->n_functional_blocks += tile->active;
    }
    result->density = (double)result->n_functional_blocks / (double)volume;
    if (result->density >= OV_SPARSITY_THRESHOLD) result->sparsity_penalty = 1.0;
    else result->sparsity_penalty = OV_MAX_SPARSITY_PENALTY +
        (1.0 - OV_MAX_SPARSITY_PENALTY) *
        sin(result->density * acos(-1.0) / (2.0 * OV_SPARSITY_THRESHOLD));
}

static void ov_compute_stats(OvContext *ctx, Evaluation *result) {
    result->total_positive_net_heat = 0;
    result->raw_efficiency = 0.0;
    result->raw_output = 0.0;
    result->heat = 0.0;
    result->cooling = 0.0;
    for (size_t i = 0U; i < ctx->cluster_count; ++i) {
        const OvCluster *cluster = &ctx->clusters[i];
        result->heat += (double)cluster->heat;
        result->cooling += (double)cluster->cooling;
        if (cluster->has_casing_connection) {
            result->total_positive_net_heat += cluster->net_heat > 0 ? cluster->net_heat : 0;
            result->raw_efficiency += cluster->efficiency;
            result->raw_output += cluster->output;
        } else {
            result->total_positive_net_heat += cluster->heat;
        }
    }
    if (result->n_active_cells)
        result->raw_efficiency /= (double)result->n_active_cells;
    result->efficiency = result->raw_efficiency * result->sparsity_penalty;
    result->power = result->raw_output * result->sparsity_penalty;
    result->avg_power = result->power;
    result->avg_breed = (double)result->n_active_cells;
    result->avg_mult = result->power;
    result->power_mult = result->power;
    result->heat_mult = result->heat;
    result->breed = result->n_active_cells;
    result->net_heat = (double)result->total_positive_net_heat;
    result->duty_cycle = result->raw_output > 0.0
        ? result->power / result->raw_output : 0.0;
    result->irradiator_flux = 0;
    for (size_t i = 0U; i < ctx->irradiator_count; ++i)
        result->irradiator_flux += ctx->tiles[ctx->irradiators[i]].flux;
    result->total_raw_flux = ctx->total_raw_flux;
}

static int ov_run_once(const Settings *s, const int *state, OvContext *ctx,
        Evaluation *result, bool shield_on) {
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    memset(ctx->tiles, 0, volume * sizeof(*ctx->tiles));
    memset(ctx->clusters, 0, volume * sizeof(*ctx->clusters));
    ctx->cell_count = ctx->tier1_count = ctx->tier2_count = ctx->tier3_count = 0U;
    ctx->shield_count = ctx->irradiator_count = ctx->conductor_count = 0U;
    ctx->flux_root_count = ctx->cluster_count = 0U;
    ctx->total_raw_flux = 0;
    ctx->shield_on = shield_on;
    memset(result, 0, sizeof(*result));
    result->sparsity_penalty = 1.0;

    for (size_t i = 0U; i < volume; ++i) {
        const int type = state[i];
        OvTile *tile = &ctx->tiles[i];
        tile->cluster = -1;
        if (type < 0 || type > OV_AIR + FISSION_MAX_OVERHAUL_CELL_TYPES) return -1;
        if (type < OV_MODERATOR_0) {
            size_t *count = nullptr;
            switch (type) {
                case OV_WATER: case OV_IRON: case OV_REDSTONE: case OV_GLOWSTONE:
                case OV_LAPIS: case OV_END_STONE: case OV_MAGNESIUM: case OV_MANGANESE:
                case OV_ARSENIC: case OV_ENDERIUM: case OV_CHROMIUM:
                    count = &ctx->tier1_count; break;
                case OV_QUARTZ: case OV_OBSIDIAN: case OV_GOLD: case OV_PRISMARINE:
                case OV_PURPUR: case OV_COPPER: case OV_TIN: case OV_LEAD:
                case OV_VILLIAUMITE: case OV_HELIUM:
                    count = &ctx->tier2_count; break;
                default:
                    count = &ctx->tier3_count; break;
            }
            if (type >= 0 && type < OV_AIR) {
                if (count == &ctx->tier1_count) (void)ov_add_index(ctx->tier1, count, volume, i);
                else if (count == &ctx->tier2_count) (void)ov_add_index(ctx->tier2, count, volume, i);
                else (void)ov_add_index(ctx->tier3, count, volume, i);
            }
        } else if (type < OV_REFLECTOR_0) {

        } else if (type < OV_SHIELD) {

        } else if (type == OV_SHIELD) {
            (void)ov_add_index(ctx->shields, &ctx->shield_count, volume, i);
        } else if (type == OV_IRRADIATOR) {
            (void)ov_add_index(ctx->irradiators, &ctx->irradiator_count, volume, i);
        } else if (type == OV_CONDUCTOR) {
            (void)ov_add_index(ctx->conductors, &ctx->conductor_count, volume, i);
        } else if (type > OV_AIR) {
            if (!ov_valid_cell_id(s, type)) return -1;
            (void)ov_add_index(ctx->cells, &ctx->cell_count, volume, i);
            tile->neutron_source = ov_cell_source(type);
        } else if (type != OV_AIR) return -1;
    }

    for (size_t i = 0U; i < ctx->cell_count; ++i) {
        const size_t index = ctx->cells[i];
        ov_check_neutron_source(s, state, ctx, index);
        ov_compute_flux_edges(s, state, ctx, index);
    }
    ov_propagate_flux(s, state, ctx);
    ov_compute_flux_activation(s, state, ctx, result);
    for (size_t i = 0U; i < ctx->tier1_count; ++i)
        ov_compute_heat_sink_activation(s, state, ctx, ctx->tier1[i]);
    for (size_t i = 0U; i < ctx->tier2_count; ++i)
        ov_compute_heat_sink_activation(s, state, ctx, ctx->tier2[i]);
    for (size_t i = 0U; i < ctx->tier3_count; ++i)
        ov_compute_heat_sink_activation(s, state, ctx, ctx->tier3[i]);

    for (size_t i = 0U; i < ctx->cell_count; ++i)
        if (ov_add_cluster(s, state, ctx, ctx->cells[i]) < 0) return -1;
    if (!shield_on) {
        for (size_t i = 0U; i < ctx->shield_count; ++i)
            if (ov_add_cluster(s, state, ctx, ctx->shields[i]) < 0) return -1;
    }
    for (size_t i = 0U; i < ctx->irradiator_count; ++i)
        if (ov_add_cluster(s, state, ctx, ctx->irradiators[i]) < 0) return -1;

    for (size_t i = 0U; i < ctx->cluster_count; ++i)
        ov_compute_cluster_stats(s, state, ctx, &ctx->clusters[i], i);
    ov_compute_sparsity(s, state, ctx, result);
    ov_compute_stats(ctx, result);
    return 0;
}

int overhaul_evaluate(Evaluator *e, const int *state, Evaluation *result) {
    if (!e || !state || !result || !e->settings) return -1;
    if (!e->overhaul && ov_context_init(e)) return -1;
    OvContext *ctx = e->overhaul;
    for (size_t i = 0U; i < e->volume; ++i) {
        const int tile = state[i];
        if (tile < 0 || tile >= OV_CELL_BASE + 4 * e->settings->overhaul_fuel_count) return -1;
    }
    if (ov_run_once(e->settings, state, ctx, result, false)) return -1;
    if (e->settings->overhaul_controllable) {
        Evaluation shield_result;
        if (ov_run_once(e->settings, state, ctx, &shield_result, true)) return -1;
        result->active_cells_with_shield = shield_result.n_active_cells;
        if (ov_run_once(e->settings, state, ctx, result, false)) return -1;
        result->active_cells_with_shield = shield_result.n_active_cells;
    }
    return 0;
}
