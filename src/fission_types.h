#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Stable tile IDs shared by configuration, evaluation, and presentation. */
enum {
    TILE_WATER = 0,
    TILE_REDSTONE,
    TILE_QUARTZ,
    TILE_GOLD,
    TILE_GLOWSTONE,
    TILE_LAPIS,
    TILE_DIAMOND,
    TILE_HELIUM,
    TILE_ENDERIUM,
    TILE_CRYOTHEUM,
    TILE_IRON,
    TILE_EMERALD,
    TILE_COPPER,
    TILE_TIN,
    TILE_MAGNESIUM,
    TILE_ACTIVE_BASE = 15,
    TILE_CELL = 30,
    TILE_MODERATOR = 31,
    TILE_AIR = 32,
    TILE_COUNT = TILE_AIR
};

enum {
    OV_WATER = 0,
    OV_IRON,
    OV_REDSTONE,
    OV_QUARTZ,
    OV_OBSIDIAN,
    OV_NETHER_BRICK,
    OV_GLOWSTONE,
    OV_LAPIS,
    OV_GOLD,
    OV_PRISMARINE,
    OV_SEA_LANTERN,
    OV_END_STONE,
    OV_PURPUR,
    OV_DIAMOND,
    OV_EMERALD,
    OV_COPPER,
    OV_TIN,
    OV_LEAD,
    OV_BORON,
    OV_LITHIUM,
    OV_MAGNESIUM,
    OV_MANGANESE,
    OV_ALUMINUM,
    OV_SILVER,
    OV_FLUORITE,
    OV_VILLIAUMITE,
    OV_COBALT,
    OV_ARSENIC,
    OV_NIOBIUM,
    OV_HELIUM,
    OV_ENDERIUM,
    OV_CHROMIUM,
    OV_MODERATOR_0,
    OV_MODERATOR_1,
    OV_MODERATOR_2,
    OV_REFLECTOR_0,
    OV_REFLECTOR_1,
    OV_SHIELD,
    OV_IRRADIATOR,
    OV_CONDUCTOR,
    OV_AIR,
    OV_CELL_BASE
};

enum {
    FISSION_MAX_OVERHAUL_FUELS = 16,
    FISSION_MAX_OVERHAUL_CELL_TYPES = FISSION_MAX_OVERHAUL_FUELS * 4,
    TILE_STORAGE_COUNT = OV_CELL_BASE + FISSION_MAX_OVERHAUL_CELL_TYPES,
    FISSION_OVERHAUL_SOURCE_TYPES = 3,
    FISSION_ACTIVE_COOLER_TYPES = TILE_CELL - TILE_ACTIVE_BASE
};

typedef enum : int32_t {
    ALGORITHM_PRE_OVERHAUL = 0,
    ALGORITHM_OVERHAUL = 1
} Algorithm;

typedef enum : int32_t {
    GOAL_POWER = 0,
    GOAL_BREEDER = 1,
    GOAL_EFFICIENCY = 2,
    GOAL_IRRADIATION = 3
} Goal;

typedef enum : int32_t {
    HEURISTIC_MLP = 0,
    HEURISTIC_SA = 1,
    HEURISTIC_MGA = 2,
    HEURISTIC_TABU = 3
} Heuristic;

static_assert(sizeof(Algorithm) == sizeof(int32_t));
static_assert(sizeof(Goal) == sizeof(int32_t));
static_assert(sizeof(Heuristic) == sizeof(int32_t));

enum {
    FISSION_NEUTRON_REACH = 4,
    FISSION_N_POOL = 1'000'000,
    FISSION_N_MINIBATCH = 64,
    FISSION_N_EPOCH = 2,
    FISSION_N_CHILDREN = 4,
    FISSION_LOSS_HISTORY = 256,
    FISSION_MGA_POPULATION = 12,
    FISSION_SA_OPERATORS = 6,
    FISSION_SA_MAX_CALIBRATION_SAMPLES = 256,
    FISSION_SA_MIN_ACCEPTANCE_WINDOW = 16,
    FISSION_SA_MAX_ACCEPTANCE_WINDOW = 4096,
    FISSION_TABU_MAX_CANDIDATES = 64,
    FISSION_NET_SPATIAL_FEATURES = 12
};


typedef struct {
    int x;
    int y;
    int z;
} Coord;

typedef struct {
    double efficiency;
    int limit;
    int criticality;
    int heat;
    bool self_priming;
} OverhaulFuel;

typedef struct {
    int size_x;
    int size_y;
    int size_z;
    double fuel_base_power;
    double fuel_base_heat;
    Algorithm algorithm;
    int limit[TILE_STORAGE_COUNT];
    OverhaulFuel overhaul_fuels[FISSION_MAX_OVERHAUL_FUELS];
    int overhaul_fuel_count;
    int overhaul_source_limit[FISSION_OVERHAUL_SOURCE_TYPES];
    bool overhaul_controllable;
    double cooling_rates[TILE_CELL];
    bool ensure_active_cooler_accessible;
    bool ensure_heat_neutral;
    Goal goal;
    bool sym_x;
    bool sym_y;
    bool sym_z;
    bool use_neural_net;
    double init_min_occupancy;
    double init_max_occupancy;
    double init_cooler_weight;
    double init_cell_weight;
    double init_moderator_weight;
    double mga_novelty_weight;
    double sa_target_acceptance;
    int sa_calibration_samples;
    int sa_acceptance_window;
    int tabu_candidates;
    int tabu_min_tenure;
    int tabu_max_tenure;
} Settings;

typedef struct {
    Coord *invalid_tiles;
    size_t invalid_count;
    size_t invalid_capacity;
    double power_mult;
    double heat_mult;
    double cooling;
    int breed;
    double heat;
    double net_heat;
    double duty_cycle;
    double avg_mult;
    double power;
    double avg_power;
    double avg_breed;
    double efficiency;
    double raw_output;
    double raw_efficiency;
    double density;
    double sparsity_penalty;
    int n_functional_blocks;
    int total_positive_net_heat;
    int irradiator_flux;
    int n_active_cells;
    int active_cells_with_shield;
    int total_raw_flux;
    int max_cell_flux;
} Evaluation;

typedef struct {
    int *state;
    int limit[TILE_STORAGE_COUNT];
    int fuel_limit[FISSION_MAX_OVERHAUL_FUELS];
    int source_limit[FISSION_OVERHAUL_SOURCE_TYPES];
    Evaluation value;
} Sample;

typedef struct {
    uint64_t state;
    uint64_t inc;
} Pcg32;

typedef struct {
    uint64_t dequeued_cells;
    uint64_t neighbor_slots_tested;
    uint64_t boundary_skips;
    uint64_t visited_skips;
    uint64_t incompatible_tile_skips;
    uint64_t accepted_nodes;
    uint64_t seeds_by_type[FISSION_ACTIVE_COOLER_TYPES];
} CoolerAccessibilityStats;
