#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

enum {
    TILE_WATER = 0, TILE_REDSTONE, TILE_QUARTZ, TILE_GOLD, TILE_GLOWSTONE,
    TILE_LAPIS, TILE_DIAMOND, TILE_HELIUM, TILE_ENDERIUM, TILE_CRYOTHEUM,
    TILE_IRON, TILE_EMERALD, TILE_COPPER, TILE_TIN, TILE_MAGNESIUM,
    TILE_ACTIVE_BASE = 15,
    TILE_CELL = 30,
    TILE_MODERATOR = 31,
    TILE_AIR = 32,
    TILE_COUNT = TILE_AIR
};

enum {
    OV_WATER, OV_IRON, OV_REDSTONE, OV_QUARTZ, OV_OBSIDIAN, OV_NETHER_BRICK,
    OV_GLOWSTONE, OV_LAPIS, OV_GOLD, OV_PRISMARINE, OV_SEA_LANTERN,
    OV_END_STONE, OV_PURPUR, OV_DIAMOND, OV_EMERALD, OV_COPPER,
    OV_TIN, OV_LEAD, OV_BORON, OV_LITHIUM, OV_MAGNESIUM, OV_MANGANESE,
    OV_ALUMINUM, OV_SILVER, OV_FLUORITE, OV_VILLIAUMITE, OV_COBALT,
    OV_ARSENIC, OV_NIOBIUM, OV_HELIUM, OV_ENDERIUM, OV_CHROMIUM,
    OV_MODERATOR_0, OV_MODERATOR_1, OV_MODERATOR_2,
    OV_REFLECTOR_0, OV_REFLECTOR_1,
    OV_SHIELD, OV_IRRADIATOR, OV_CONDUCTOR, OV_AIR, OV_CELL_BASE
};

#define FISSION_MAX_OVERHAUL_FUELS 16
#define FISSION_MAX_OVERHAUL_CELL_TYPES (FISSION_MAX_OVERHAUL_FUELS * 4)
#define TILE_STORAGE_COUNT (OV_CELL_BASE + FISSION_MAX_OVERHAUL_CELL_TYPES)
#define FISSION_OVERHAUL_SOURCE_TYPES 3

typedef enum {
    ALGORITHM_PRE_OVERHAUL = 0,
    ALGORITHM_OVERHAUL = 1
} Algorithm;

typedef enum {
    HEURISTIC_MLP = 0,
    HEURISTIC_SA = 1,
    HEURISTIC_MGA = 2,
    HEURISTIC_TABU = 3
} Heuristic;

enum {
    GOAL_POWER = 0,
    GOAL_BREEDER = 1,
    GOAL_EFFICIENCY = 2,
    GOAL_IRRADIATION = 3
};

#define FISSION_NEUTRON_REACH 4
#define FISSION_MOD_POWER 1.0
#define FISSION_MOD_HEAT 2.0
#define FISSION_N_MINIBATCH 64
#define FISSION_N_EPOCH 2
#define FISSION_N_POOL 1000000U
#define FISSION_N_CHILDREN 4
#define FISSION_LOSS_HISTORY 256
#define FISSION_MGA_POPULATION 12U
#define FISSION_SA_OPERATORS 6U
#define FISSION_SA_MAX_CALIBRATION_SAMPLES 256
#define FISSION_SA_MIN_ACCEPTANCE_WINDOW 16
#define FISSION_SA_MAX_ACCEPTANCE_WINDOW 4096
#define FISSION_TABU_MAX_CANDIDATES 64
#define FISSION_NET_SPATIAL_FEATURES 12

typedef struct {
    int x, y, z;
} Coord;

typedef struct {
    double efficiency;
    int limit;
    int criticality;
    int heat;
    bool self_priming;
} OverhaulFuel;

typedef struct {
    int size_x, size_y, size_z;
    double fuel_base_power, fuel_base_heat;
    Algorithm algorithm;
    int limit[TILE_STORAGE_COUNT];
    OverhaulFuel overhaul_fuels[FISSION_MAX_OVERHAUL_FUELS];
    int overhaul_fuel_count;
    int overhaul_source_limit[FISSION_OVERHAUL_SOURCE_TYPES];
    bool overhaul_controllable;
    double cooling_rates[TILE_CELL];
    bool ensure_active_cooler_accessible;
    bool ensure_heat_neutral;
    int goal;
    bool sym_x, sym_y, sym_z;
    bool use_neural_net;
    double init_min_occupancy, init_max_occupancy;
    double init_cooler_weight, init_cell_weight, init_moderator_weight;
    double mga_novelty_weight;
    double sa_target_acceptance;
    int sa_calibration_samples, sa_acceptance_window;
    int tabu_candidates, tabu_min_tenure, tabu_max_tenure;
} Settings;

typedef struct {
    Coord *invalid_tiles;
    size_t invalid_count;
    size_t invalid_capacity;
    double power_mult, heat_mult, cooling;
    int breed;
    double heat, net_heat, duty_cycle, avg_mult, power, avg_power, avg_breed, efficiency;
    double raw_output, raw_efficiency, density, sparsity_penalty;
    int n_functional_blocks, total_positive_net_heat, irradiator_flux;
    int n_active_cells, active_cells_with_shield, total_raw_flux, max_cell_flux;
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

struct GpuBackend;

typedef struct {
    int *states;
    int *accessible;
    int *invalid_flags;
    double *metrics;
    size_t total_capacity;
    size_t batch_capacity;
} GpuHostBuffers;

enum { FISSION_ACTIVE_COOLER_TYPES = TILE_CELL - TILE_ACTIVE_BASE };

typedef struct {
    uint64_t dequeued_cells;
    uint64_t neighbor_slots_tested;
    uint64_t boundary_skips;
    uint64_t visited_skips;
    uint64_t incompatible_tile_skips;
    uint64_t accepted_nodes;
    uint64_t seeds_by_type[FISSION_ACTIVE_COOLER_TYPES];
} CoolerAccessibilityStats;

typedef struct {
    int size_x, size_y, size_z;
    size_t volume;
    struct GpuBackend *gpu;
    GpuHostBuffers gpu_host;
    int *mults;
    int *rules;
    unsigned char *is_active;
    unsigned char *is_moderator_in_line;
    unsigned char *visited;
    unsigned char *is_accessible;
    uint8_t *tiles;
    size_t *boundary;
    size_t boundary_count;
    size_t *stack;
    uint8_t *neighbor_masks;
    bool accessibility_profile_enabled;
    CoolerAccessibilityStats accessibility_stats;
    const int *state;
    const Settings *settings;
    void *overhaul;
} Evaluator;

typedef struct Net Net;

typedef struct {
    const Settings *settings;
    Evaluator evaluator;
    Coord *allowed_coords;
    size_t allowed_count;
    int n_episode, n_stage, n_iteration;
    int n_converge, max_converge;
    double infeasibility_penalty;
    double parent_fitness;
    Sample parent, best;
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
    double sa_temperature;
    double sa_initial_temperature;
    uint64_t sa_stagnation;
    uint64_t sa_window_steps;
    uint64_t sa_window_accepted;
    double sa_operator_weights[FISSION_SA_OPERATORS];
} Opt;

void pcg32_seed(Pcg32 *rng, uint64_t seed, uint64_t sequence);
uint32_t pcg32_next(Pcg32 *rng);
uint32_t pcg32_bounded(Pcg32 *rng, uint32_t bound);
double pcg32_unit(Pcg32 *rng);

void settings_defaults(Settings *settings);
int settings_set_algorithm(Settings *settings, const char *algorithm, char *error, size_t error_size);
int settings_overhaul_tile_end(const Settings *settings);
int settings_tile_air(const Settings *settings);
int settings_validate(const Settings *settings, char *error, size_t error_size);

size_t state_index(const Settings *settings, int x, int y, int z);
void evaluation_init(Evaluation *evaluation);
void evaluation_destroy(Evaluation *evaluation);
int evaluator_init(Evaluator *evaluator, const Settings *settings);
void evaluator_destroy(Evaluator *evaluator);
int evaluator_run(Evaluator *evaluator, const int *state, Evaluation *result);
int evaluator_run_batch(Evaluator *evaluator, const int *const *states,
    Evaluation *const *results, size_t count);
int evaluator_gpu_init(Evaluator *evaluator, char *error, size_t error_size);
void evaluator_gpu_destroy(Evaluator *evaluator);
bool evaluator_gpu_enabled(const Evaluator *evaluator);
int evaluator_gpu_run_batch(Evaluator *evaluator, const int *states,
    const int *accessible, size_t count, double *metrics, int *invalid_flags,
    char *error, size_t error_size);

int sample_init(Sample *sample, const Settings *settings);
void sample_destroy(Sample *sample);
int sample_copy(Sample *dst, const Sample *src, const Settings *settings);

int opt_init(Opt *opt, const Settings *settings, uint64_t seed);
int opt_init_heuristic(Opt *opt, const Settings *settings, uint64_t seed, Heuristic heuristic);
int opt_init_heuristic_with_gpu(Opt *opt, const Settings *settings,
    uint64_t seed, Heuristic heuristic, bool use_gpu,
    char *gpu_error, size_t gpu_error_size);
const char *heuristic_name(Heuristic heuristic);
void opt_destroy(Opt *opt);
int opt_step(Opt *opt, double *loss_out);
const char *tile_name(int tile);
const char *overhaul_tile_name(int tile);
const char *overhaul_tile_code(int tile);
const char *overhaul_tile_display_name(int tile);
const unsigned char *overhaul_tile_rgb(int tile);
const char *algorithm_name(Algorithm algorithm);
int overhaul_evaluate(Evaluator *evaluator, const int *state, Evaluation *result);
void overhaul_destroy(Evaluator *evaluator);

int net_create(Net **out, int n_features, Pcg32 *rng);
int net_configure_map(Net *net, const Settings *settings);
void net_destroy(Net *net);
int net_infer(Net *net, const Sample *sample, const Settings *settings, double *prediction);
int net_train(Net *net, Pcg32 *rng, double *loss_out);
int net_append_trajectory(Net *net, const Sample *sample, const Settings *settings);
void net_new_trajectory(Net *net);
int net_finish_trajectory(Net *net, double target);
size_t net_trajectory_length(const Net *net);
size_t net_feature_count(const Net *net);
int net_save(FILE *stream, const Net *net);
int net_load(FILE *stream, Net **out, int n_features);

int load_ini_file(const char *path, Settings *settings, char *error, size_t error_size);
int load_ini_file_for_algorithm(const char *path, Settings *settings,
    bool algorithm_override_set, Algorithm algorithm_override,
    char *error, size_t error_size);
int settings_set_fuel_type(Settings *settings, const char *fuel_type, char *error, size_t error_size);
int settings_set_cooling_preset(Settings *settings, const char *preset, char *error, size_t error_size);
size_t fuel_preset_count(void);
const char *fuel_preset_at(size_t index, double *power, double *heat);
size_t cooling_preset_count(void);
const char *cooling_preset_at(size_t index, const double **rates);
void print_fuel_types(FILE *stream);
void print_fuel_types_for_algorithm(FILE *stream, Algorithm algorithm);
void print_all_fuel_types(FILE *stream);
void print_cooling_presets(FILE *stream);
void print_ini_template(FILE *stream);
void print_ini_template_for_algorithm(FILE *stream, Algorithm algorithm);
int checkpoint_save(const char *path, const Opt *opt, const Settings *settings, char *error, size_t error_size);
int checkpoint_load(const char *path, Opt *opt, Settings *settings, char *error, size_t error_size);