#include "checkpoint.h"
#include "config.h"
#include "optimizer.h"
#include "tile.h"
#include "platform.h"
#include "runtime.h"
#include "ui.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <poll.h>
#include <unistd.h>
#endif

#define DEFAULT_STATE_PATH "fissionopt.state"
#define DEFAULT_SEED UINT64_C(5489)

typedef struct {
    const char *ini_path;
    const char *continue_path;
    const char *state_path;
    const char *fuel_type;
    const char *cooling_preset;
    Heuristic heuristic;
    Algorithm algorithm;
    bool algorithm_set;
    bool heuristic_set;
    bool fuel_type_set;
    bool cooling_preset_set;
    bool state_explicit;
    bool timeout_set;
    bool oom_set;
    bool seed_set;
    bool gpu_set;
    uint64_t seed;
    double timeout_seconds;
    double oom_mib;
    bool ini_template;
    bool ui;
} CliOptions;

static volatile sig_atomic_t stop_signal = 0;
static bool preview_use_color = false;
static char cli_command_buffer[64];
static size_t cli_command_length = 0U;
static bool cli_command_input_closed = false;

static void signal_handler(int signo) {
    stop_signal = signo;
}

static bool cli_poll_command(char *command, size_t command_size) {
    if (!command || command_size == 0U || cli_command_input_closed) return false;
    int ch = -1;
#ifdef _WIN32
    if (!_kbhit()) return false;
    ch = _getch();
    if (ch != '\r' && ch != '\n' && ch != '\b' && ch != 0 && ch != 0xe0) {
        (void)fputc(ch, stdout);
        (void)fflush(stdout);
    }
#else
    struct pollfd input = {.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
    if (poll(&input, 1U, 0) <= 0) return false;
    if (!(input.revents & (POLLIN | POLLHUP))) return false;
    unsigned char byte = 0U;
    const ssize_t count = read(STDIN_FILENO, &byte, 1U);
    if (count <= 0) {
        if (count == 0) cli_command_input_closed = true;
        return false;
    }
    ch = (int)byte;
#endif
    if (ch == '\r' || ch == '\n') {
#ifdef _WIN32
        (void)fputc('\n', stdout);
        (void)fflush(stdout);
#endif
        cli_command_buffer[cli_command_length] = '\0';
        size_t first = 0U;
        while (cli_command_buffer[first] == ' ' || cli_command_buffer[first] == '\t') ++first;
        size_t last = cli_command_length;
        while (last > first && (cli_command_buffer[last - 1U] == ' ' ||
                cli_command_buffer[last - 1U] == '\t')) --last;
        const size_t length = last - first;
        if (length == 0U) {
            cli_command_length = 0U;
            return false;
        }
        const size_t copy = length < command_size - 1U ? length : command_size - 1U;
        memcpy(command, &cli_command_buffer[first], copy);
        command[copy] = '\0';
        cli_command_length = 0U;
        return true;
    }
    if (ch == '\b' || ch == 0x7f) {
        if (cli_command_length) {
            --cli_command_length;
#ifdef _WIN32
            (void)fputs("\b \b", stdout);
            (void)fflush(stdout);
#endif
        }
    } else if (ch >= 0x20 && ch < 0x7f &&
            cli_command_length + 1U < sizeof(cli_command_buffer)) {
        cli_command_buffer[cli_command_length++] = (char)ch;
    }
    return false;
}

static void cli_handle_command(Opt *opt, Settings *settings) {
    char command[64];
    if (!cli_poll_command(command, sizeof(command))) return;
    if (!strcmp(command, "power") || !strcmp(command, "p")) {
        if (opt_switch_to_power(opt, settings)) {
            (void)fputs("fissionopt: power switch is available only during a pre-overhaul efficiency run, and only once\n", stderr);
            return;
        }
        const OptStatus status = opt_get_status(opt);
        (void)fprintf(stderr,
            "fissionopt: switched to power optimisation; efficiency floor = %.10g%% (best efficiency at step %" PRIu64 ")\n",
            status.efficiency_floor * 100.0, status.total_steps);
    } else if (!strcmp(command, "help")) {
        (void)fputs("CLI run commands: power (or p) switches a pre-overhaul efficiency run to power while preserving the current best efficiency; help lists commands.\n", stderr);
    } else {
        (void)fprintf(stderr, "fissionopt: unknown run command '%s' (type help for commands)\n", command);
    }
}

static Algorithm cli_fuel_algorithm(const CliOptions *options) {
    return options->algorithm_set ? options->algorithm : ALGORITHM_PRE_OVERHAUL;
}

static void print_help(FILE *stream) {
    (void)fputs(
        "FissionOpt - NuclearCraft fission reactor optimizer\n\n"
        "Usage: fissionopt --ini PATH [OPTIONS]\n"
        "       fissionopt --continue PATH [OPTIONS]\n\n"
        "Options:\n"
        "  -h, --help [OPTION]      Show this help, or brief help for OPTION.\n"
        "      --ini PATH           Load reactor and optimizer settings from an INI file.\n"
        "      --ini-template       Print a commented INI template and exit.\n"
        "      --continue PATH      Resume an optimizer checkpoint. Settings are\n"
        "                            restored from the checkpoint; --ini is not used.\n"
        "      --state PATH         Write checkpoints to PATH (default: fissionopt.state).\n"
        "      --timeout N          Stop after N seconds at the next completed optimizer\n"
        "                            step, save state, and emit the best design. N is a\n"
        "                            finite positive floating-point number.\n"
        "      --oom N              Stop when process RSS reaches N MiB at the next\n"
        "                            completed optimizer step; save state and emit the\n"
        "                            best design. N is a finite positive float.\n"
        "      --algorithm NAME     Select pre-overhaul or overhaul (default: pre-overhaul).\n"
        "      --heuristic NAME     Select mlp (default), sa, mga, or tabu\n"
        "                            (short-term-memory Tabu Search).\n"
        "                            available only for deprecated legacy compatibility.\n"
        "      --seed U64           Set the PRNG seed for a new run (default: 5489).\n"
        "      --fuel-type NAME     Select a fuel preset for the chosen algorithm.\n"
        "                            Pre-overhaul is the default; Overhaul uses its own presets.\n"
        "      --preset NAME        Override INI cooling rates.\n"
        "                            Valid presets: default, e2e, po3.\n"
        "      --ui                 Open an interactive terminal UI: edit every option with the\n"
        "                            arrow keys and watch a live preview of the best layout\n"
        "                            with its metrics. --ini/--continue are optional;\n"
        "                            other options pre-fill the UI. Needs a terminal.\n"
        "      --gpu                Attempt OpenCL acceleration for batched candidate\n"
        "                            evaluation and the spatial evaluator; fall back to CPU\n"
        "                            when no compatible GPU is available. OpenCL\n\n"
        "                            acceleration should only be considered for interiors\n"
        "                            of more than 1000 blocks of volume.\n\n"
        "Output:\n"
        "  Progress, diagnostics, the best layer-by-layer reactor preview, and the\n"
        "  final metrics summary are written to stderr.\n"
        "  During a pre-overhaul efficiency run, type 'power' and press Enter to\n"
        "  switch to power optimisation while enforcing the best efficiency\n"
        "  reached so far. Type 'help' for the runtime command.\n"
        "  SIGINT and SIGTERM request a safe-boundary checkpoint and final output.\n\n"
        "Examples:\n"
        "  fissionopt --ini reactor.ini --timeout 3600\n"
        "  fissionopt --ini reactor.ini --oom 1024 --state run.state\n"
        "  fissionopt --ini reactor.ini --heuristic tabu --seed 42\n"
        "  fissionopt --ini reactor.ini --heuristic mga --gpu\n"
        "  fissionopt --continue run.state --timeout 600\n"
        "  fissionopt --ui\n"
        "  fissionopt --ui --ini reactor.ini --heuristic tabu\n"
        "  fissionopt --ini-template > reactor.ini\n",
        stream);
    print_all_fuel_types(stream);
}

static bool print_option_help(FILE *stream, const char *option) {
    if (!strcmp(option, "-h") || !strcmp(option, "--help") || !strcmp(option, "help")) {
        (void)fputs("-h, --help [OPTION]\nShow the complete option list, or briefly describe one valid option when OPTION is supplied.\n", stream);
    } else if (!strcmp(option, "--ini") || !strcmp(option, "ini")) {
        (void)fputs("--ini PATH\nRead reactor and optimizer settings from PATH. The INI file can configure either ruleset.\n", stream);
    } else if (!strcmp(option, "--ini-template") || !strcmp(option, "ini-template")) {
        (void)fputs("--ini-template\nPrint a complete, commented example INI configuration to stdout and exit.\n", stream);
    } else if (!strcmp(option, "--continue") || !strcmp(option, "continue")) {
        (void)fputs("--continue PATH\nRestore the optimizer, RNG, selected heuristic, configuration, and any heuristic-specific state from PATH.\n", stream);
    } else if (!strcmp(option, "--state") || !strcmp(option, "state")) {
        (void)fputs("--state PATH\nChoose the checkpoint output path. Defaults to fissionopt.state, or to the --continue input path when resuming.\n", stream);
    } else if (!strcmp(option, "--timeout") || !strcmp(option, "timeout")) {
        (void)fputs("--timeout N\nStop after N seconds when the current optimizer step has completed. N must be finite and greater than zero.\n", stream);
    } else if (!strcmp(option, "--oom") || !strcmp(option, "oom")) {
        (void)fputs("--oom N\nStop when resident set size reaches N MiB, checked after each completed optimizer step. N must be finite and greater than zero.\n", stream);
    } else if (!strcmp(option, "--algorithm") || !strcmp(option, "algorithm")) {
        (void)fputs("--algorithm pre-overhaul|overhaul\nSelect the reactor ruleset. Defaults to pre-overhaul.\n", stream);
    } else if (!strcmp(option, "--heuristic") || !strcmp(option, "heuristic")) {
        (void)fputs("--heuristic NAME\nSelect mlp, sa, mga (memetic genetic algorithm), or tabu (short-term-memory Tabu Search). Defaults to mlp for new runs; a checkpoint restores its saved heuristic.\n", stream);
    } else if (!strcmp(option, "--seed") || !strcmp(option, "seed")) {
        (void)fputs("--seed U64\nSet the 64-bit unsigned PRNG seed for a new run. Defaults to 5489; a checkpoint restores its saved random-generator state.\n", stream);
    } else if (!strcmp(option, "--fuel-type") || !strcmp(option, "fuel-type")) {
        (void)fputs("--fuel-type NAME\nSelect a named fuel preset for the active --algorithm. Pre-overhaul presets set base power/heat; Overhaul presets set efficiency, criticality, heat, and self-priming.\n", stream);
        print_all_fuel_types(stream);
    } else if (!strcmp(option, "--preset") || !strcmp(option, "preset")) {
        (void)fputs("--preset NAME\nOverride all 30 cooling rates from the INI configuration.\n", stream);
        print_cooling_presets(stream);
    } else if (!strcmp(option, "--ui") || !strcmp(option, "ui")) {
        (void)fputs("--ui\nOpen an interactive terminal interface. Arrow keys select and change options (Enter types exact values), r/p/s run, pause and stop, and a live preview shows the best layout and its metrics. --ini or --continue may supply the starting configuration; --heuristic, --seed, --gpu, --timeout, --oom, --fuel-type and --preset pre-fill the matching options. Press ? inside the UI for all keys. Requires an interactive terminal on stdin and stdout.\n", stream);
    } else if (!strcmp(option, "--gpu") || !strcmp(option, "gpu")) {
        (void)fputs("--gpu\nAttempt OpenCL acceleration for batched candidate evaluation and the spatial evaluator. Cooler-accessibility flood fill, the neural network, and search algorithms remain on the CPU. If no compatible OpenCL GPU is available, or GPU execution fails, FissionOpt falls back to the CPU evaluator. OpenCL acceleration should only be considered for interiors of more than 1000 blocks of volume.\n", stream);
    } else {
        (void)fprintf(stderr, "error: unknown help option '%s'\nUse --help to list valid options.\n", option);
        return false;
    }
    return true;
}

static bool parse_positive_float(const char *arg, double *out) {
    errno = 0;
    char *end = nullptr;
    const double value = strtod(arg, &end);
    if (errno || end == arg || *end != '\0' || !isfinite(value) || value <= 0.0) return false;
    *out = value;
    return true;
}

static bool parse_u64(const char *arg, uint64_t *out) {
    if (!arg || !arg[0]) return false;
    for (const unsigned char *p = (const unsigned char *)arg; *p; ++p)
        if (*p < (unsigned char)'0' || *p > (unsigned char)'9') return false;
    errno = 0;
    char *end = nullptr;
    const unsigned long long value = strtoull(arg, &end, 10);
    if (errno == ERANGE || end == arg || *end != '\0' ||
        value > (unsigned long long)UINT64_MAX) return false;
    *out = (uint64_t)value;
    return true;
}

static bool parse_heuristic(const char *value, Heuristic *out) {
    if (!strcasecmp(value, "mlp")) *out = HEURISTIC_MLP;
    else if (!strcasecmp(value, "sa")) *out = HEURISTIC_SA;
    else if (!strcasecmp(value, "mga")) *out = HEURISTIC_MGA;
    else if (!strcasecmp(value, "tabu")) *out = HEURISTIC_TABU;
    else return false;
    return true;
}

static bool parse_cooling_preset(const char *value, const char **out) {
    if (!strcasecmp(value, "default")) *out = "default";
    else if (!strcasecmp(value, "e2e")) *out = "e2e";
    else if (!strcasecmp(value, "po3")) *out = "po3";
    else return false;
    return true;
}

static int parse_cli(int argc, char **argv, CliOptions *options) {
    memset(options, 0, sizeof(*options));

    if (argc == 1) {
        options->ui = true;
        (void)fprintf(stderr, "no options passed, defaulting to --ui\n");
    }

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            if (i + 1 < argc) {
                if (!print_option_help(stdout, argv[i + 1])) return -1;
            } else {
                print_help(stdout);
            }
            return 1;
        }
        if (!strcmp(arg, "--ini-template")) {
            options->ini_template = true;
            continue;
        }
        if (!strcmp(arg, "--ui")) {
            if (options->ui) {
                (void)fputs("error: --ui specified more than once\n", stderr);
                return -1;
            }
            options->ui = true;
            continue;
        }
        if (!strcmp(arg, "--gpu")) {
            if (options->gpu_set) {
                (void)fputs("error: --gpu specified more than once\n", stderr);
                return -1;
            }
            options->gpu_set = true;
            continue;
        }
        if (!strcmp(arg, "--ini") || !strcmp(arg, "--continue") || !strcmp(arg, "--state") ||
            !strcmp(arg, "--timeout") || !strcmp(arg, "--oom") ||
            !strcmp(arg, "--heuristic") || !strcmp(arg, "--algorithm") || !strcmp(arg, "--fuel-type") ||
            !strcmp(arg, "--preset") || !strcmp(arg, "--seed")) {
            if (i + 1 >= argc) {
                (void)fprintf(stderr, "error: %s requires a parameter\n", arg);
                if (!strcmp(arg, "--fuel-type")) print_fuel_types_for_algorithm(stderr, cli_fuel_algorithm(options));
                else if (!strcmp(arg, "--preset")) print_cooling_presets(stderr);
                return -1;
            }
            const char *value = argv[++i];
            const bool expects_path = !strcmp(arg, "--ini") || !strcmp(arg, "--continue") || !strcmp(arg, "--state");
            if (expects_path && (!value[0] || value[0] == '-')) {
                (void)fprintf(stderr, "error: %s requires a non-empty path, got '%s'\n", arg, value);
                return -1;
            }
            if (!strcmp(arg, "--ini")) {
                if (options->ini_path) { (void)fputs("error: --ini specified more than once\n", stderr); return -1; }
                options->ini_path = value;
            } else if (!strcmp(arg, "--continue")) {
                if (options->continue_path) { (void)fputs("error: --continue specified more than once\n", stderr); return -1; }
                options->continue_path = value;
            } else if (!strcmp(arg, "--state")) {
                if (options->state_explicit) { (void)fputs("error: --state specified more than once\n", stderr); return -1; }
                options->state_path = value;
                options->state_explicit = true;
            } else if (!strcmp(arg, "--algorithm")) {
                Settings temp;
                settings_defaults(&temp);
                if (options->algorithm_set || settings_set_algorithm(&temp, value, nullptr, 0U)) {
                    (void)fputs("error: --algorithm expects pre-overhaul or overhaul and may only be specified once\n", stderr);
                    return -1;
                }
                options->algorithm = temp.algorithm;
                options->algorithm_set = true;
            } else if (!strcmp(arg, "--heuristic")) {
                if (options->heuristic_set || !parse_heuristic(value, &options->heuristic)) {
                    (void)fprintf(stderr, "error: --heuristic expects mlp, sa, mga, or tabu (and may only be specified once); valid heuristics: mlp, sa, mga, tabu\n");
                    return -1;
                }
                options->heuristic_set = true;
            } else if (!strcmp(arg, "--fuel-type")) {
                if (options->fuel_type_set || !value[0] || value[0] == '-') {
                    (void)fputs("error: --fuel-type expects one non-empty preset name and may only be specified once\n", stderr);
                    print_fuel_types_for_algorithm(stderr, cli_fuel_algorithm(options));
                    return -1;
                }
                options->fuel_type = value;
                options->fuel_type_set = true;
            } else if (!strcmp(arg, "--preset")) {
                if (options->cooling_preset_set || !parse_cooling_preset(value, &options->cooling_preset)) {
                    (void)fprintf(stderr, "error: --preset expects default, e2e, or po3 and may only be specified once; got '%s'\n", value);
                    print_cooling_presets(stderr);
                    return -1;
                }
                options->cooling_preset_set = true;
            } else if (!strcmp(arg, "--seed")) {
                if (options->seed_set || !parse_u64(value, &options->seed)) {
                    (void)fputs("error: --seed expects one unsigned 64-bit integer in decimal form and may only be specified once\n", stderr);
                    return -1;
                }
                options->seed_set = true;
            } else if (!strcmp(arg, "--timeout")) {
                if (options->timeout_set || !parse_positive_float(value, &options->timeout_seconds)) {
                    (void)fprintf(stderr, "error: --timeout expects one finite, positive float (seconds)\n");
                    return -1;
                }
                options->timeout_set = true;
            } else {
                if (options->oom_set || !parse_positive_float(value, &options->oom_mib)) {
                    (void)fprintf(stderr, "error: --oom expects one finite, positive float (MiB)\n");
                    return -1;
                }
                options->oom_set = true;
            }
            continue;
        }
        (void)fprintf(stderr, "error: unknown option '%s'\nUse --help for usage.\n", arg);
        return -1;
    }
    if (options->ini_template) {
        if (options->ui || options->ini_path || options->continue_path || options->state_explicit || options->timeout_set ||
            options->oom_set || options->heuristic_set || options->fuel_type_set ||
            options->cooling_preset_set || options->seed_set || options->gpu_set) {
            (void)fputs("error: --ini-template cannot be combined with other options\n", stderr);
            return -1;
        }
        return 1;
    }
    if (options->ui) {
        if (options->ini_path && options->continue_path) {
            (void)fputs("error: specify at most one of --ini PATH or --continue PATH with --ui\n", stderr);
            return -1;
        }
    } else if ((options->ini_path != nullptr) == (options->continue_path != nullptr)) {
        (void)fputs("error: specify exactly one of --ui or --ini PATH or --continue PATH\n", stderr);
        return -1;
    }
    if (options->seed_set && options->continue_path) {
        (void)fputs("error: --seed applies only to a new --ini run; checkpoints restore their saved RNG state\n", stderr);
        return -1;
    }
    if (options->fuel_type_set && (options->continue_path || (!options->ini_path && !options->ui))) {
        (void)fputs("error: --fuel-type can only override a selected INI configuration, not a checkpoint\n", stderr);
        return -1;
    }
    if (options->cooling_preset_set && (options->continue_path || (!options->ini_path && !options->ui))) {
        (void)fputs("error: --preset can only override a selected INI configuration, not a checkpoint\n", stderr);
        print_cooling_presets(stderr);
        return -1;
    }
    if (!options->state_explicit) {
        options->state_path = options->continue_path ? options->continue_path : DEFAULT_STATE_PATH;
    }
    return 0;
}



static bool stderr_supports_color(void) {
    const char *no_color = getenv("NO_COLOR");
    const char *term = getenv("TERM");


    return fission_isatty(STDERR_FILENO) &&
           !(no_color && no_color[0] != '\0') &&
           !(term && !strcmp(term, "dumb"));
}


static const char *preview_code_for(const Settings *s, int tile, char code[3]) {
    if (s->algorithm == ALGORITHM_PRE_OVERHAUL) return pre_overhaul_tile_code(tile);
    if (tile == OV_AIR) return "..";
    if (tile >= OV_CELL_BASE) {
        const int fuel = (tile - OV_CELL_BASE) / 4;
        const int source = (tile - OV_CELL_BASE) % 4;
        static const char source_codes[] = "0ABC";
        code[0] = (char)('0' + fuel % 10);
        code[1] = source_codes[source];
        code[2] = '\0';
        return code;
    }
    return overhaul_tile_code(tile);
}

static const char *preview_name_for(const Settings *s, int tile) {
    return s->algorithm == ALGORITHM_OVERHAUL ? overhaul_tile_display_name(tile) : pre_overhaul_tile_display_name(tile);
}

static int print_preview_code(const Settings *s, int tile) {
    char code[3] = {0};
    const char *value = preview_code_for(s, tile, code);
    if (!preview_use_color) return fprintf(stderr, "%s", value);
    if (s->algorithm == ALGORITHM_PRE_OVERHAUL) {
        return fprintf(stderr, "\\x1b[38;2;%u;%u;%um%s\\x1b[0m",
            (unsigned)pre_overhaul_tile_rgb(tile)[0],
            (unsigned)pre_overhaul_tile_rgb(tile)[1],
            (unsigned)pre_overhaul_tile_rgb(tile)[2], value);
    }
    const unsigned char *rgb = overhaul_tile_rgb(tile);
    return fprintf(stderr, "\\x1b[38;2;%u;%u;%um%s\\x1b[0m",
        (unsigned)rgb[0], (unsigned)rgb[1], (unsigned)rgb[2], value);
}

static int emit_best_preview(const OptStatus *status, const Settings *s) {
    if (!status || !status->best) return -1;
    const int *state = status->best->state;
    size_t counts[TILE_STORAGE_COUNT] = {0};
    const int tile_end = settings_overhaul_tile_end(s);
    const int air = settings_tile_air(s);

    for (int x = 0; x < s->size_x; ++x) {
        for (int y = 0; y < s->size_y; ++y) {
            for (int z = 0; z < s->size_z; ++z) {
                const int tile = state[state_index(s, x, y, z)];
                if (tile < 0 || tile >= tile_end) return -1;
                ++counts[tile];
            }
        }
    }

    if (fprintf(stderr,
            "Interior size [X rows, Y layers, Z columns]: [%d, %d, %d]\n"
            "Each section fixes Y (height); rows run along X and columns along Z.\n"
            "The outer casing is not shown; only interior blocks are optimized.\n\n",
            s->size_x, s->size_y, s->size_z) < 0) return -1;

    for (int y = 0; y < s->size_y; ++y) {
        if (fprintf(stderr, "Layer %d (y=%d)\n", y + 1, y) < 0) return -1;
        for (int x = 0; x < s->size_x; ++x) {
            if (fputs("  ", stderr) == EOF) return -1;
            for (int z = 0; z < s->size_z; ++z) {
                const int tile = state[state_index(s, x, y, z)];
                if (print_preview_code(s, tile) < 0) return -1;
                if (z + 1 < s->size_z && fputc(' ', stderr) == EOF) return -1;
            }
            if (fputc('\n', stderr) == EOF) return -1;
        }
        if (fputc('\n', stderr) == EOF) return -1;
    }

    if (fputs("Legend (two-character code; count in the interior)\n", stderr) == EOF) return -1;
    for (int tile = 0; tile < tile_end; ++tile) {
        if (tile != air && counts[tile] == 0U) continue;
        if (fputs("  ", stderr) == EOF || print_preview_code(s, tile) < 0 ||
            fprintf(stderr, "  %-24s ×%zu\n", preview_name_for(s, tile), counts[tile]) < 0) return -1;
    }
    return fflush(stderr) ? -1 : 0;
}

static void install_signal_handlers(void) {
#ifdef _WIN32
    (void)signal(SIGINT, signal_handler);
    (void)signal(SIGTERM, signal_handler);
#else
    struct sigaction action;
    memset(&action, 0, sizeof(action));
    action.sa_handler = signal_handler;
    sigemptyset(&action.sa_mask);
    (void)sigaction(SIGINT, &action, nullptr);
    (void)sigaction(SIGTERM, &action, nullptr);
#endif
}

static int finish_run(Opt *opt, const Settings *settings, const char *state_path,
        const char *stop_reason, int exit_status, bool checkpoint_saved) {
    const OptStatus status = opt_get_status(opt);
    (void)fprintf(stderr, "\nfissionopt: stopping (%s), heuristic=%s, step=%" PRIu64 ", evaluations=%" PRIu64 ", rss=%.1f MiB\n",
        stop_reason ? stop_reason : "requested", heuristic_name(status.heuristic),
        status.total_steps, status.total_evaluations, runtime_current_rss_mib());

    char error[512];
    if (checkpoint_saved)
        (void)fprintf(stderr, "fissionopt: checkpoint saved to %s\n", state_path);
    else if (checkpoint_save(state_path, opt, settings, error, sizeof(error))) {
        (void)fprintf(stderr, "error: checkpoint failed: %s\n", error);
        exit_status = 1;
    } else
        (void)fprintf(stderr, "fissionopt: checkpoint saved to %s\n", state_path);

    if (emit_best_preview(&status, settings)) {
        (void)fputs("error: failed to write reactor preview to stderr\n", stderr);
        exit_status = 1;
    }

    if (status.accessibility_profile_enabled) {
        const CoolerAccessibilityStats *stats = &status.accessibility;
        (void)fprintf(stderr,
            "\naccessibility profile: dequeued=%" PRIu64
            " neighbor_slots=%" PRIu64 " boundary_skips=%" PRIu64
            " visited_skips=%" PRIu64 " incompatible_skips=%" PRIu64
            " accepted=%" PRIu64 "\n",
            stats->dequeued_cells, stats->neighbor_slots_tested,
            stats->boundary_skips, stats->visited_skips,
            stats->incompatible_tile_skips, stats->accepted_nodes);
        for (int type = 0; type < FISSION_ACTIVE_COOLER_TYPES; ++type) {
            if (stats->seeds_by_type[type] == 0U) continue;
            (void)fprintf(stderr, "  boundary_seeds[%s]=%" PRIu64 "\n",
                tile_name(TILE_ACTIVE_BASE + type), stats->seeds_by_type[type]);
        }
    }

    const Evaluation *eval = &status.best->value;
    if (settings->algorithm == ALGORITHM_OVERHAUL) {
        (void)fprintf(stderr,
            "\nalgorithm: %s\nheuristic: %s\nseed: %" PRIu64 "\nsteps: %" PRIu64 "\nevaluations: %" PRIu64
            "\nepisode: %d\nstage: %d\niteration: %d\ndimensions [X rows, Y layers, Z columns]: [%d, %d, %d]\n"
            "metrics:\n - output: %.10g\n - raw_output: %.10g\n - heat: %.10g\n - cooling: %.10g\n"
            " - positive_net_heat: %d\n - active_cells: %d\n - efficiency: %.10g%%\n"
            " - irradiator_flux: %d\n - total_raw_flux: %d\n - max_cell_flux: %d\n"
            " - functional_blocks: %d\n - density: %.10g\n - sparsity_penalty: %.10g\n",
            algorithm_name(settings->algorithm), heuristic_name(status.heuristic), status.seed,
            status.total_steps, status.total_evaluations, status.episode, status.stage, status.iteration,
            settings->size_x, settings->size_y, settings->size_z, eval->power, eval->raw_output,
            eval->heat, eval->cooling, eval->total_positive_net_heat, eval->n_active_cells,
            eval->efficiency * 100.0, eval->irradiator_flux, eval->total_raw_flux,
            eval->max_cell_flux, eval->n_functional_blocks, eval->density, eval->sparsity_penalty);
    } else {
        (void)fprintf(stderr, "\nalgorithm: %s\nheuristic: %s\nseed: %" PRIu64 "\nsteps: %"PRIu64"\nevaluations: %"PRIu64"\nepisode: %d\nstage: %d\niteration: %d\ndimensions [X rows, Y layers, Z columns]: [%d, %d, %d]\nfuel: [%.10g, %.10g]\nmetrics:\n - power: %.10g\n - heat: %.10g\n - cooling: %.10g\n - net_heat: %.10g\n - duty_cycle: %.10g%%\n - average_power: %.10g\n - average_breeding: %.10g\n - efficiency: %.10g%%\n",
            algorithm_name(settings->algorithm), heuristic_name(status.heuristic), status.seed, status.total_steps, status.total_evaluations,
            status.episode, status.stage, status.iteration, settings->size_x, settings->size_y, settings->size_z,
            settings->fuel_base_power, settings->fuel_base_heat, eval->power, eval->heat, eval->cooling,
            eval->net_heat, eval->duty_cycle * 100, eval->avg_power, eval->avg_breed, eval->efficiency * 100.0);
    }

    opt_destroy(opt);
    return exit_status;
}

static int run_ui(const CliOptions *cli) {
    if (!ui_terminal_ok()) {
        (void)fputs("error: --ui requires an interactive terminal on stdin and stdout (TERM must not be 'dumb')\n", stderr);
        return 2;
    }
    Settings settings;
    Opt *opt = nullptr;
    char error[512];
    settings_defaults(&settings);
    settings.size_x = settings.size_y = settings.size_z = 7;
    settings.fuel_base_power = 60.0;
    settings.fuel_base_heat = 18.0;
    (void)settings_set_cooling_preset(&settings, "default", error, sizeof(error));
    UiRunOptions options = {
        .heuristic = HEURISTIC_SA,
        .seed = DEFAULT_SEED,
        .use_gpu = false,
        .timeout_seconds = 0.0,
        .oom_mib = 0.0,
    };
    const Algorithm ui_algorithm = cli->algorithm_set ? cli->algorithm : ALGORITHM_PRE_OVERHAUL;
    settings.algorithm = ui_algorithm;
    if (ui_preferences_load(ui_algorithm, &settings, &options, error, sizeof(error)))
        (void)fprintf(stderr, "warning: saved UI preferences were ignored (%s)\n", error);
    if (cli->heuristic_set) options.heuristic = cli->heuristic;
    if (cli->seed_set) options.seed = cli->seed;
    if (cli->gpu_set) options.use_gpu = true;
    if (cli->timeout_set) options.timeout_seconds = cli->timeout_seconds;
    if (cli->oom_set) options.oom_mib = cli->oom_mib;

    bool loaded = false;
    if (cli->continue_path) {
        if (checkpoint_load(cli->continue_path, &opt, &settings, error, sizeof(error))) {
            (void)fprintf(stderr, "error: %s\n", error);
            return 1;
        }
        if (cli->algorithm_set && cli->algorithm != settings.algorithm) {
            (void)fprintf(stderr, "error: checkpoint uses algorithm '%s'; resume it with the same --algorithm\n", algorithm_name(settings.algorithm));
            opt_destroy(opt);
            return 2;
        }
        const OptStatus loaded_status = opt_get_status(opt);
        if (cli->heuristic_set && cli->heuristic != loaded_status.heuristic) {
            (void)fprintf(stderr, "error: checkpoint uses heuristic '%s'; resume it without --heuristic or select the same heuristic\n",
                heuristic_name(loaded_status.heuristic));
            opt_destroy(opt);
            return 2;
        }
        if (options.use_gpu && opt_enable_gpu(opt, error, sizeof(error)))
            (void)fprintf(stderr, "warning: --gpu unavailable (%s); using CPU evaluator\n", error);
        loaded = true;
    } else {
        if (cli->ini_path) {
            if (load_ini_file_for_algorithm(cli->ini_path, &settings, cli->algorithm_set,
                    cli->algorithm, error, sizeof(error))) {
                (void)fprintf(stderr, "error: %s\n", error);
                return 2;
            }
        }
        if (settings.algorithm == ALGORITHM_OVERHAUL && cli->cooling_preset_set) {
            (void)fputs("error: --preset applies only to pre-overhaul; Overhaul cooling is defined by its heat-sink rules\n", stderr);
            print_cooling_presets(stderr);
            return 2;
        }
        if (settings.algorithm == ALGORITHM_PRE_OVERHAUL &&
            settings_set_cooling_preset(&settings, cli->cooling_preset, error, sizeof(error))) {
            (void)fprintf(stderr, "error: %s\n", error);
            print_cooling_presets(stderr);
            return 2;
        }
        if (cli->fuel_type_set && settings_set_fuel_type(&settings, cli->fuel_type, error, sizeof(error))) {
            (void)fprintf(stderr, "error: %s\n", error);
            print_fuel_types_for_algorithm(stderr, settings.algorithm);
            return 2;
        }
    }

    const UiEnv env = {.state_path = cli->state_path, .json_path = "reactor.json", .stop_signal = &stop_signal};
    UiResult result;
    if (ui_run(&settings, &opt, loaded, &options, &env, &result)) {
        opt_destroy(opt);
        (void)fputs("error: failed to initialize the terminal UI\n", stderr);
        return 1;
    }
    if (!result.have_run) {
        opt_destroy(opt);
        return result.status;
    }
    return finish_run(opt, &settings, cli->state_path, result.stop_reason, result.status, result.checkpoint_saved);
}

int main(int argc, char **argv) {
    preview_use_color = stderr_supports_color();
    install_signal_handlers();
    CliOptions cli;
    const int parse_status = parse_cli(argc, argv, &cli);
    if (parse_status > 0) {
        if (cli.ini_template) print_ini_template_for_algorithm(stdout, cli.algorithm_set ? cli.algorithm : ALGORITHM_PRE_OVERHAUL);
        return 0;
    }
    if (parse_status < 0) return 2;
    if (cli.ui) return run_ui(&cli);

    Settings settings;
    Opt *opt = nullptr;
    char error[512];
    if (cli.continue_path) {
        if (checkpoint_load(cli.continue_path, &opt, &settings, error, sizeof(error))) {
            (void)fprintf(stderr, "error: %s\n", error);
            return 1;
        }
        if (cli.algorithm_set && cli.algorithm != settings.algorithm) {
            (void)fprintf(stderr, "error: checkpoint uses algorithm '%s'; resume it with the same --algorithm\n", algorithm_name(settings.algorithm));
            opt_destroy(opt);
            return 2;
        }
        const OptStatus loaded_status = opt_get_status(opt);
        if (cli.heuristic_set && cli.heuristic != loaded_status.heuristic) {
            (void)fprintf(stderr, "error: checkpoint uses heuristic '%s'; resume it without --heuristic or select the same heuristic\n",
                heuristic_name(loaded_status.heuristic));
            opt_destroy(opt);
            return 2;
        }
    } else {
        if (load_ini_file_for_algorithm(cli.ini_path, &settings, cli.algorithm_set,
                cli.algorithm, error, sizeof(error))) {
            (void)fprintf(stderr, "error: %s\n", error);
            return 2;
        }
        if (settings_validate(&settings, error, sizeof(error))) {
            (void)fprintf(stderr, "error: %s\n", error);
            return 2;
        }
        if (settings.algorithm == ALGORITHM_OVERHAUL && cli.cooling_preset_set) {
            (void)fputs("error: --preset applies only to pre-overhaul; Overhaul cooling is defined by its heat-sink rules\n", stderr);
            print_cooling_presets(stderr);
            return 2;
        }
        if (settings.algorithm == ALGORITHM_PRE_OVERHAUL &&
            settings_set_cooling_preset(&settings, cli.cooling_preset, error, sizeof(error))) {
            (void)fprintf(stderr, "error: %s\n", error);
            print_cooling_presets(stderr);
            return 2;
        }
        if (cli.fuel_type_set && settings_set_fuel_type(&settings, cli.fuel_type, error, sizeof(error))) {
            (void)fprintf(stderr, "error: %s\n", error);
            print_fuel_types_for_algorithm(stderr, settings.algorithm);
            return 2;
        }
        const Heuristic heuristic = cli.heuristic_set ? cli.heuristic : HEURISTIC_SA;
        const uint64_t seed = cli.seed_set ? cli.seed : DEFAULT_SEED;
        if (opt_init_heuristic_with_gpu(&opt, &settings, seed, heuristic,
                cli.gpu_set, error, sizeof(error))) {
            (void)fputs("error: failed to initialize optimizer or selected heuristic\n", stderr);
            return 1;
        }
        if (cli.gpu_set && error[0])
            (void)fprintf(stderr, "warning: --gpu unavailable (%s); using CPU evaluator\n", error);
    }
    if (cli.continue_path && cli.gpu_set &&
        opt_enable_gpu(opt, error, sizeof(error))) {
        (void)fprintf(stderr, "warning: --gpu unavailable (%s); using CPU evaluator\n", error);
    }

    const double start = runtime_monotonic_seconds();
    double last_report = start;
    uint64_t last_report_steps = opt_get_status(opt).total_steps;
    const char *stop_reason = nullptr;
    int exit_status = 0;
    double last_loss = NAN;

    OptStatus status = opt_get_status(opt);
    (void)fprintf(stderr, "fissionopt: %s, algorithm=%s, heuristic=%s, seed=%" PRIu64 ", %dx%dx%d, neural-net=%s, gpu=%s, checkpoint=%s\n",
        cli.continue_path ? "resumed" : "started", algorithm_name(settings.algorithm), heuristic_name(status.heuristic), status.seed,
        settings.size_x, settings.size_y, settings.size_z,
        status.neural_net_enabled ? "enabled" : "disabled", status.gpu_enabled ? "OpenCL" : "off", cli.state_path);
    if (status.power_mode) {
        (void)fprintf(stderr, "fissionopt: power objective with efficiency floor %.10g%%\n",
            status.efficiency_floor * 100.0);
    } else if (settings.algorithm == ALGORITHM_PRE_OVERHAUL &&
            settings.goal == GOAL_EFFICIENCY) {
        (void)fputs("fissionopt: type 'power' then Enter to switch to power while preserving current best efficiency\n", stderr);
    }

    if (stop_signal == SIGINT) stop_reason = "SIGINT";
    else if (stop_signal == SIGTERM) stop_reason = "SIGTERM";
    else if (cli.oom_set && runtime_current_rss_mib() >= cli.oom_mib) stop_reason = "OOM limit";

    while (!stop_reason) {
        if (opt_step(opt, &last_loss)) {
            stop_reason = "optimizer error";
            exit_status = 1;
            break;
        }
        const double now = runtime_monotonic_seconds();
        const double rss_mib = runtime_current_rss_mib();

        cli_handle_command(opt, &settings);

        if (stop_signal)
            stop_reason = stop_signal == SIGINT ? "SIGINT" : "SIGTERM";
        else if (cli.timeout_set && now - start >= cli.timeout_seconds)
            stop_reason = "timeout";
        else if (cli.oom_set && rss_mib >= cli.oom_mib)
            stop_reason = "OOM limit";

        status = opt_get_status(opt);
        if (now - last_report >= 5.0 || status.total_steps - last_report_steps >= 100000U) {
            if (isfinite(last_loss))
                (void)fprintf(stderr, "progress: heuristic=%s step=%" PRIu64 " evaluations=%" PRIu64 " episode=%d stage=%d iteration=%d rss=%.1f MiB loss=%.9g\n",
                    heuristic_name(status.heuristic), status.total_steps, status.total_evaluations,
                    status.episode, status.stage, status.iteration, rss_mib, last_loss);
            else
                (void)fprintf(stderr, "progress: heuristic=%s step=%" PRIu64 " evaluations=%" PRIu64 " episode=%d stage=%d iteration=%d rss=%.1f MiB\n",
                    heuristic_name(status.heuristic), status.total_steps, status.total_evaluations,
                    status.episode, status.stage, status.iteration, rss_mib);

            last_report = now;
            last_report_steps = status.total_steps;
        }
    }

    return finish_run(opt, &settings, cli.state_path, stop_reason, exit_status, false);
}
