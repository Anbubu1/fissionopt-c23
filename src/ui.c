#include "ui.h"
#include "checkpoint.h"
#include "config.h"
#include "tile.h"
#include "platform.h"
#include "runtime.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#endif



#define HIST_CAP 512
#define MAX_ROWS 256
#define MSG_SECONDS 4.0
#define UI_PREF_PATH_SIZE 4096

typedef int (*UiPreferenceWriter)(FILE *stream, const void *data);

static int ensure_directory(const char *path) {
    if (!path || !path[0]) return -1;
#ifdef _WIN32
    if (fission_mkdir(path) && errno != EEXIST) return -1;
    const DWORD attributes = GetFileAttributesA(path);
    return attributes == INVALID_FILE_ATTRIBUTES ||
        !(attributes & FILE_ATTRIBUTE_DIRECTORY) ? -1 : 0;
#else
    char *copy = strdup(path);
    if (!copy) return -1;
    for (char *p = copy + (copy[0] == '/' ? 1 : 0);; ++p) {
        if (*p != '/' && *p != '\0') continue;
        const char saved = *p;
        *p = '\0';
        if (copy[0]) {
            struct stat st;
            if (fission_mkdir(copy) && errno != EEXIST) {
                free(copy);
                return -1;
            }
            if (stat(copy, &st) || !S_ISDIR(st.st_mode)) {
                free(copy);
                return -1;
            }
        }
        *p = saved;
        if (!saved) break;
    }
    free(copy);
    return 0;
#endif
}

static int ui_preference_paths(Algorithm algorithm, char *settings_path, size_t settings_size,
        char *options_path, size_t options_size, bool create_directory) {
    if (algorithm != ALGORITHM_PRE_OVERHAUL && algorithm != ALGORITHM_OVERHAUL) return -1;
    char fallback[UI_PREF_PATH_SIZE];
#ifdef _WIN32
    const char *base = getenv("APPDATA");
    if (!base || !base[0]) {
        const char *home = getenv("USERPROFILE");
        if (!home || !home[0]) return -1;
        const int n = snprintf(fallback, sizeof(fallback), "%s/AppData/Roaming", home);
        if (n < 0 || (size_t)n >= sizeof(fallback)) return -1;
        base = fallback;
    }
#else
    const char *base = getenv("XDG_CONFIG_HOME");
    if (!base || !base[0]) {
        const char *home = getenv("HOME");
        if (!home || !home[0]) return -1;
        const int n = snprintf(fallback, sizeof(fallback), "%s/.config", home);
        if (n < 0 || (size_t)n >= sizeof(fallback)) return -1;
        base = fallback;
    }
#endif

    char directory[UI_PREF_PATH_SIZE];
    const int n = snprintf(directory, sizeof(directory), "%s/fissionopt", base);
    if (n < 0 || (size_t)n >= sizeof(directory)) return -1;
#ifdef _WIN32
    if (create_directory && ensure_directory(directory)) return -1;
#else
    if (create_directory && ensure_directory(base)) return -1;
    if (create_directory && ensure_directory(directory)) return -1;
#endif

    const int settings_n = snprintf(settings_path, settings_size, "%s/ui.%s.ini", directory,
        algorithm_name(algorithm));
    const int options_n = snprintf(options_path, options_size, "%s/ui.%s.options", directory,
        algorithm_name(algorithm));
    if (settings_n < 0 || (size_t)settings_n >= settings_size ||
        options_n < 0 || (size_t)options_n >= options_size) return -1;
    return 0;
}

static int write_settings_preferences(FILE *stream, const void *data) {
    const Settings *s = data;
    if (s->algorithm == ALGORITHM_OVERHAUL) {
        if (fprintf(stream,
                "; FissionOpt Overhaul UI preferences.\n\n[core]\n"
                "algorithm = overhaul\nsize_x = %d\nsize_y = %d\nsize_z = %d\n"
                "sym_x = %s\nsym_y = %s\nsym_z = %s\n\n"
                "[overhaul]\ngoal = %s\ncontrollable = %s\nfuel_count = %d\n",
                s->size_x, s->size_y, s->size_z,
                s->sym_x ? "true" : "false", s->sym_y ? "true" : "false", s->sym_z ? "true" : "false",
                s->goal == GOAL_BREEDER ? "fuel-use" : s->goal == GOAL_EFFICIENCY ? "efficiency" :
                    s->goal == GOAL_IRRADIATION ? "irradiation" : "output",
                s->overhaul_controllable ? "true" : "false", s->overhaul_fuel_count) < 0)
            return -1;
        for (int fuel = 0; fuel < s->overhaul_fuel_count; ++fuel) {
            const OverhaulFuel *f = &s->overhaul_fuels[fuel];
            if (fprintf(stream, "fuel_%d_efficiency = %.17g\nfuel_%d_limit = %d\n"
                    "fuel_%d_criticality = %d\nfuel_%d_heat = %d\nfuel_%d_self_priming = %s\n",
                    fuel, f->efficiency, fuel, f->limit, fuel, f->criticality, fuel, f->heat,
                    fuel, f->self_priming ? "true" : "false") < 0) return -1;
        }
        if (fprintf(stream, "source_cf252_limit = %d\nsource_po_be_limit = %d\n"
                "source_ra_be_limit = %d\n\n[overhaul_limits]\n",
                s->overhaul_source_limit[0], s->overhaul_source_limit[1], s->overhaul_source_limit[2]) < 0)
            return -1;
        for (int tile = 0; tile < OV_AIR; ++tile)
            if (fprintf(stream, "%s = %d\n", overhaul_tile_name(tile), s->limit[tile]) < 0) return -1;
        return ferror(stream) ? -1 : 0;
    }
    static const char *const goals[] = {"power", "breeder", "efficiency"};
    if (fprintf(stream,
            "; FissionOpt interactive UI preferences. Edited by --ui.\n\n"
            "[core]\n"
            "size_x = %d\nsize_y = %d\nsize_z = %d\n"
            "fuel_base_power = %.17g\nfuel_base_heat = %.17g\n"
            "ensure_active_cooler_accessible = %s\nensure_heat_neutral = %s\n"
            "goal = %s\nsym_x = %s\nsym_y = %s\nsym_z = %s\n\n"
            "[neural_net]\nuse_neural_net = %s\n\n",
            s->size_x, s->size_y, s->size_z, s->fuel_base_power, s->fuel_base_heat,
            s->ensure_active_cooler_accessible ? "true" : "false",
            s->ensure_heat_neutral ? "true" : "false",
            s->goal >= 0 && s->goal < (int)(sizeof(goals) / sizeof(goals[0])) ? goals[s->goal] : goals[0],
            s->sym_x ? "true" : "false", s->sym_y ? "true" : "false",
            s->sym_z ? "true" : "false", s->use_neural_net ? "true" : "false") < 0) return -1;

    if (fprintf(stream,
            "[heuristics]\n"
            "init_min_occupancy = %.17g\ninit_max_occupancy = %.17g\n"
            "init_cooler_weight = %.17g\ninit_cell_weight = %.17g\n"
            "init_moderator_weight = %.17g\nmga_novelty_weight = %.17g\n"
            "sa_target_acceptance = %.17g\nsa_calibration_samples = %d\n"
            "sa_acceptance_window = %d\ntabu_candidates = %d\n"
            "tabu_min_tenure = %d\ntabu_max_tenure = %d\n\n[limits]\n",
            s->init_min_occupancy, s->init_max_occupancy, s->init_cooler_weight,
            s->init_cell_weight, s->init_moderator_weight, s->mga_novelty_weight,
            s->sa_target_acceptance, s->sa_calibration_samples, s->sa_acceptance_window,
            s->tabu_candidates, s->tabu_min_tenure, s->tabu_max_tenure) < 0) return -1;

    for (int tile = 0; tile < TILE_COUNT; ++tile)
        if (fprintf(stream, "%s = %d\n", tile_name(tile), s->limit[tile]) < 0) return -1;
    if (fputs("\n[cooling]\n", stream) == EOF) return -1;
    for (int tile = 0; tile < TILE_CELL; ++tile)
        if (fprintf(stream, "%s = %.17g\n", tile_name(tile), s->cooling_rates[tile]) < 0) return -1;
    return ferror(stream) ? -1 : 0;
}

static int write_run_preferences(FILE *stream, const void *data) {
    const UiRunOptions *options = data;
    if (fprintf(stream,
            "heuristic = %s\nseed = %" PRIu64 "\nuse_gpu = %s\n"
            "timeout_seconds = %.17g\noom_mib = %.17g\n",
            heuristic_name(options->heuristic), options->seed,
            options->use_gpu ? "true" : "false", options->timeout_seconds,
            options->oom_mib) < 0) return -1;
    return ferror(stream) ? -1 : 0;
}

static int write_preference_file(const char *path, UiPreferenceWriter writer, const void *data) {
    char temporary[UI_PREF_PATH_SIZE];
#ifdef _WIN32
    const int n = snprintf(temporary, sizeof(temporary), "%s.tmp.%ld", path, fission_process_id());
    if (n < 0 || (size_t)n >= sizeof(temporary)) return -1;
    FILE *stream = fopen(temporary, "w");
    if (!stream) return -1;
#else
    const int n = snprintf(temporary, sizeof(temporary), "%s.tmp.XXXXXX", path);
    if (n < 0 || (size_t)n >= sizeof(temporary)) return -1;
    const int fd = mkstemp(temporary);
    if (fd < 0) return -1;
    FILE *stream = fdopen(fd, "w");
    if (!stream) {
        (void)close(fd);
        (void)fission_unlink(temporary);
        return -1;
    }
#endif

    int failed = writer(stream, data);
    if (!failed && fflush(stream) == EOF) failed = -1;
    if (!failed && fission_fsync(stream)) failed = -1;
    if (fclose(stream) == EOF) failed = -1;
    if (!failed && fission_replace_file(temporary, path)) failed = -1;
    if (failed) (void)fission_unlink(temporary);
    return failed;
}

static bool parse_preference_bool(const char *value, bool *out) {
    if (!strcasecmp(value, "true") || !strcasecmp(value, "yes") || !strcmp(value, "1") || !strcasecmp(value, "on")) {
        *out = true;
        return true;
    }
    if (!strcasecmp(value, "false") || !strcasecmp(value, "no") || !strcmp(value, "0") || !strcasecmp(value, "off")) {
        *out = false;
        return true;
    }
    return false;
}

static char *trim_preference(char *text) {
    while (*text == ' ' || *text == '\t' || *text == '\r' || *text == '\n') ++text;
    char *end = text + strlen(text);
    while (end > text && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    *end = '\0';
    return text;
}

static bool parse_preference_heuristic(const char *value, Heuristic *out) {
    if (!strcasecmp(value, "mlp")) *out = HEURISTIC_MLP;
    else if (!strcasecmp(value, "sa")) *out = HEURISTIC_SA;
    else if (!strcasecmp(value, "mga")) *out = HEURISTIC_MGA;
    else if (!strcasecmp(value, "tabu")) *out = HEURISTIC_TABU;
    else return false;
    return true;
}

static int load_run_preferences(const char *path, UiRunOptions *options) {
    FILE *stream = fopen(path, "r");
    if (!stream) return errno == ENOENT ? 0 : -1;
    UiRunOptions loaded = *options;
    char line[256];
    int failed = 0;
    while (fgets(line, sizeof(line), stream)) {
        char *entry = trim_preference(line);
        if (!entry[0] || entry[0] == ';' || entry[0] == '#') continue;
        char *equals = strchr(entry, '=');
        if (!equals) { failed = 1; break; }
        *equals++ = '\0';
        char *key = trim_preference(entry);
        char *value = trim_preference(equals);
        if (!strcmp(key, "heuristic")) {
            if (!parse_preference_heuristic(value, &loaded.heuristic)) { failed = 1; break; }
        } else if (!strcmp(key, "seed")) {
            if (!value[0] || value[0] == '-') { failed = 1; break; }
            errno = 0;
            char *end = nullptr;
            const unsigned long long parsed = strtoull(value, &end, 10);
            if (errno == ERANGE || end == value || *end) { failed = 1; break; }
            loaded.seed = (uint64_t)parsed;
        } else if (!strcmp(key, "use_gpu")) {
            if (!parse_preference_bool(value, &loaded.use_gpu)) { failed = 1; break; }
        } else if (!strcmp(key, "timeout_seconds") || !strcmp(key, "oom_mib")) {
            errno = 0;
            char *end = nullptr;
            const double parsed = strtod(value, &end);
            if (errno || end == value || *end || !isfinite(parsed) || parsed < 0.0) { failed = 1; break; }
            if (!strcmp(key, "timeout_seconds")) loaded.timeout_seconds = parsed;
            else loaded.oom_mib = parsed;
        }
    }
    if (ferror(stream)) failed = 1;
    if (fclose(stream) == EOF) failed = 1;
    if (!failed) *options = loaded;
    return failed ? -1 : 0;
}

int ui_preferences_load(Algorithm algorithm, Settings *settings, UiRunOptions *options,
        char *error, size_t error_size) {
    if (!settings || !options) return -1;
    if (error && error_size) error[0] = '\0';
    char settings_path[UI_PREF_PATH_SIZE], options_path[UI_PREF_PATH_SIZE];
    if (ui_preference_paths(algorithm, settings_path, sizeof(settings_path), options_path, sizeof(options_path), false))
        return 0;

    Settings loaded_settings = *settings;
    loaded_settings.algorithm = algorithm;
    UiRunOptions loaded_options = *options;
    FILE *probe = fopen(settings_path, "r");
    if (probe) {
        (void)fclose(probe);
        char detail[256];
        if (load_ini_file_for_algorithm(settings_path, &loaded_settings, true, algorithm,
                detail, sizeof(detail))) {
            if (error && error_size) (void)snprintf(error, error_size, "%s", detail);
            return -1;
        }
    } else if (errno != ENOENT) {
        if (error && error_size) (void)snprintf(error, error_size, "cannot read '%s': %s", settings_path, strerror(errno));
        return -1;
    }

    if (load_run_preferences(options_path, &loaded_options)) {
        if (error && error_size) (void)snprintf(error, error_size, "cannot read saved run options from '%s'", options_path);
        return -1;
    }
    *settings = loaded_settings;
    *options = loaded_options;
    return 0;
}

static int ui_preferences_save(const Settings *settings, const UiRunOptions *options) {
    char settings_path[UI_PREF_PATH_SIZE], options_path[UI_PREF_PATH_SIZE];
    if (ui_preference_paths(settings->algorithm, settings_path, sizeof(settings_path),
            options_path, sizeof(options_path), true))
        return -1;
    if (write_preference_file(settings_path, write_settings_preferences, settings)) return -1;
    if (write_preference_file(options_path, write_run_preferences, options)) return -1;
    return 0;
}

static void ui_settings_defaults(Settings *settings) {
    char error[128];
    settings_defaults(settings);
    settings->size_x = settings->size_y = settings->size_z = 7;
    settings->fuel_base_power = 60.0;
    settings->fuel_base_heat = 18.0;
    (void)settings_set_cooling_preset(settings, "default", error, sizeof(error));
}

static UiRunOptions ui_run_defaults(void) {
    return (UiRunOptions){
        .heuristic = HEURISTIC_SA,
        .seed = UINT64_C(5489),
        .use_gpu = false,
        .timeout_seconds = 0.0,
        .oom_mib = 0.0,
    };
}

enum { ATTR_BOLD = 1, ATTR_DIM = 2, ATTR_UL = 4, ATTR_REV = 8 };

#define COL_DEFAULT 0U
#define COL_RGB(r, g, b) (0x01000000U | ((uint32_t)(r) << 16) | ((uint32_t)(g) << 8) | (uint32_t)(b))
#define COL_ANSI(n) (0x02000000U | (uint32_t)(n))

typedef struct {
    char ch[4];
    uint32_t fg, bg;
    uint8_t attr;
    uint8_t pad[3];
} Cell;
static_assert(sizeof(Cell) == 16, "Cell must have no padding");

typedef struct {
    uint32_t fg, bg;
    uint8_t attr;
} Style;

typedef struct {
    int rows, cols;
    Cell *cur, *prev;
    bool prev_valid;
    int cx0, cy0, cx1, cy1;
    char *out;
    size_t out_len, out_cap;
    bool truecolor;
} Screen;

static const Style ST_NORMAL = {COL_DEFAULT, COL_DEFAULT, 0};
static const Style ST_DIM = {COL_DEFAULT, COL_DEFAULT, ATTR_DIM};
static const Style ST_BOLD = {COL_DEFAULT, COL_DEFAULT, ATTR_BOLD};
static const Style ST_TITLE = {COL_DEFAULT, COL_DEFAULT, ATTR_REV | ATTR_BOLD};
static const Style ST_HEAD = {COL_ANSI(6), COL_DEFAULT, ATTR_BOLD};
static const Style ST_GOOD = {COL_ANSI(2), COL_DEFAULT, ATTR_BOLD};
static const Style ST_WARN = {COL_ANSI(3), COL_DEFAULT, ATTR_BOLD};
static const Style ST_BAD = {COL_ANSI(1), COL_DEFAULT, ATTR_BOLD};

static size_t u8len(const char *s) {
    const unsigned char c = (unsigned char)*s;
    size_t l = 1;
    if (c >= 0xF0U) l = 4;
    else if (c >= 0xE0U) l = 3;
    else if (c >= 0xC0U) l = 2;
    if (l > 1 && strnlen(s, l) != l) l = 1;
    return l;
}

static int text_width(const char *s) {
    int w = 0;
    while (*s) {
        s += u8len(s);
        ++w;
    }
    return w;
}

static int scr_resize(Screen *s, int rows, int cols) {
    if (s->cur && rows == s->rows && cols == s->cols) return 0;
    free(s->cur);
    free(s->prev);
    const size_t n = (size_t)rows * (size_t)cols;
    s->cur = calloc(n, sizeof(Cell));
    s->prev = calloc(n, sizeof(Cell));
    s->rows = rows;
    s->cols = cols;
    s->prev_valid = false;
    if (!s->cur || !s->prev) {
        free(s->cur);
        free(s->prev);
        s->cur = s->prev = nullptr;
        s->rows = s->cols = 0;
        return -1;
    }
    return 0;
}

static void scr_clip(Screen *s, int x, int y, int w, int h) {
    s->cx0 = x < 0 ? 0 : x;
    s->cy0 = y < 0 ? 0 : y;
    s->cx1 = x + w > s->cols ? s->cols : x + w;
    s->cy1 = y + h > s->rows ? s->rows : y + h;
}

static void scr_unclip(Screen *s) {
    scr_clip(s, 0, 0, s->cols, s->rows);
}

static void scr_put(Screen *s, int x, int y, const char *glyph, size_t len, Style st) {
    if (x < s->cx0 || x >= s->cx1 || y < s->cy0 || y >= s->cy1) return;
    Cell *c = &s->cur[(size_t)y * (size_t)s->cols + (size_t)x];
    memset(c, 0, sizeof(*c));
    memcpy(c->ch, glyph, len > 4 ? 4 : len);
    c->fg = st.fg;
    c->bg = st.bg;
    c->attr = st.attr;
}

static void scr_text(Screen *s, int x, int y, const char *text, Style st) {
    while (*text) {
        const size_t l = u8len(text);
        scr_put(s, x, y, text, l, st);
        text += l;
        ++x;
    }
}

static void scr_fill(Screen *s, int x, int y, int w, int h, Style st) {
    for (int j = 0; j < h; ++j)
        for (int i = 0; i < w; ++i) scr_put(s, x + i, y + j, " ", 1, st);
}

static void scr_printf(Screen *s, int x, int y, Style st, const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    scr_text(s, x, y, buf, st);
}

static void scr_box(Screen *s, int x, int y, int w, int h, const char *title, Style st) {
    if (w < 2 || h < 2) return;
    scr_put(s, x, y, "\xe2\x94\x8c", 3, st);
    scr_put(s, x + w - 1, y, "\xe2\x94\x90", 3, st);
    scr_put(s, x, y + h - 1, "\xe2\x94\x94", 3, st);
    scr_put(s, x + w - 1, y + h - 1, "\xe2\x94\x98", 3, st);
    for (int i = 1; i < w - 1; ++i) {
        scr_put(s, x + i, y, "\xe2\x94\x80", 3, st);
        scr_put(s, x + i, y + h - 1, "\xe2\x94\x80", 3, st);
    }
    for (int j = 1; j < h - 1; ++j) {
        scr_put(s, x, y + j, "\xe2\x94\x82", 3, st);
        scr_put(s, x + w - 1, y + j, "\xe2\x94\x82", 3, st);
    }
    if (title && w > 6) scr_printf(s, x + 2, y, ST_BOLD, " %s ", title);
}

static void out_append(Screen *s, const char *data, size_t n) {
    if (s->out_len + n > s->out_cap) {
        size_t cap = s->out_cap ? s->out_cap : 4096;
        while (cap < s->out_len + n) cap *= 2;
        char *p = realloc(s->out, cap);
        if (!p) return;
        s->out = p;
        s->out_cap = cap;
    }
    memcpy(s->out + s->out_len, data, n);
    s->out_len += n;
}

static void out_printf(Screen *s, const char *fmt, ...) {
    char buf[96];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0) out_append(s, buf, (size_t)n);
}

static unsigned rgb_to_256(uint32_t c) {
    const unsigned r = (c >> 16) & 0xFFU, g = (c >> 8) & 0xFFU, b = c & 0xFFU;
    if (r == g && g == b) {
        if (r < 8U) return 16U;
        if (r > 248U) return 231U;
        return 232U + (r - 8U) * 24U / 247U;
    }
    return 16U + 36U * (r * 5U / 255U) + 6U * (g * 5U / 255U) + (b * 5U / 255U);
}

static void out_color(Screen *s, uint32_t col, bool background) {
    if (col == COL_DEFAULT) return;
    if ((col & 0xFF000000U) == 0x01000000U) {
        if (s->truecolor)
            out_printf(s, ";%d;2;%u;%u;%u", background ? 48 : 38, (col >> 16) & 0xFFU, (col >> 8) & 0xFFU, col & 0xFFU);
        else
            out_printf(s, ";%d;5;%u", background ? 48 : 38, rgb_to_256(col));
    } else {
        const unsigned n = col & 0xFFU;
        if (n < 8U) out_printf(s, ";%u", (background ? 40U : 30U) + n);
        else if (n < 16U) out_printf(s, ";%u", (background ? 100U : 90U) + (n - 8U));
        else out_printf(s, ";%d;5;%u", background ? 48 : 38, n);
    }
}

static void out_style(Screen *s, const Cell *c) {
    out_append(s, "\x1b[0", 3);
    if (c->attr & ATTR_BOLD) out_append(s, ";1", 2);
    if (c->attr & ATTR_DIM) out_append(s, ";2", 2);
    if (c->attr & ATTR_UL) out_append(s, ";4", 2);
    if (c->attr & ATTR_REV) out_append(s, ";7", 2);
    out_color(s, c->fg, false);
    out_color(s, c->bg, true);
    out_append(s, "m", 1);
}

static bool write_all(const char *data, size_t n) {
    while (n) {
        const int w = fission_write(STDOUT_FILENO, data, n);

        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }

        if (w == 0) return false;

        data += w;
        n -= (size_t)w;
    }

    return true;
}

static void scr_flush(Screen *s) {
    s->out_len = 0;
    if (!s->prev_valid) out_append(s, "\x1b[2J", 4);
    for (int r = 0; r < s->rows; ++r) {
        const Cell *c = &s->cur[(size_t)r * (size_t)s->cols];
        const Cell *p = &s->prev[(size_t)r * (size_t)s->cols];
        if (s->prev_valid && !memcmp(c, p, (size_t)s->cols * sizeof(Cell))) continue;
        out_printf(s, "\x1b[%d;1H\x1b[0m", r + 1);
        Cell state;
        memset(&state, 0, sizeof(state));
        for (int i = 0; i < s->cols; ++i) {
            if (c[i].fg != state.fg || c[i].bg != state.bg || c[i].attr != state.attr) {
                out_style(s, &c[i]);
                state.fg = c[i].fg;
                state.bg = c[i].bg;
                state.attr = c[i].attr;
            }
            if (!c[i].ch[0]) out_append(s, " ", 1);
            else out_append(s, c[i].ch, u8len(c[i].ch) > 4 ? 4 : u8len(c[i].ch));
        }
    }
    out_append(s, "\x1b[0m", 4);
    if (!write_all(s->out, s->out_len)) {
        s->prev_valid = false;
        return;
    }

    memcpy(s->prev, s->cur,
        (size_t)s->rows * (size_t)s->cols * sizeof(Cell));

    s->prev_valid = true;
}

#ifdef _WIN32
static HANDLE terminal_input = INVALID_HANDLE_VALUE;
static HANDLE terminal_output = INVALID_HANDLE_VALUE;
static DWORD saved_input_mode;
static DWORD saved_output_mode;
static UINT saved_output_codepage;
#else
static struct termios saved_termios;
#endif
static bool term_on = false;
static bool term_atexit = false;

static void term_leave(void) {
    if (!term_on) return;
    static const char restore[] = "\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l";
    write_all(restore, sizeof(restore) - 1);
#ifdef _WIN32
    (void)SetConsoleMode(terminal_input, saved_input_mode);
    (void)SetConsoleMode(terminal_output, saved_output_mode);
    (void)SetConsoleOutputCP(saved_output_codepage);
#else
    (void)tcsetattr(STDIN_FILENO, TCSAFLUSH, &saved_termios);
#endif
    term_on = false;
}

static int term_enter(void) {
#ifdef _WIN32
    terminal_input = GetStdHandle(STD_INPUT_HANDLE);
    terminal_output = GetStdHandle(STD_OUTPUT_HANDLE);
    if (terminal_input == INVALID_HANDLE_VALUE || terminal_output == INVALID_HANDLE_VALUE ||
        !GetConsoleMode(terminal_input, &saved_input_mode) ||
        !GetConsoleMode(terminal_output, &saved_output_mode))
        return -1;

    DWORD input_mode = saved_input_mode;
    input_mode &= ~(DWORD)(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT |
        ENABLE_PROCESSED_INPUT | ENABLE_QUICK_EDIT_MODE);
    input_mode |= ENABLE_EXTENDED_FLAGS | ENABLE_WINDOW_INPUT;
    const DWORD output_mode = saved_output_mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
    if (!SetConsoleMode(terminal_output, output_mode)) return -1;
    if (!SetConsoleMode(terminal_input, input_mode)) {
        (void)SetConsoleMode(terminal_output, saved_output_mode);
        return -1;
    }
    saved_output_codepage = GetConsoleOutputCP();
    (void)SetConsoleOutputCP(CP_UTF8);
#else
    if (tcgetattr(STDIN_FILENO, &saved_termios)) return -1;
    struct termios raw = saved_termios;
    raw.c_iflag &= ~(tcflag_t)(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
    raw.c_lflag &= ~(tcflag_t)(ECHO | ICANON | IEXTEN | ISIG);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw)) return -1;
#endif
    term_on = true;
    if (!term_atexit) {
        term_atexit = true;
        (void)atexit(term_leave);
    }
    static const char enter[] = "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[2J";
    write_all(enter, sizeof(enter) - 1);
    return 0;
}

static void term_size(int *rows, int *cols) {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO info;
    *rows = 24;
    *cols = 80;
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info)) {
        const int width = (int)info.srWindow.Right - (int)info.srWindow.Left + 1;
        const int height = (int)info.srWindow.Bottom - (int)info.srWindow.Top + 1;
        if (width > 0 && height > 0) {
            *cols = width;
            *rows = height;
        }
    }
#else
    struct winsize ws;
    *rows = 24;
    *cols = 80;
    if (!ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) && ws.ws_row > 0 && ws.ws_col > 0) {
        *rows = ws.ws_row;
        *cols = ws.ws_col;
    }
#endif
}

bool ui_terminal_ok(void) {
    const char *term = getenv("TERM");
#ifdef _WIN32
    DWORD input_mode, output_mode;
    return GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &input_mode) &&
        GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &output_mode) &&
        !(term && !strcmp(term, "dumb"));
#else
    return isatty(STDIN_FILENO) && isatty(STDOUT_FILENO) && !(term && !strcmp(term, "dumb"));
#endif
}

enum {
    K_NONE = 0, K_UP = 256, K_DOWN, K_SUP, K_SDOWN, K_CUP, K_CDOWN,
    K_LEFT, K_RIGHT, K_SLEFT, K_SRIGHT, K_HOME, K_END,
    K_PGUP, K_PGDN, K_DEL, K_SDEL, K_BACKSPACE, K_ENTER, K_TAB, K_STAB, K_ESC, K_CTRL_C, K_CTRL_U, K_F1,
    K_RESIZE
};

#ifdef _WIN32
static int read_key(void) {
    static int repeated_key = K_NONE;
    static WORD repeats_left = 0;

    if (repeats_left) {
        --repeats_left;
        return repeated_key;
    }

    for (;;) {
        INPUT_RECORD event;
        DWORD available = 0;
        DWORD consumed = 0;

        if (!PeekConsoleInputW(terminal_input, &event, 1, &available) || !available)
            return K_NONE;
        if (!ReadConsoleInputW(terminal_input, &event, 1, &consumed) || !consumed)
            return K_NONE;

        if (event.EventType == WINDOW_BUFFER_SIZE_EVENT)
            return K_RESIZE;
        if (event.EventType != KEY_EVENT)
            continue;

        const KEY_EVENT_RECORD *key = &event.Event.KeyEvent;
        if (!key->bKeyDown)
            continue;

        const DWORD modifiers = key->dwControlKeyState;
        const bool shift = (modifiers & SHIFT_PRESSED) != 0;
        const bool ctrl = (modifiers & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0;
        int mapped = K_NONE;

        switch (key->wVirtualKeyCode) {
            case VK_UP:      mapped = ctrl ? K_CUP : shift ? K_SUP : K_UP; break;
            case VK_DOWN:    mapped = ctrl ? K_CDOWN : shift ? K_SDOWN : K_DOWN; break;
            case VK_LEFT:    mapped = shift ? K_SLEFT : K_LEFT; break;
            case VK_RIGHT:   mapped = shift ? K_SRIGHT : K_RIGHT; break;
            case VK_HOME:    mapped = K_HOME; break;
            case VK_END:     mapped = K_END; break;
            case VK_PRIOR:   mapped = K_PGUP; break;
            case VK_NEXT:    mapped = K_PGDN; break;
            case VK_DELETE:  mapped = shift ? K_SDEL : K_DEL; break;
            case VK_BACK:    mapped = K_BACKSPACE; break;
            case VK_RETURN:  mapped = K_ENTER; break;
            case VK_TAB:     mapped = shift ? K_STAB : K_TAB; break;
            case VK_ESCAPE:  mapped = K_ESC; break;
            case VK_F1:      mapped = K_F1; break;
            case 'C':        if (ctrl) mapped = K_CTRL_C; break;
            case 'U':        if (ctrl) mapped = K_CTRL_U; break;
            default:         break;
        }

        if (mapped == K_NONE) {
            const WCHAR ch = key->uChar.UnicodeChar;
            if (ch == 0x03) mapped = K_CTRL_C;
            else if (ch == 0x15) mapped = K_CTRL_U;
            else if (ch >= 0x20 && ch < 0x7F) mapped = (int)ch;
        }

        if (mapped == K_NONE)
            continue;

        repeated_key = mapped;
        repeats_left = key->wRepeatCount > 0 ? (WORD)(key->wRepeatCount - 1) : 0;
        return mapped;
    }
}
#else
static int read_byte(int timeout_ms) {
    struct pollfd p = {.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
    if (poll(&p, 1, timeout_ms) <= 0) return -1;
    unsigned char c;
    return read(STDIN_FILENO, &c, 1) == 1 ? (int)c : -1;
}

static int read_key(void) {
    const int c = read_byte(0);
    if (c < 0) return K_NONE;
    if (c == 0x1b) {
        const int c2 = read_byte(30);
        if (c2 < 0) return K_ESC;
        if (c2 == '[') {
            int params[4] = {0, 0, 0, 0};
            int np = 0, cur = 0;
            bool have = false;
            for (;;) {
                const int ch = read_byte(30);
                if (ch < 0) return K_NONE;
                if (ch >= '0' && ch <= '9') {
                    cur = cur * 10 + (ch - '0');
                    have = true;
                } else if (ch == ';') {
                    if (np < 4) params[np++] = cur;
                    cur = 0;
                    have = false;
                } else {
                    if (have && np < 4) params[np++] = cur;
                    const bool mod = np >= 2 && params[1] > 1;
                    switch (ch) {
                        case 'A':
                        case 'B': {
                            const int modifier = np >= 2 ? params[1] : 1;
                            const int bits = modifier > 0 ? modifier - 1 : 0;
                            const bool control = (bits & 4) != 0;
                            const bool shift = (bits & 1) != 0;
                            if (ch == 'A') return control ? K_CUP : shift ? K_SUP : K_UP;
                            return control ? K_CDOWN : shift ? K_SDOWN : K_DOWN;
                        }
                        case 'C': return mod ? K_SRIGHT : K_RIGHT;
                        case 'D': return mod ? K_SLEFT : K_LEFT;
                        case 'H': return K_HOME;
                        case 'F': return K_END;
                        case 'Z': return K_STAB;
                        case '~':
                            switch (params[0]) {
                                case 1: case 7: return K_HOME;
                                case 4: case 8: return K_END;
                                case 3: return np >= 2 && params[1] == 2 ? K_SDEL : K_DEL;
                                case 5: return K_PGUP;
                                case 6: return K_PGDN;
                                default: return K_NONE;
                            }
                        default: return K_NONE;
                    }
                }
            }
        }
        if (c2 == 'O') {
            switch (read_byte(30)) {
                case 'A': return K_UP;
                case 'B': return K_DOWN;
                case 'C': return K_RIGHT;
                case 'D': return K_LEFT;
                case 'H': return K_HOME;
                case 'F': return K_END;
                case 'P': return K_F1;
                default: return K_NONE;
            }
        }
        return K_NONE;
    }
    if (c == '\r' || c == '\n') return K_ENTER;
    if (c == '\t') return K_TAB;
    if (c == 0x7f || c == 0x08) return K_BACKSPACE;
    if (c == 0x03) return K_CTRL_C;
    if (c == 0x15) return K_CTRL_U;
    if (c >= 0x20 && c < 0x7f) return c;
    return K_NONE;
}
#endif

static void fmt_group(char *out, size_t n, double v, int decimals) {
    char tmp[64];
    if (!isfinite(v)) {
        (void)snprintf(out, n, "n/a");
        return;
    }
    if (fabs(v) >= 1e15) {
        (void)snprintf(out, n, "%.4g", v);
        return;
    }
    (void)snprintf(tmp, sizeof(tmp), "%.*f", decimals, v);
    const char *p = tmp;
    size_t o = 0;
    if (*p == '-') {
        out[o++] = '-';
        ++p;
    }
    const size_t intlen = strcspn(p, ".");
    for (size_t i = 0; i < intlen && o + 2 < n; ++i) {
        out[o++] = p[i];
        const size_t rem = intlen - i - 1;
        if (rem && rem % 3 == 0) out[o++] = ',';
    }
    (void)snprintf(out + o, n - o, "%s", p + intlen);
}

static void fmt_si(char *out, size_t n, double v) {
    if (v >= 1e9) (void)snprintf(out, n, "%.2fG", v / 1e9);
    else if (v >= 1e6) (void)snprintf(out, n, "%.2fM", v / 1e6);
    else if (v >= 1e3) (void)snprintf(out, n, "%.1fk", v / 1e3);
    else (void)snprintf(out, n, "%.0f", v);
}

static void fmt_time(char *out, size_t n, double seconds) {
    const unsigned long total = seconds > 0.0 ? (unsigned long)seconds : 0UL;
    if (total >= 3600UL) (void)snprintf(out, n, "%lu:%02lu:%02lu", total / 3600UL, (total / 60UL) % 60UL, total % 60UL);
    else (void)snprintf(out, n, "%02lu:%02lu", total / 60UL, total % 60UL);
}

static Style tile_style(int tile) {
    if (tile < 0 || tile >= TILE_AIR) return (Style){COL_ANSI(8), COL_DEFAULT, ATTR_DIM};
    const unsigned char *rgb = pre_overhaul_tile_rgb(tile);
    const unsigned r = rgb[0], g = rgb[1], b = rgb[2];
    const unsigned lum = (299U * r + 587U * g + 114U * b) / 1000U;
    Style st = {lum > 140U ? COL_RGB(0, 0, 0) : COL_RGB(255, 255, 255), COL_RGB(r, g, b), 0};
    if (tile >= TILE_ACTIVE_BASE && tile < TILE_CELL) st.attr = ATTR_BOLD | ATTR_UL;
    return st;
}

static Style overhaul_tile_style(int tile) {
    if (tile < 0 || tile == OV_AIR || tile >= TILE_STORAGE_COUNT) return (Style){COL_ANSI(8), COL_DEFAULT, ATTR_DIM};
    const unsigned char *rgb = overhaul_tile_rgb(tile);
    const unsigned r = rgb[0], g = rgb[1], b = rgb[2];
    const unsigned lum = (299U * r + 587U * g + 114U * b) / 1000U;
    return (Style){lum > 140U ? COL_RGB(0, 0, 0) : COL_RGB(255, 255, 255), COL_RGB(r, g, b), 0};
}

static const char *overhaul_ui_code(int tile, char code[4]) {
    if (tile >= OV_CELL_BASE && tile < TILE_STORAGE_COUNT) {
        code[0] = 'F';
        code[1] = (char)('0' + ((tile - OV_CELL_BASE) / 4) % 10);
        code[2] = '\0';
        return code;
    }
    return overhaul_tile_code(tile);
}

typedef enum { RUN_IDLE, RUN_RUNNING, RUN_PAUSED, RUN_DONE } RunState;
typedef enum { R_SECTION, R_ACTION, R_BOOL, R_INT, R_DOUBLE, R_U64, R_ENUM, R_FUEL, R_COOL, R_OV_FUEL_PRESET } RowKind;
typedef enum { A_NONE, A_RUN, A_STOP, A_SAVE, A_QUIT, A_ADD_FUEL, A_REMOVE_FUEL, A_POWER } Action;
enum { S_CONTROL, S_CORE, S_SEARCH, S_HEUR, S_COOL, S_LIMITS, S_COUNT };
enum { TGT_SETTINGS, TGT_RUN };

typedef struct {
    RowKind kind;
    int section;
    char label[32];
    const char *hint;
    int target;
    size_t offset;
    double min, max, step;
    const char *const *labels;
    int label_count;
    unsigned relevant;
    bool live, unlimited, zero_off;
    int tile;
    Action action;
} Row;

typedef struct {
    Screen scr;
    Settings edit, edit_default;
    Settings all_default;
    UiRunOptions run, run_default;
    UiRunOptions all_run_default;
    Settings *run_settings;
    Opt *opt;
    bool opt_alive;
    const UiEnv *env;
    RunState state;
    const char *done_reason;
    int exit_status;
    bool ck_saved;
    double elapsed, seg_start, last_loss;
    double hist[HIST_CAP];
    size_t hist_n;
    double hist_dt, hist_next;
    double eps, eps_time;
    uint64_t eps_evals;
    double rss, rss_time;
    Row rows[MAX_ROWS];
    size_t row_n;
    bool expanded[S_COUNT];
    size_t vis[MAX_ROWS], vis_n;
    size_t sel, scroll;
    bool editing;
    bool preset_search;
    size_t preset_search_selected;
    char ebuf[48];
    size_t elen;
    int layer_page, layers_per_page, layer_pages;
    int view;
    bool help, quit, dirty;
    char msg[192];
    bool msg_err;
    double msg_until;
    size_t overhaul_preset_index;
} Ui;

static const char *const goal_labels[] = {"power", "breeder", "efficiency"};
static const char *const overhaul_goal_labels[] = {"output", "breeding", "efficiency", "irradiation"};
static const char *const heur_labels[] = {"mlp", "sa", "mga", "tabu"};
typedef struct {
    const char *name;
    double efficiency;
    int heat, criticality;
    bool self_priming;
} OverhaulFuelPreset;

static const OverhaulFuelPreset overhaul_fuel_presets[] = {
#include "o_fuel_presets.inc"
};
#define OVERHAUL_FUEL_PRESET_COUNT (sizeof(overhaul_fuel_presets) / sizeof(overhaul_fuel_presets[0]))

#define HB(h) (1U << (unsigned)(h))

static void set_msg(Ui *u, bool err, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(u->msg, sizeof(u->msg), fmt, ap);
    va_end(ap);
    u->msg_err = err;
    u->msg_until = runtime_monotonic_seconds() + MSG_SECONDS;
    u->dirty = true;
}

static void add_row(Ui *u, Row r) {
    if (u->row_n < MAX_ROWS) u->rows[u->row_n++] = r;
}

static void add_section(Ui *u, int sec, const char *label) {
    Row r = {.kind = R_SECTION, .section = sec, .tile = -1};
    (void)snprintf(r.label, sizeof(r.label), "%s", label);
    add_row(u, r);
}

static void add_field(Ui *u, int sec, const char *label, RowKind kind, int target, size_t off,
    double min, double max, double step, unsigned relevant, const char *hint) {
    Row r = {.kind = kind, .section = sec, .hint = hint, .target = target, .offset = off,
        .min = min, .max = max, .step = step, .relevant = relevant, .tile = -1};
    (void)snprintf(r.label, sizeof(r.label), "%s", label);
    add_row(u, r);
}

static void add_action(Ui *u, const char *label, Action a, const char *hint) {
    Row r = {.kind = R_ACTION, .section = S_CONTROL, .hint = hint, .tile = -1, .action = a};
    (void)snprintf(r.label, sizeof(r.label), "%s", label);
    add_row(u, r);
}

static void build_rows(Ui *u) {
#define SO(f) offsetof(Settings, f)
#define RO(f) offsetof(UiRunOptions, f)
    add_section(u, S_CONTROL, "Control");
    add_action(u, "Run", A_RUN, "Start a new run, or pause / resume the active one (r).");
    add_action(u, "Stop run", A_STOP, "Stop the run, write the checkpoint and unlock the settings (s).");
    add_action(u, "Switch to power (keep eff)", A_POWER,
        "During a pre-overhaul efficiency run, switch the objective to power and preserve the best efficiency reached so far as a hard minimum (w).");
    add_action(u, "Save reactor.json", A_SAVE, "Export the best design for NC-Reactor-Planner (j).");
    add_action(u, "Quit", A_QUIT, "Stop any run, save the checkpoint and print the final report (q).");

    add_section(u, S_CORE, "Core");
    add_field(u, S_CORE, "Size X (rows)", R_INT, TGT_SETTINGS, SO(size_x), 1, 999, 1, 0, "Minecraft X axis: rows across each horizontal layer.");
    add_field(u, S_CORE, "Size Y (height/layers)", R_INT, TGT_SETTINGS, SO(size_y), 1, 999, 1, 0, "Minecraft Y axis: vertical height, shown as separate layers.");
    add_field(u, S_CORE, "Size Z (columns)", R_INT, TGT_SETTINGS, SO(size_z), 1, 999, 1, 0, "Minecraft Z axis: columns across each horizontal layer.");
    if (u->edit.algorithm == ALGORITHM_OVERHAUL) {
        add_field(u, S_CORE, "Goal", R_ENUM, TGT_SETTINGS, SO(goal), 0, 3, 1, 0, "Overhaul objective: output, breeding, efficiency or irradiation.");
        u->rows[u->row_n - 1].labels = overhaul_goal_labels;
        u->rows[u->row_n - 1].label_count = 4;
        add_field(u, S_CORE, "Controllable", R_BOOL, TGT_SETTINGS, SO(overhaul_controllable), 0, 1, 1, 0, "Require a design that can be turned off.");
        add_action(u, "Add custom fuel", A_ADD_FUEL, "Append a fuel with default values, then edit its properties below.");
        add_field(u, S_CORE, "Fuel preset", R_OV_FUEL_PRESET, TGT_SETTINGS, 0, 0, 0, 0, 0,
            "Left/Right browses presets; Enter opens a live substring search to add a fuel.");
        for (int fuel = 0; fuel < u->edit.overhaul_fuel_count; ++fuel) {
            char label[32];
            const size_t base = SO(overhaul_fuels) + (size_t)fuel * sizeof(OverhaulFuel);
            (void)snprintf(label, sizeof(label), "Remove fuel %d", fuel);
            add_action(u, label, A_REMOVE_FUEL, "Remove this fuel and shift later fuel definitions down one slot.");
            u->rows[u->row_n - 1].offset = (size_t)fuel;
            (void)snprintf(label, sizeof(label), "Fuel %d efficiency", fuel);
            add_field(u, S_CORE, label, R_DOUBLE, TGT_SETTINGS, base + offsetof(OverhaulFuel, efficiency), 0.001, 1000, 0, 0, "Fuel efficiency multiplier (1.25 = 125%).");
            (void)snprintf(label, sizeof(label), "Fuel %d limit", fuel);
            add_field(u, S_CORE, label, R_INT, TGT_SETTINGS, base + offsetof(OverhaulFuel, limit), -1, 1000000, 1, 0, "Maximum number of this fuel cell; -1 = unlimited.");
            u->rows[u->row_n - 1].unlimited = true;
            (void)snprintf(label, sizeof(label), "Fuel %d criticality", fuel);
            add_field(u, S_CORE, label, R_INT, TGT_SETTINGS, base + offsetof(OverhaulFuel, criticality), 1, 1000000, 1, 0, "Criticality threshold for this fuel.");
            (void)snprintf(label, sizeof(label), "Fuel %d heat", fuel);
            add_field(u, S_CORE, label, R_INT, TGT_SETTINGS, base + offsetof(OverhaulFuel, heat), 1, 1000000, 1, 0, "Heat generated by this fuel cell.");
            (void)snprintf(label, sizeof(label), "Fuel %d self-priming", fuel);
            add_field(u, S_CORE, label, R_BOOL, TGT_SETTINGS, base + offsetof(OverhaulFuel, self_priming), 0, 1, 1, 0, "Self-priming fuel cells do not require an external neutron source.");
        }
        static const char *const source_labels[] = {"Cf-252 limit", "Po-Be limit", "Ra-Be limit"};
        for (int i = 0; i < FISSION_OVERHAUL_SOURCE_TYPES; ++i) {
            add_field(u, S_CORE, source_labels[i], R_INT, TGT_SETTINGS,
                SO(overhaul_source_limit) + (size_t)i * sizeof(int), -1, 1000000, 1, 0, "Maximum neutron sources; -1 = unlimited.");
            u->rows[u->row_n - 1].unlimited = true;
        }
    } else {
        add_field(u, S_CORE, "Fuel preset", R_FUEL, TGT_SETTINGS, 0, 0, 0, 0, 0,
            "Left/Right cycles presets; Enter opens a live substring search.");
        add_field(u, S_CORE, "Fuel base power (RF/t)", R_DOUBLE, TGT_SETTINGS, SO(fuel_base_power), 1e-6, 1e12, 0, 0, "Base power from the fuel tooltip (not JEI).");
        add_field(u, S_CORE, "Fuel base heat (H/t)", R_DOUBLE, TGT_SETTINGS, SO(fuel_base_heat), 1e-6, 1e12, 0, 0, "Base heat from the fuel tooltip (not JEI).");
        add_field(u, S_CORE, "Goal", R_ENUM, TGT_SETTINGS, SO(goal), 0, 2, 1, 0, "Optimise average power, fuel use rate (breeding) or efficiency.");
        u->rows[u->row_n - 1].labels = goal_labels;
        u->rows[u->row_n - 1].label_count = 3;
        add_field(u, S_CORE, "Active coolers accessible", R_BOOL, TGT_SETTINGS, SO(ensure_active_cooler_accessible), 0, 1, 1, 0, "Active coolers need a path of air / their own type to the casing.");
        add_field(u, S_CORE, "Heat neutral only", R_BOOL, TGT_SETTINGS, SO(ensure_heat_neutral), 0, 1, 1, 0, "Reject designs whose heat production exceeds cooling.");
    }
    add_field(u, S_CORE, "Symmetry X (rows)", R_BOOL, TGT_SETTINGS, SO(sym_x), 0, 1, 1, 0, "Mirror mutations across the X row axis. Symmetry usually gives better reactors, faster.");
    add_field(u, S_CORE, "Symmetry Y (height)", R_BOOL, TGT_SETTINGS, SO(sym_y), 0, 1, 1, 0, "Mirror mutations across the vertical Y axis.");
    add_field(u, S_CORE, "Symmetry Z (columns)", R_BOOL, TGT_SETTINGS, SO(sym_z), 0, 1, 1, 0, "Mirror mutations across the Z column axis.");
    add_field(u, S_CORE, "Neural network", R_BOOL, TGT_SETTINGS, SO(use_neural_net), 0, 1, 1, HB(HEURISTIC_MLP), "MLP only: needs more memory (replay pool up to ~626 MiB).");

    add_section(u, S_SEARCH, "Search");
    add_field(u, S_SEARCH, "Heuristic", R_ENUM, TGT_RUN, RO(heuristic), 0, 3, 1, 0, "sa = annealing, mlp = neural guided, mga = memetic GA, tabu = tabu search.");
    u->rows[u->row_n - 1].labels = heur_labels;
    u->rows[u->row_n - 1].label_count = 4;
    add_field(u, S_SEARCH, "Seed", R_U64, TGT_RUN, RO(seed), 0, 0, 1, 0, "Decimal unsigned 64-bit PRNG seed for new runs.");
    add_field(u, S_SEARCH, "OpenCL GPU", R_BOOL, TGT_RUN, RO(use_gpu), 0, 1, 1, 0, "Falls back to CPU when unavailable; only worthwhile above ~1000 blocks.");
    add_field(u, S_SEARCH, "Timeout (s, 0 = off)", R_DOUBLE, TGT_RUN, RO(timeout_seconds), 0, 1e9, 10, 0, "Active run time limit; checked after every optimizer step.");
    u->rows[u->row_n - 1].live = u->rows[u->row_n - 1].zero_off = true;
    add_field(u, S_SEARCH, "RSS cap (MiB, 0 = off)", R_DOUBLE, TGT_RUN, RO(oom_mib), 0, 1e9, 64, 0, "Soft memory cap checked after every optimizer step.");
    u->rows[u->row_n - 1].live = u->rows[u->row_n - 1].zero_off = true;

    add_section(u, S_HEUR, "Heuristic parameters");
    add_field(u, S_HEUR, "Init occupancy min", R_DOUBLE, TGT_SETTINGS, SO(init_min_occupancy), 0, 1, 0.05, 0, "Initial layouts are filled to a density between min and max.");
    add_field(u, S_HEUR, "Init occupancy max", R_DOUBLE, TGT_SETTINGS, SO(init_max_occupancy), 0, 1, 0.05, 0, "Must not be below the minimum.");
    add_field(u, S_HEUR, "Init cooler weight", R_DOUBLE, TGT_SETTINGS, SO(init_cooler_weight), 0, 1e6, 0.025, 0, "Relative weight of coolers during random initialisation.");
    add_field(u, S_HEUR, "Init cell weight", R_DOUBLE, TGT_SETTINGS, SO(init_cell_weight), 0, 1e6, 0.025, 0, "Relative weight of fuel cells during initialisation.");
    add_field(u, S_HEUR, "Init moderator weight", R_DOUBLE, TGT_SETTINGS, SO(init_moderator_weight), 0, 1e6, 0.025, 0, "Relative weight of moderators during initialisation.");
    add_field(u, S_HEUR, "MGA novelty weight", R_DOUBLE, TGT_SETTINGS, SO(mga_novelty_weight), 0, 1, 0.05, HB(HEURISTIC_MGA), "Parent selection weight of layout novelty (fitness gets the rest).");
    add_field(u, S_HEUR, "SA target acceptance", R_DOUBLE, TGT_SETTINGS, SO(sa_target_acceptance), 0.01, 0.99, 0.01, HB(HEURISTIC_SA), "Acceptance rate the temperature controller aims for.");
    add_field(u, S_HEUR, "SA calibration samples", R_INT, TGT_SETTINGS, SO(sa_calibration_samples), (double)FISSION_SA_OPERATORS, FISSION_SA_MAX_CALIBRATION_SAMPLES, 4, HB(HEURISTIC_SA), "Proposals used to calibrate the initial temperature.");
    add_field(u, S_HEUR, "SA acceptance window", R_INT, TGT_SETTINGS, SO(sa_acceptance_window), FISSION_SA_MIN_ACCEPTANCE_WINDOW, FISSION_SA_MAX_ACCEPTANCE_WINDOW, 16, HB(HEURISTIC_SA), "Proposals per acceptance-rate controller window.");
    add_field(u, S_HEUR, "Tabu candidates", R_INT, TGT_SETTINGS, SO(tabu_candidates), 1, FISSION_TABU_MAX_CANDIDATES, 1, HB(HEURISTIC_TABU), "Candidates evaluated per tabu step.");
    add_field(u, S_HEUR, "Tabu min tenure", R_INT, TGT_SETTINGS, SO(tabu_min_tenure), 1, 1024, 1, HB(HEURISTIC_TABU), "Shortest randomised tabu tenure.");
    add_field(u, S_HEUR, "Tabu max tenure", R_INT, TGT_SETTINGS, SO(tabu_max_tenure), 1, 1024, 1, HB(HEURISTIC_TABU), "Longest randomised tabu tenure (>= min).");

    if (u->edit.algorithm == ALGORITHM_PRE_OVERHAUL) {
        add_section(u, S_COOL, "Cooling rates (H/t)");
        add_field(u, S_COOL, "Cooling preset", R_COOL, TGT_SETTINGS, 0, 0, 0, 0, 0, "Left/Right cycles default, e2e, po3; individual rates can be edited below.");
        for (int t = 0; t < TILE_CELL; ++t) {
            add_field(u, S_COOL, pre_overhaul_tile_display_name(t), R_DOUBLE, TGT_SETTINGS, SO(cooling_rates) + (size_t)t * sizeof(double), 0, 1e12, 0, 0, "Cooling rate of this cooler in H/t.");
            u->rows[u->row_n - 1].tile = t;
        }
    }

    add_section(u, S_LIMITS, "Block limits");
    if (u->edit.algorithm == ALGORITHM_OVERHAUL) {
        for (int t = 0; t < OV_AIR; ++t) {
            const char *name = overhaul_tile_display_name(t);
            add_field(u, S_LIMITS, name ? name : "Block", R_INT, TGT_SETTINGS,
                SO(limit) + (size_t)t * sizeof(int), -1, 1e9, 1, 0, "Maximum physical block count: inf = unlimited, 0 = disabled.");
            u->rows[u->row_n - 1].tile = t;
            u->rows[u->row_n - 1].unlimited = true;
        }
    } else {
        for (int t = 0; t < TILE_COUNT; ++t) {
            add_field(u, S_LIMITS, pre_overhaul_tile_display_name(t), R_INT, TGT_SETTINGS, SO(limit) + (size_t)t * sizeof(int), -1, 1e9, 1, 0, "Max physical blocks: inf = unlimited, 0 = never used.");
            u->rows[u->row_n - 1].tile = t;
            u->rows[u->row_n - 1].unlimited = true;
        }
    }
#undef SO
#undef RO
}

static void build_vis(Ui *u);
static bool run_active(const Ui *u);

static void rebuild_rows_for_fuel(Ui *u, int fuel_index) {
    u->row_n = 0;
    build_rows(u);
    u->expanded[S_CORE] = true;
    u->scroll = 0;
    u->sel = 1;
    if (u->edit.algorithm == ALGORITHM_OVERHAUL) {
        for (size_t i = 0; i < u->row_n; ++i) {
            const Row *row = &u->rows[i];
            if (row->kind == R_ACTION && row->action == A_REMOVE_FUEL &&
                row->offset == (size_t)fuel_index) {
                u->sel = i;
                break;
            }
        }
    }
    build_vis(u);
    u->dirty = true;
}

static OverhaulFuel default_overhaul_fuel(void) {
    return (OverhaulFuel){
        .efficiency = 1.25, .limit = -1, .criticality = 234, .heat = 40,
        .self_priming = false
    };
}

static void add_overhaul_fuel(Ui *u, const OverhaulFuel *fuel, const char *preset_name) {
    if (run_active(u)) {
        set_msg(u, true, "Stop the active run before changing Overhaul fuels.");
        return;
    }
    if (u->edit.algorithm != ALGORITHM_OVERHAUL) return;
    const int count = u->edit.overhaul_fuel_count;
    if (count >= FISSION_MAX_OVERHAUL_FUELS) {
        set_msg(u, true, "The Overhaul engine supports at most %d fuels.", FISSION_MAX_OVERHAUL_FUELS);
        return;
    }
    const OverhaulFuel value = fuel ? *fuel : default_overhaul_fuel();
    u->edit.overhaul_fuels[count] = value;
    u->edit_default.overhaul_fuels[count] = value;
    u->edit.overhaul_fuel_count = count + 1;
    u->edit_default.overhaul_fuel_count = count + 1;
    rebuild_rows_for_fuel(u, count);
    if (preset_name && preset_name[0])
        set_msg(u, false, "Added preset %s as fuel %d.", preset_name, count);
    else
        set_msg(u, false, "Added fuel %d with default values.", count);
}

static void remove_overhaul_fuel(Ui *u, size_t fuel_index) {
    if (run_active(u)) {
        set_msg(u, true, "Stop the active run before changing Overhaul fuels.");
        return;
    }
    const int count = u->edit.overhaul_fuel_count;
    if (fuel_index >= (size_t)count) return;
    if (count <= 1) {
        set_msg(u, true, "At least one Overhaul fuel must remain configured.");
        return;
    }
    const size_t remaining = (size_t)count - fuel_index - 1U;
    if (remaining) {
        memmove(&u->edit.overhaul_fuels[fuel_index], &u->edit.overhaul_fuels[fuel_index + 1U],
            remaining * sizeof(OverhaulFuel));
        memmove(&u->edit_default.overhaul_fuels[fuel_index], &u->edit_default.overhaul_fuels[fuel_index + 1U],
            remaining * sizeof(OverhaulFuel));
    }
    memset(&u->edit.overhaul_fuels[count - 1], 0, sizeof(OverhaulFuel));
    memset(&u->edit_default.overhaul_fuels[count - 1], 0, sizeof(OverhaulFuel));
    u->edit.overhaul_fuel_count = count - 1;
    u->edit_default.overhaul_fuel_count = count - 1;
    const int selected = fuel_index < (size_t)(count - 1) ? (int)fuel_index : count - 2;
    rebuild_rows_for_fuel(u, selected);
    set_msg(u, false, "Removed fuel %zu.", fuel_index);
}

static void build_vis(Ui *u) {
    u->vis_n = 0;
    for (size_t i = 0; i < u->row_n; ++i)
        if (u->rows[i].kind == R_SECTION || u->expanded[u->rows[i].section]) u->vis[u->vis_n++] = i;
}

static bool run_active(const Ui *u) {
    return u->state == RUN_RUNNING || u->state == RUN_PAUSED;
}

static bool power_switch_available(const Ui *u) {
    if (!u->opt_alive || !run_active(u) || !u->run_settings ||
        u->run_settings->algorithm != ALGORITHM_PRE_OVERHAUL ||
        u->run_settings->goal != GOAL_EFFICIENCY) return false;
    return !opt_get_status(u->opt).power_mode;
}

static bool row_locked(const Ui *u, const Row *r) {
    return run_active(u) && !r->live && r->kind != R_SECTION && r->kind != R_ACTION;
}

static void *row_ptr(Ui *u, const Row *r) {
    void *base = r->target == TGT_RUN ? (void *)&u->run :
        (run_active(u) ? (void *)u->run_settings : (void *)&u->edit);
    return (char *)base + r->offset;
}

static double row_get(Ui *u, const Row *r) {
    void *p = row_ptr(u, r);
    if (r->kind == R_BOOL) {
        bool b;
        memcpy(&b, p, sizeof(b));
        return b ? 1.0 : 0.0;
    }
    if (r->kind == R_INT || r->kind == R_ENUM) {
        int v;
        memcpy(&v, p, sizeof(v));
        return v;
    }
    double d = 0.0;
    memcpy(&d, p, sizeof(d));
    return d;
}

static void row_set(Ui *u, const Row *r, double v) {
    void *p = row_ptr(u, r);
    if (r->kind == R_BOOL) {
        const bool b = v != 0.0;
        memcpy(p, &b, sizeof(b));
    } else if (r->kind == R_INT || r->kind == R_ENUM) {
        const int i = (int)v;
        memcpy(p, &i, sizeof(i));
    } else {
        memcpy(p, &v, sizeof(v));
    }
}

static double canon(double v) {
    char b[48];
    (void)snprintf(b, sizeof(b), "%.10g", v);
    return strtod(b, nullptr);
}

static double nice_step(double v) {
    v = fabs(v);
    if (v == 0.0) return 1.0;
    const double p = pow(10.0, floor(log10(v)) - 1.0);
    return p < 0.01 ? 0.01 : p;
}

static int fuel_index(const Settings *s) {
    for (size_t i = 0; i < fuel_preset_count(); ++i) {
        double p = 0.0, h = 0.0;
        (void)fuel_preset_at(i, &p, &h);
        if (p == s->fuel_base_power && h == s->fuel_base_heat) return (int)i;
    }
    return -1;
}

static int cool_index(const Settings *s) {
    for (size_t i = 0; i < cooling_preset_count(); ++i) {
        const double *rates = nullptr;
        (void)cooling_preset_at(i, &rates);
        if (!memcmp(rates, s->cooling_rates, sizeof(s->cooling_rates))) return (int)i;
    }
    return -1;
}

static void apply_fuel(Settings *s, int index) {
    double p = 0.0, h = 0.0;
    if (fuel_preset_at((size_t)index, &p, &h)) {
        s->fuel_base_power = p;
        s->fuel_base_heat = h;
    }
}

static void apply_cool(Settings *s, int index) {
    const double *rates = nullptr;
    if (cooling_preset_at((size_t)index, &rates)) memcpy(s->cooling_rates, rates, sizeof(s->cooling_rates));
}

static int cycle_index(int current, int count, int delta) {
    if (current < 0) return delta > 0 ? 0 : count - 1;
    return ((current + delta) % count + count) % count;
}

static unsigned char preset_search_lower(unsigned char c) {
    return c >= 'A' && c <= 'Z' ? (unsigned char)(c - 'A' + 'a') : c;
}

static bool preset_name_contains(const char *name, const char *query) {
    if (!query[0]) return true;
    for (const char *start = name; *start; ++start) {
        const char *a = start, *b = query;
        while (*a && *b && preset_search_lower((unsigned char)*a) ==
                preset_search_lower((unsigned char)*b)) {
            ++a;
            ++b;
        }
        if (!*b) return true;
    }
    return false;
}

static size_t preset_search_count(const Ui *u) {
    return u->edit.algorithm == ALGORITHM_OVERHAUL ?
        OVERHAUL_FUEL_PRESET_COUNT : fuel_preset_count();
}

static const char *preset_search_name(const Ui *u, size_t index) {
    if (u->edit.algorithm == ALGORITHM_OVERHAUL)
        return index < OVERHAUL_FUEL_PRESET_COUNT ? overhaul_fuel_presets[index].name : nullptr;
    return fuel_preset_at(index, nullptr, nullptr);
}

static size_t preset_search_match_count(const Ui *u) {
    const size_t count = preset_search_count(u);
    size_t matches = 0;
    for (size_t i = 0; i < count; ++i)
        if (preset_name_contains(preset_search_name(u, i), u->ebuf)) ++matches;
    return matches;
}

static const char *preset_search_match_at(const Ui *u, size_t match_index,
        size_t *preset_index) {
    const size_t count = preset_search_count(u);
    size_t match = 0;
    for (size_t i = 0; i < count; ++i) {
        const char *name = preset_search_name(u, i);
        if (!preset_name_contains(name, u->ebuf)) continue;
        if (match++ == match_index) {
            if (preset_index) *preset_index = i;
            return name;
        }
    }
    return nullptr;
}

static void preset_search_open(Ui *u, const Row *r) {
    if (row_locked(u, r)) {
        set_msg(u, true, "Stop the active run before changing fuel presets.");
        return;
    }
    u->preset_search = true;
    if (u->edit.algorithm == ALGORITHM_OVERHAUL) {
        u->preset_search_selected = u->overhaul_preset_index % OVERHAUL_FUEL_PRESET_COUNT;
    } else {
        const int current = fuel_index(&u->edit);
        u->preset_search_selected = current >= 0 ? (size_t)current : 0U;
    }
    u->elen = 0;
    u->ebuf[0] = '\0';
    u->view = 0;
    u->dirty = true;
}

static bool preset_search_apply(Ui *u) {
    size_t index = 0;
    const char *name = preset_search_match_at(u, u->preset_search_selected, &index);
    if (!name) {
        set_msg(u, true, "No fuel presets match '%s'.", u->ebuf);
        return false;
    }
    if (u->edit.algorithm == ALGORITHM_OVERHAUL) {
        const OverhaulFuelPreset *preset = &overhaul_fuel_presets[index];
        const OverhaulFuel fuel = {
            .efficiency = preset->efficiency, .limit = -1,
            .criticality = preset->criticality, .heat = preset->heat,
            .self_priming = preset->self_priming
        };
        const int before = u->edit.overhaul_fuel_count;
        add_overhaul_fuel(u, &fuel, preset->name);
        if (u->edit.overhaul_fuel_count == before) return false;
    } else {
        char error[96];
        if (settings_set_fuel_type(&u->edit, name, error, sizeof(error))) {
            set_msg(u, true, "Unable to select fuel preset '%s'.", name);
            return false;
        }
        set_msg(u, false, "Selected fuel preset %s.", name);
        u->dirty = true;
    }
    u->preset_search = false;
    u->elen = 0;
    u->ebuf[0] = '\0';
    return true;
}

static void handle_preset_search_key(Ui *u, int k) {
    const size_t matches = preset_search_match_count(u);
    if (k == K_ENTER) {
        (void)preset_search_apply(u);
    } else if (k == K_ESC || k == K_CTRL_C) {
        u->preset_search = false;
        u->elen = 0;
        u->ebuf[0] = '\0';
    } else if (k == K_BACKSPACE) {
        if (u->elen) u->ebuf[--u->elen] = '\0';
        u->preset_search_selected = 0;
    } else if (k == K_DEL || k == K_CTRL_U) {
        u->elen = 0;
        u->ebuf[0] = '\0';
        u->preset_search_selected = 0;
    } else if (k == K_UP || k == K_DOWN) {
        if (matches) {
            if (k == K_UP)
                u->preset_search_selected = u->preset_search_selected ?
                    u->preset_search_selected - 1 : matches - 1;
            else
                u->preset_search_selected = (u->preset_search_selected + 1) % matches;
        }
    } else if (k == K_HOME) {
        u->preset_search_selected = 0;
    } else if (k == K_END && matches) {
        u->preset_search_selected = matches - 1;
    } else if (k >= 0x20 && k < 0x7f && u->elen + 1 < sizeof(u->ebuf)) {
        u->ebuf[u->elen++] = (char)k;
        u->ebuf[u->elen] = '\0';
        u->preset_search_selected = 0;
    }
    const size_t updated_matches = preset_search_match_count(u);
    if (updated_matches && u->preset_search_selected >= updated_matches)
        u->preset_search_selected = updated_matches - 1;
    u->dirty = true;
}

static void row_value_text(Ui *u, const Row *r, char *buf, size_t n) {
    switch (r->kind) {
        case R_BOOL: (void)snprintf(buf, n, row_get(u, r) != 0.0 ? "[x]" : "[ ]"); break;
        case R_ENUM: {
            const int v = (int)row_get(u, r);
            (void)snprintf(buf, n, "< %s >", v >= 0 && v < r->label_count ? r->labels[v] : "?");
            break;
        }
        case R_INT: {
            const int v = (int)row_get(u, r);
            if (r->unlimited && v < 0) (void)snprintf(buf, n, "< inf >");
            else (void)snprintf(buf, n, "< %d >", v);
            break;
        }
        case R_DOUBLE: {
            const double v = row_get(u, r);
            if (r->zero_off && v == 0.0) (void)snprintf(buf, n, "< off >");
            else (void)snprintf(buf, n, "< %.10g >", v);
            break;
        }
        case R_U64: (void)snprintf(buf, n, "< %" PRIu64 " >", u->run.seed); break;
        case R_FUEL: {
            const int i = fuel_index(&u->edit);
            (void)snprintf(buf, n, "< %s >", i < 0 ? "custom" : fuel_preset_at((size_t)i, nullptr, nullptr));
            break;
        }
        case R_COOL: {
            const int i = cool_index(&u->edit);
            (void)snprintf(buf, n, "< %s >", i < 0 ? "custom" : cooling_preset_at((size_t)i, nullptr));
            break;
        }
        case R_OV_FUEL_PRESET: {
            const OverhaulFuelPreset *preset = &overhaul_fuel_presets[
                u->overhaul_preset_index % OVERHAUL_FUEL_PRESET_COUNT];
            (void)snprintf(buf, n, "< %s %.0f%% H%d N%d%s >",
                preset->name, preset->efficiency * 100.0, preset->heat,
                preset->criticality, preset->self_priming ? " SP" : "");
            break;
        }
        default: buf[0] = '\0';
    }
}

static void row_adjust(Ui *u, const Row *r, int dir, int mult) {
    if (row_locked(u, r)) {
        set_msg(u, true, "Locked while a run is active: stop it (s) to edit this option.");
        return;
    }
    switch (r->kind) {
        case R_BOOL: row_set(u, r, row_get(u, r) != 0.0 ? 0.0 : 1.0); break;
        case R_ENUM: row_set(u, r, (double)cycle_index((int)row_get(u, r), r->label_count, dir)); break;
        case R_INT: {
            double v = row_get(u, r) + (double)(dir * mult) * r->step;
            if (v < r->min) v = r->min;
            if (v > r->max) v = r->max;
            row_set(u, r, v);
            break;
        }
        case R_DOUBLE: {
            const double cur = row_get(u, r);
            const double step = r->step > 0.0 ? r->step : nice_step(cur);
            double v = canon(cur + (double)(dir * mult) * step);
            if (v < r->min) v = r->min;
            if (v > r->max) v = r->max;
            row_set(u, r, v);
            break;
        }
        case R_U64: {
            const uint64_t delta = (uint64_t)mult;
            if (dir > 0) u->run.seed = u->run.seed > UINT64_MAX - delta ? UINT64_MAX : u->run.seed + delta;
            else u->run.seed = u->run.seed < delta ? 0 : u->run.seed - delta;
            break;
        }
        case R_FUEL: {
            const int count = (int)fuel_preset_count();
            const int cur = fuel_index(&u->edit);
            apply_fuel(&u->edit, cycle_index(cur, count, cur < 0 ? dir : dir * mult));
            break;
        }
        case R_COOL: apply_cool(&u->edit, cycle_index(cool_index(&u->edit), (int)cooling_preset_count(), dir)); break;
        case R_OV_FUEL_PRESET:
            u->overhaul_preset_index = (size_t)cycle_index((int)u->overhaul_preset_index,
                (int)OVERHAUL_FUEL_PRESET_COUNT, dir * mult);
            break;
        default: break;
    }
    u->dirty = true;
}

static bool row_commit(Ui *u, const Row *r, const char *text) {
    char *end = nullptr;
    char err[96];
    if (r->kind == R_FUEL) {
        if (settings_set_fuel_type(&u->edit, text, err, sizeof(err))) {
            set_msg(u, true, "Unknown fuel preset '%s' (use Left/Right to browse).", text);
            return false;
        }
        return true;
    }
    if (r->kind == R_COOL) {
        if (!strcasecmp(text, "custom") || settings_set_cooling_preset(&u->edit, text, err, sizeof(err))) {
            set_msg(u, true, "Unknown cooling preset '%s' (default, e2e, po3).", text);
            return false;
        }
        return true;
    }
    if (r->kind == R_U64) {
        for (const char *p = text; *p; ++p)
            if (*p < '0' || *p > '9') {
                set_msg(u, true, "Seed must be a decimal unsigned 64-bit integer.");
                return false;
            }
        errno = 0;
        const unsigned long long v = strtoull(text, &end, 10);
        if (errno == ERANGE || end == text || *end) {
            set_msg(u, true, "Seed out of range.");
            return false;
        }
        u->run.seed = (uint64_t)v;
        return true;
    }
    double v;
    if (r->unlimited && (!strcasecmp(text, "inf") || !strcasecmp(text, "u") || !strcasecmp(text, "unlimited"))) {
        v = -1.0;
    } else if (r->zero_off && !strcasecmp(text, "off")) {
        v = 0.0;
    } else {
        errno = 0;
        v = strtod(text, &end);
        if (errno || end == text || *end || !isfinite(v)) {
            set_msg(u, true, "'%s' is not a valid number.", text);
            return false;
        }
        if (r->kind == R_INT) v = floor(v);
    }
    if (v < r->min || v > r->max) {
        set_msg(u, true, "Value must be between %.10g and %.10g.", r->min, r->max);
        return false;
    }
    row_set(u, r, v);
    return true;
}

static void row_reset(Ui *u, const Row *r) {
    if (row_locked(u, r)) {
        set_msg(u, true, "Locked while a run is active: stop it (s) to edit this option.");
        return;
    }
    if (r->kind == R_FUEL) {
        u->edit.fuel_base_power = u->edit_default.fuel_base_power;
        u->edit.fuel_base_heat = u->edit_default.fuel_base_heat;
    } else if (r->kind == R_OV_FUEL_PRESET) {
        u->overhaul_preset_index = 0;
    } else if (r->kind == R_COOL) {
        memcpy(u->edit.cooling_rates, u->edit_default.cooling_rates, sizeof(u->edit.cooling_rates));
    } else if (r->kind != R_SECTION && r->kind != R_ACTION) {
        const size_t size = r->kind == R_BOOL ? sizeof(bool) : r->kind == R_DOUBLE ? sizeof(double)
            : r->kind == R_U64 ? sizeof(uint64_t) : sizeof(int);
        const void *src = (const char *)(r->target == TGT_RUN ? (const void *)&u->run_default : (const void *)&u->edit_default) + r->offset;
        memcpy(row_ptr(u, r), src, size);
    }
    u->dirty = true;
}

static void reset_all_options(Ui *u) {
    if (run_active(u)) {
        set_msg(u, true, "Stop the active run before resetting all options.");
        return;
    }
    u->edit = u->all_default;
    u->edit_default = u->all_default;
    u->overhaul_preset_index = 0;
    rebuild_rows_for_fuel(u, 0);
    u->run = u->all_run_default;
    u->run_default = u->all_run_default;
    u->editing = false;
    u->preset_search = false;
    u->preset_search_selected = 0;
    u->elen = 0;
    u->ebuf[0] = '\0';
    if (ui_preferences_save(&u->edit, &u->run))
        set_msg(u, true, "Options reset, but saved preferences could not be written.");
    else
        set_msg(u, false, "All UI options reset to defaults.");
}

static void draw_all(Ui *u);

static double objective_value(const Settings *s, const Evaluation *v, const char **label, const char **unit) {
    switch (s->goal) {
        case GOAL_BREEDER: *label = "Fuel use rate"; *unit = "x"; return v->avg_breed;
        case GOAL_EFFICIENCY: *label = "Efficiency"; *unit = "%"; return v->efficiency * 100.0;
        case GOAL_IRRADIATION: *label = "Irradiator flux"; *unit = "N"; return (double)v->irradiator_flux;
        case GOAL_POWER:
            *label = s->algorithm == ALGORITHM_OVERHAUL ? "Output" : "Average power";
            *unit = s->algorithm == ALGORITHM_OVERHAUL ? "mB/t" : "RF/t";
            return v->avg_power;
    }
    *label = "Unknown objective";
    *unit = "";
    return 0.0;
}

static double elapsed_now(const Ui *u) {
    return u->state == RUN_RUNNING ? u->elapsed + (runtime_monotonic_seconds() - u->seg_start) : u->elapsed;
}

static void history_reset(Ui *u) {
    u->hist_n = 0;
    u->hist_dt = 0.25;
    u->hist_next = 0.0;
    u->last_loss = NAN;
    u->eps = 0.0;
    u->eps_time = runtime_monotonic_seconds();
    u->eps_evals = u->opt_alive ? opt_get_status(u->opt).total_evaluations : 0U;
}

static void history_sample(Ui *u) {
    if (!u->opt_alive || u->state != RUN_RUNNING) return;
    const double t = elapsed_now(u);
    if (t < u->hist_next) return;
    const char *l, *un;
    if (u->hist_n == HIST_CAP) {
        for (size_t i = 0; i < HIST_CAP / 2; ++i) u->hist[i] = u->hist[2 * i + 1];
        u->hist_n = HIST_CAP / 2;
        u->hist_dt *= 2.0;
    }
    const OptStatus status = opt_get_status(u->opt);
    u->hist[u->hist_n++] = objective_value(u->run_settings, &status.best->value, &l, &un);
    u->hist_next = t + u->hist_dt;
}

static void eps_update(Ui *u) {
    const double now = runtime_monotonic_seconds();
    if (now - u->eps_time < 0.5) return;
    const uint64_t evaluations = opt_get_status(u->opt).total_evaluations;
    u->eps = (double)(evaluations - u->eps_evals) / (now - u->eps_time);
    u->eps_time = now;
    u->eps_evals = evaluations;
}

static void save_checkpoint(Ui *u) {
    char err[512];
    u->ck_saved = false;
    if (checkpoint_save(u->env->state_path, u->opt, u->run_settings, err, sizeof(err))) {
        set_msg(u, true, "Checkpoint failed: %s", err);
        return;
    }
    u->ck_saved = true;
}

static void finish_run(Ui *u, const char *reason, int status) {
    if (u->state == RUN_RUNNING) u->elapsed += runtime_monotonic_seconds() - u->seg_start;
    u->state = RUN_DONE;
    u->done_reason = reason;
    if (status) u->exit_status = status;
    u->view = 0;
    if (u->opt_alive) save_checkpoint(u);
    if (u->ck_saved) set_msg(u, status != 0, "Run stopped (%s). Checkpoint saved to %s.", reason, u->env->state_path);
    u->dirty = true;
}

static void start_run(Ui *u) {
    char err[512];
    if (settings_validate(&u->edit, err, sizeof(err))) {
        set_msg(u, true, "Invalid settings: %s", err);
        return;
    }
    set_msg(u, false, "Initialising optimizer...");
    draw_all(u);
    if (u->opt_alive) {
        if (!u->ck_saved && u->state != RUN_IDLE) save_checkpoint(u);
        opt_destroy(u->opt);
        u->opt_alive = false;
    }
    *u->run_settings = u->edit;
    char gerr[256] = "";
    if (opt_init_heuristic_with_gpu(&u->opt, u->run_settings, u->run.seed,
            u->run.heuristic, u->run.use_gpu, gerr, sizeof(gerr))) {
        u->state = RUN_IDLE;
        set_msg(u, true, "Failed to initialise the optimizer (check the settings and available memory).");
        return;
    }
    u->opt_alive = true;
    u->ck_saved = false;
    u->done_reason = nullptr;
    u->elapsed = 0.0;
    u->seg_start = runtime_monotonic_seconds();
    u->state = RUN_RUNNING;
    u->layer_page = 0;
    u->view = 1;
    history_reset(u);
    if (u->run.use_gpu && gerr[0]) set_msg(u, true, "GPU unavailable (%s); using the CPU evaluator.", gerr);
    else set_msg(u, false, "Run started.");
}

static void pause_toggle(Ui *u) {
    if (u->state == RUN_RUNNING) {
        u->elapsed += runtime_monotonic_seconds() - u->seg_start;
        u->state = RUN_PAUSED;
        set_msg(u, false, "Paused. Press r to resume, s to stop.");
    } else if (u->state == RUN_PAUSED) {
        u->seg_start = runtime_monotonic_seconds();
        u->state = RUN_RUNNING;
        u->eps_time = u->seg_start;
        u->eps_evals = opt_get_status(u->opt).total_evaluations;
        set_msg(u, false, "Resumed.");
    }
    u->dirty = true;
}

static void continue_run(Ui *u) {
    if (u->state != RUN_DONE || !u->opt_alive || (u->done_reason && !strcmp(u->done_reason, "optimizer error"))) {
        set_msg(u, true, "Nothing to continue: finish or start a run first.");
        return;
    }
    if (u->run.timeout_seconds > 0.0 && u->elapsed >= u->run.timeout_seconds) {
        set_msg(u, true, "The timeout is already reached: raise it (or set it to off) before continuing.");
        return;
    }
    if (u->run.oom_mib > 0.0 && runtime_current_rss_mib() >= u->run.oom_mib) {
        set_msg(u, true, "The RSS cap is already reached: raise it (or set it to off) before continuing.");
        return;
    }
    u->state = RUN_RUNNING;
    u->ck_saved = false;
    u->done_reason = nullptr;
    u->seg_start = runtime_monotonic_seconds();
    u->eps_time = u->seg_start;
    u->eps_evals = opt_get_status(u->opt).total_evaluations;
    u->view = 1;
    set_msg(u, false, "Continuing the finished run (raise timeout / RSS cap if they were the stop reason).");
}

static void action_run(Ui *u) {
    if (run_active(u)) pause_toggle(u);
    else start_run(u);
}

static void action_stop(Ui *u) {
    if (run_active(u)) finish_run(u, "UI stop", 0);
    else set_msg(u, true, "No active run.");
}

static void action_quit(Ui *u) {
    if (run_active(u)) finish_run(u, "UI quit", 0);
    u->quit = true;
}

static void action_power(Ui *u) {
    if (!power_switch_available(u)) {
        set_msg(u, true, "Power switch requires an active pre-overhaul efficiency run and can be used only once.");
        return;
    }
    if (opt_switch_to_power(u->opt, u->run_settings)) {
        set_msg(u, true, "Could not switch the optimiser to power mode.");
        return;
    }
    u->edit.goal = GOAL_POWER;
    history_reset(u);
    const OptStatus status = opt_get_status(u->opt);
    set_msg(u, false, "Power objective enabled; efficiency must remain at least %.4f%%.",
        status.efficiency_floor * 100.0);
}

static const char *const save_names[15] = {
    "Water", "Redstone", "Quartz", "Gold", "Glowstone", "Lapis", "Diamond", "Helium",
    "Enderium", "Cryotheum", "Iron", "Emerald", "Copper", "Tin", "Magnesium"
};

static void action_save_json(Ui *u) {
    if (!u->opt_alive) {
        set_msg(u, true, "No design to export yet: start a run first.");
        return;
    }
    if (u->run_settings->algorithm == ALGORITHM_OVERHAUL) {
        set_msg(u, true, "Overhaul export is not available from the terminal UI yet.");
        return;
    }
    const Settings *s = u->run_settings;
    const OptStatus status = opt_get_status(u->opt);
    const int *state = status.best->state;
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;
    size_t blocks = 0;
    for (size_t i = 0; i < volume; ++i) if (state[i] != TILE_AIR) ++blocks;
    if (!blocks) {
        set_msg(u, true, "The best design is still empty; nothing to export.");
        return;
    }
    FILE *f = fopen(u->env->json_path, "w");
    if (!f) {
        set_msg(u, true, "Cannot write %s: %s", u->env->json_path, strerror(errno));
        return;
    }
    (void)fprintf(f, "{\"UsedFuel\":{\"name\":\"\",\"FuelTime\":0.0,\"BasePower\":%.10g,\"BaseHeat\":%.10g},"
        "\"SaveVersion\":{\"Major\":1,\"Minor\":2,\"Build\":24,\"Revision\":0,\"MajorRevision\":0,\"MinorRevision\":0},"
        "\"InteriorDimensions\":{\"X\":%d,\"Y\":%d,\"Z\":%d},\"CompressedReactor\":{",
        s->fuel_base_power, s->fuel_base_heat, s->size_x, s->size_y, s->size_z);
    bool first_type = true;
    for (int t = 0; t < TILE_COUNT; ++t) {
        char name[40];
        if (t < TILE_ACTIVE_BASE) (void)snprintf(name, sizeof(name), "%s", save_names[t]);
        else if (t < TILE_CELL) (void)snprintf(name, sizeof(name), "Active %s", save_names[t - TILE_ACTIVE_BASE]);
        else (void)snprintf(name, sizeof(name), "%s", t == TILE_CELL ? "FuelCell" : "Graphite");
        bool first_pos = true;
        for (int x = 0; x < s->size_x; ++x)
            for (int y = 0; y < s->size_y; ++y)
                for (int z = 0; z < s->size_z; ++z) {
                    if (state[state_index(s, x, y, z)] != t) continue;
                    if (first_pos) (void)fprintf(f, "%s\"%s\":[", first_type ? "" : ",", name);
                    (void)fprintf(f, "%s{\"X\":%d,\"Y\":%d,\"Z\":%d}", first_pos ? "" : ",", x + 1, y + 1, z + 1);
                    first_pos = first_type = false;
                }
        if (!first_pos) (void)fputc(']', f);
    }
    (void)fputs("}}\n", f);
    if (fclose(f) == EOF) set_msg(u, true, "Error while writing %s.", u->env->json_path);
    else set_msg(u, false, "Saved %zu blocks to %s.", blocks, u->env->json_path);
}

static void run_slice(Ui *u) {
    const double slice_start = runtime_monotonic_seconds();
    for (;;) {
        double loss = NAN;
        if (opt_step(u->opt, &loss)) {
            finish_run(u, "optimizer error", 1);
            return;
        }
        if (isfinite(loss)) u->last_loss = loss;
        const double now = runtime_monotonic_seconds();
        if (*u->env->stop_signal) return;
        if (u->run.timeout_seconds > 0.0 && u->elapsed + (now - u->seg_start) >= u->run.timeout_seconds) {
            finish_run(u, "timeout", 0);
            return;
        }
        if (u->run.oom_mib > 0.0 && runtime_current_rss_mib() >= u->run.oom_mib) {
            finish_run(u, "OOM limit", 0);
            return;
        }
        if (now - slice_start >= 0.04) return;
    }
}

static void draw_row(Ui *u, const Row *r, int x, int y, int w, bool sel) {
    Screen *s = &u->scr;
    const bool action_unavailable = r->kind == R_ACTION &&
        ((run_active(u) && (r->action == A_ADD_FUEL || r->action == A_REMOVE_FUEL)) ||
         (r->action == A_ADD_FUEL && u->edit.overhaul_fuel_count >= FISSION_MAX_OVERHAUL_FUELS) ||
         (r->action == A_REMOVE_FUEL && u->edit.overhaul_fuel_count <= 1) ||
         (r->action == A_POWER && !power_switch_available(u)));
    const bool dim = row_locked(u, r) || action_unavailable ||
        (r->relevant && !(r->relevant & HB(u->run.heuristic)));
    Style base = dim ? ST_DIM : ST_NORMAL;
    if (sel) base.attr |= ATTR_REV;
    scr_fill(s, x, y, w, 1, base);
    if (r->kind == R_SECTION) {
        Style st = ST_HEAD;
        if (sel) st.attr |= ATTR_REV;
        scr_printf(s, x + 1, y, st, "%s %s", u->expanded[r->section] ? "[-]" : "[+]", r->label);
        return;
    }
    int lx = x + 1;
    if (r->tile >= 0) {
        const bool overhaul = u->edit.algorithm == ALGORITHM_OVERHAUL;
        char code_buf[4] = {0};
        const char *code = overhaul ? overhaul_ui_code(r->tile, code_buf) :
            (r->tile >= 0 && r->tile <= TILE_AIR ? pre_overhaul_tile_code(r->tile) : "?? ");
        scr_text(s, lx, y, code, overhaul ? overhaul_tile_style(r->tile) : tile_style(r->tile));
        lx += 3;
    }
    if (r->kind == R_ACTION) {
        const char *label = r->label;
        if (r->action == A_RUN)
            label = u->state == RUN_RUNNING ? "Pause" : u->state == RUN_PAUSED ? "Resume" : u->opt_alive ? "Run (new)" : "Run";
        else if (r->action == A_POWER && u->opt_alive && opt_get_status(u->opt).power_mode)
            label = "Power mode active (efficiency floor set)";
        scr_printf(s, lx, y, base, "[ %s ]", label);
        return;
    }
    scr_text(s, lx, y, r->label, base);
    char val[64];
    Style vs = base;
    if (sel && u->editing) {
        (void)snprintf(val, sizeof(val), "[%s_]", u->ebuf);
        vs.attr |= ATTR_BOLD;
    } else {
        row_value_text(u, r, val, sizeof(val));
    }
    scr_text(s, x + w - text_width(val) - 1, y, val, vs);
}

static void draw_preset_search(Ui *u, int px, int py, int pw, int ph, int selected_y) {
    Screen *s = &u->scr;
    const int popup_w = pw - 2;
    int popup_h_limit = ph - 2;
    if (popup_w < 16 || popup_h_limit < 4) return;
    if (popup_h_limit > 11) popup_h_limit = 11;

    const size_t matches = preset_search_match_count(u);
    const size_t max_items = (size_t)(popup_h_limit - 3);
    const size_t visible = matches ? (matches < max_items ? matches : max_items) : 1U;
    const int popup_h = (int)visible + 3;
    const int popup_x = px + 1;
    int popup_y = selected_y + 1;
    if (popup_y + popup_h > py + ph - 1) popup_y = selected_y - popup_h;
    if (popup_y < py + 1) popup_y = py + 1;
    if (popup_y + popup_h > py + ph - 1) popup_y = py + ph - 1 - popup_h;

    size_t first = 0;
    if (matches > visible && u->preset_search_selected >= visible)
        first = u->preset_search_selected - visible + 1U;

    scr_unclip(s);
    scr_fill(s, popup_x, popup_y, popup_w, popup_h, ST_NORMAL);
    scr_box(s, popup_x, popup_y, popup_w, popup_h, "Fuel preset search", ST_HEAD);
    scr_clip(s, popup_x + 1, popup_y + 1, popup_w - 2, popup_h - 2);
    scr_printf(s, popup_x + 2, popup_y + 1, ST_DIM, "Filter: %s_", u->ebuf);
    if (!matches) {
        scr_text(s, popup_x + 2, popup_y + 2, "No matching fuel presets", ST_WARN);
    } else {
        for (size_t i = 0; i < visible; ++i) {
            const size_t match_index = first + i;
            const char *name = preset_search_match_at(u, match_index, nullptr);
            Style style = ST_NORMAL;
            if (match_index == u->preset_search_selected) {
                style = ST_HEAD;
                style.attr |= ATTR_REV;
            }
            scr_fill(s, popup_x + 1, popup_y + 2 + (int)i, popup_w - 2, 1, style);
            scr_printf(s, popup_x + 2, popup_y + 2 + (int)i, style, "%s%s",
                match_index == u->preset_search_selected ? "> " : "  ", name ? name : "");
        }
    }
    scr_unclip(s);
}

static void draw_settings(Ui *u, int px, int py, int pw, int ph) {
    Screen *s = &u->scr;
    scr_box(s, px, py, pw, ph, run_active(u) ? "Settings (locked while running)" : "Settings", ST_DIM);
    const int x = px + 1, y = py + 1, w = pw - 2, h = ph - 2;
    build_vis(u);
    size_t selpos = 0;
    for (size_t i = 0; i < u->vis_n; ++i) if (u->vis[i] == u->sel) selpos = i;
    if (selpos < u->scroll) u->scroll = selpos;
    if (selpos >= u->scroll + (size_t)h) u->scroll = selpos - (size_t)h + 1;
    if (u->scroll + (size_t)h > u->vis_n) u->scroll = u->vis_n > (size_t)h ? u->vis_n - (size_t)h : 0;
    scr_clip(s, x, y, w, h);
    for (int i = 0; i < h; ++i) {
        const size_t pos = u->scroll + (size_t)i;
        if (pos >= u->vis_n) break;
        draw_row(u, &u->rows[u->vis[pos]], x, y + i, w, u->vis[pos] == u->sel);
    }
    scr_unclip(s);
    if (u->scroll > 0) scr_text(s, px + pw - 2, py, "^", ST_BOLD);
    if (u->scroll + (size_t)h < u->vis_n) scr_text(s, px + pw - 2, py + ph - 1, "v", ST_BOLD);
    if (u->preset_search)
        draw_preset_search(u, px, py, pw, ph, y + (int)(selpos - u->scroll));
}

typedef struct {
    int tile;
    size_t count;
} BlockCount;

static int cmp_blocks(const void *a, const void *b) {
    const BlockCount *x = a, *y = b;
    if (x->count != y->count) return x->count < y->count ? 1 : -1;
    return x->tile - y->tile;
}

static int draw_blocks(Screen *s, const Settings *settings, int x, int y, int w, int maxlines, const BlockCount *e, size_t n, size_t casing, bool draw) {
    int line = 0, cx = 0;
    for (size_t i = 0; i <= n; ++i) {
        char num[48];
        const bool is_casing = i == n;
        if (is_casing) (void)snprintf(num, sizeof(num), "Casing \xc3\x97%zu", casing);
        else (void)snprintf(num, sizeof(num), "\xc3\x97%zu", e[i].count);
        const int ew = (is_casing ? 0 : 2) + text_width(num);
        if (cx > 0 && cx + ew > w) {
            ++line;
            cx = 0;
        }
        if (line >= maxlines) return maxlines;
        if (draw) {
            if (!is_casing) {
                const bool overhaul = settings->algorithm == ALGORITHM_OVERHAUL;
                char code_buf[4] = {0};
                const char *code = overhaul ? overhaul_ui_code(e[i].tile, code_buf) :
                    (e[i].tile >= 0 && e[i].tile <= TILE_AIR ? pre_overhaul_tile_code(e[i].tile) : "?? ");
                scr_text(s, x + cx, y + line, code,
                    overhaul ? overhaul_tile_style(e[i].tile) : tile_style(e[i].tile));
            }
            scr_text(s, x + cx + (is_casing ? 0 : 2), y + line, num, ST_NORMAL);
        }
        cx += ew + 2;
    }
    return line + 1;
}

static void draw_layers(Ui *u, int x, int y, int w, int h, const Settings *s, const int *state) {
    Screen *sc = &u->scr;
    const int lw = s->size_z * 3 - 1, lh = s->size_x + 1;
    int across = (w + 2) / (lw + 2);
    if (across < 1) across = 1;
    int down = h / (lh + 1);
    if (down < 1) down = 1;
    const int per_page = across * down;
    const int pages = (s->size_y + per_page - 1) / per_page;
    u->layers_per_page = per_page;
    u->layer_pages = pages;
    if (u->layer_page >= pages) u->layer_page = pages - 1;
    if (u->layer_page < 0) u->layer_page = 0;
    const int first = u->layer_page * per_page;
    const int last = first + per_page < s->size_y ? first + per_page : s->size_y;
    scr_printf(sc, x, y, ST_HEAD, "Y layers %d-%d of %d", first + 1, last, s->size_y);
    scr_printf(sc, x + 22, y, ST_DIM, "X = rows, Z = columns%s", pages > 1 ? "  PgUp/PgDn: page" : "");
    for (int i = 0; first + i < last; ++i) {
        const int layer = first + i;
        const int ox = x + (i % across) * (lw + 2);
        const int oy = y + 1 + (i / across) * (lh + 1);
        scr_printf(sc, ox, oy, ST_BOLD, "Layer %d (y=%d)", layer + 1, layer);
        for (int row = 0; row < s->size_x && oy + 1 + row < y + h; ++row) {
            for (int column = 0; column < s->size_z && ox + column * 3 < x + w; ++column) {
                int tile = state ? state[state_index(s, row, layer, column)] : settings_tile_air(s);
                if (tile < 0 || tile >= TILE_STORAGE_COUNT) tile = settings_tile_air(s);
                if (s->algorithm == ALGORITHM_OVERHAUL) {
                    char code_buf[4] = {0};
                    const char *code = overhaul_ui_code(tile, code_buf);
                    scr_text(sc, ox + column * 3, oy + 1 + row, code,
                        overhaul_tile_style(tile));
                } else {
                    if (tile < 0 || tile > TILE_AIR) tile = TILE_AIR;
                    scr_text(sc, ox + column * 3, oy + 1 + row, pre_overhaul_tile_code(tile), tile_style(tile));
                }
            }
        }
    }
}

static void draw_metric(Screen *s, int x, int y, int w, const char *label, const char *val, const char *unit, Style vs) {
    const int uw = text_width(unit);
    scr_text(s, x, y, label, ST_DIM);
    scr_text(s, x + w - uw, y, unit, ST_DIM);
    scr_text(s, x + w - uw - 1 - text_width(val), y, val, vs);
}

static void draw_spark(Screen *s, int x, int y, int w, const char *label, const double *v, size_t n, const char *tail) {
    static const char *const blocks[8] = {
        "\xe2\x96\x81", "\xe2\x96\x82", "\xe2\x96\x83", "\xe2\x96\x84",
        "\xe2\x96\x85", "\xe2\x96\x86", "\xe2\x96\x87", "\xe2\x96\x88"
    };
    scr_printf(s, x, y, ST_DIM, "%-7s", label);
    const int tw = text_width(tail);
    scr_text(s, x + w - tw, y, tail, ST_NORMAL);
    const int gw = w - 8 - tw - 1;
    if (gw < 4 || !n) return;
    double lo = v[0], hi = v[0];
    for (size_t i = 1; i < n; ++i) {
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
    }
    const int cols = (size_t)gw < n ? gw : (int)n;
    for (int i = 0; i < cols; ++i) {
        const size_t idx = (size_t)gw < n ? (size_t)i * n / (size_t)gw : (size_t)i;
        int level = 0;
        if (hi > lo) level = (int)((v[idx] - lo) / (hi - lo) * 7.0 + 0.5);
        if (level < 0) level = 0;
        if (level > 7) level = 7;
        scr_text(s, x + 8 + i, y, blocks[level], ST_GOOD);
    }
}

static void draw_preview(Ui *u, int px, int py, int pw, int ph) {
    Screen *sc = &u->scr;
    scr_box(sc, px, py, pw, ph, u->opt_alive ? "Best design" : "Preview", ST_DIM);
    const int x = px + 1, y = py + 1, w = pw - 2, h = ph - 2;
    scr_clip(sc, x, y, w, h);
    const Settings *s = u->opt_alive ? u->run_settings : &u->edit;
    const OptStatus status = u->opt_alive ? opt_get_status(u->opt) : (OptStatus){};
    const Evaluation *v = status.best ? &status.best->value : nullptr;
    const int *state = status.best ? status.best->state : nullptr;
    const size_t volume = (size_t)s->size_x * (size_t)s->size_y * (size_t)s->size_z;

    size_t counts[TILE_AIR + 1] = {0};
    size_t total = 0;
    if (state)
        for (size_t i = 0; i < volume; ++i) {
            const int t = state[i];
            if (t >= 0 && t <= TILE_AIR) ++counts[t];
        }
    total = volume - counts[TILE_AIR];
    BlockCount entries[TILE_COUNT];
    size_t n_entries = 0;
    for (int t = 0; t < TILE_AIR; ++t)
        if (counts[t]) entries[n_entries++] = (BlockCount){t, counts[t]};
    qsort(entries, n_entries, sizeof(entries[0]), cmp_blocks);
    const size_t sxy = (size_t)s->size_x * (size_t)s->size_y, syz = (size_t)s->size_y * (size_t)s->size_z,
        szx = (size_t)s->size_z * (size_t)s->size_x;
    const size_t casing = (sxy + syz + szx) * 2U;
    const bool have = state && total > 0;

    int yy = y;
    const char *olabel = "", *ounit = "";
    if (v) {
        const double ov = objective_value(s, v, &olabel, &ounit);
        char num[48];
        fmt_group(num, sizeof(num), ov, 2);
        if (have && status.power_mode)
            scr_printf(sc, x, yy, ST_BOLD,
                "Objective: %s = %s %s  (efficiency >= %.4f%%)",
                olabel, num, ounit, status.efficiency_floor * 100.0);
        else if (have) scr_printf(sc, x, yy, ST_BOLD, "Objective: %s = %s %s", olabel, num, ounit);
        else scr_printf(sc, x, yy, ST_WARN, "Waiting for the first feasible design...");
    } else {
        scr_printf(sc, x, yy, ST_DIM, "No run yet: press r (or choose Run) to start.");
    }
    ++yy;

    const bool two = w >= 50;
    const int mrows = two ? 4 : 8;
    const int colw = two ? (w - 3) / 2 : w;
    struct { const char *label, *unit; double val; int dec; Style st; } m[8];
    if (v) {
        const bool hot = v->net_heat > 0.0;
        m[0] = (typeof(m[0])){"Max power", "RF/t", v->power, 2, ST_NORMAL};
        m[1] = (typeof(m[0])){"Heat", "H/t", v->heat, 2, ST_NORMAL};
        m[2] = (typeof(m[0])){"Cooling", "H/t", v->cooling, 2, ST_NORMAL};
        m[3] = (typeof(m[0])){"Net heat", "H/t", v->net_heat, 2, hot ? ST_BAD : ST_GOOD};
        m[4] = (typeof(m[0])){"Duty cycle", "%", v->duty_cycle * 100.0, 2, ST_NORMAL};
        m[5] = (typeof(m[0])){"Fuel use rate", "x", v->avg_breed, 2, ST_NORMAL};
        m[6] = (typeof(m[0])){"Efficiency", "%", v->efficiency * 100.0, 2, ST_NORMAL};
        m[7] = (typeof(m[0])){"Avg power", "RF/t", v->avg_power, 2, ST_NORMAL};
    } else {
        static const char *const lab[8] = {"Max power", "Heat", "Cooling", "Net heat", "Duty cycle", "Fuel use rate", "Efficiency", "Avg power"};
        static const char *const uni[8] = {"RF/t", "H/t", "H/t", "H/t", "%", "x", "%", "RF/t"};
        for (int i = 0; i < 8; ++i) m[i] = (typeof(m[0])){lab[i], uni[i], NAN, 2, ST_DIM};
    }
    for (int i = 0; i < 8; ++i) {
        char num[48];
        fmt_group(num, sizeof(num), m[i].val, m[i].dec);
        if (isnan(m[i].val)) (void)snprintf(num, sizeof(num), "-");
        const int mx = two ? x + (i / 4) * (colw + 3) : x;
        const int my = yy + (two ? i % 4 : i);
        draw_metric(sc, mx, my, colw, m[i].label, num, m[i].unit, m[i].st);
    }
    yy += mrows + 1;

    const bool mlp = u->opt_alive && status.heuristic == HEURISTIC_MLP &&
        status.neural_net_enabled;
    const int want_layers = s->size_x + 2;
    bool sb = n_entries > 0 || total > 0, ss = u->opt_alive, sp = true;
    int block_lines = 0, spark_lines = mlp ? 2 : 1;
    block_lines = draw_blocks(sc, s, x, 0, w, 4, entries, n_entries, casing, false);
    for (;;) {
        const int used = (sp ? 3 : 0) + (ss ? spark_lines : 0) + (sb ? block_lines : 0) + ((sp || ss || sb) ? 1 : 0);
        if (h - (yy - y) - used >= want_layers || (!sb && !ss && !sp)) break;
        if (sb) sb = false;
        else if (ss) ss = false;
        else sp = false;
    }

    if (sp) {
        if (u->opt_alive) {
            char a[32], b[32], c[32], tm[32];
            fmt_group(a, sizeof(a), (double)status.total_steps, 0);
            fmt_group(b, sizeof(b), (double)status.total_evaluations, 0);
            fmt_si(c, sizeof(c), u->eps);
            fmt_time(tm, sizeof(tm), elapsed_now(u));
            scr_printf(sc, x, yy, ST_NORMAL, "%s  step %s  evals %s (%s/s)",
                heuristic_name(status.heuristic), a, b, c);
            if (u->rss_time + 0.5 < runtime_monotonic_seconds()) {
                u->rss = runtime_current_rss_mib();
                u->rss_time = runtime_monotonic_seconds();
            }
            scr_printf(sc, x, yy + 1, ST_DIM, "time %s  rss %.1f MiB  gpu %s  seed %" PRIu64,
                tm, u->rss, status.gpu_enabled ? "OpenCL" : "off", status.seed);
            if (status.heuristic == HEURISTIC_SA) {
                const double acc = status.sa_window_steps
                    ? 100.0 * (double)status.sa_window_accepted / (double)status.sa_window_steps
                    : 0.0;
                scr_printf(sc, x, yy + 2, ST_DIM,
                    "temp %.3g  acceptance %.0f%%  stagnation %" PRIu64,
                    status.sa_temperature, acc, status.sa_stagnation);
            } else if (status.heuristic == HEURISTIC_MLP) {
                const char *stage = status.stage == -2 ? "train" :
                    status.stage == -1 ? "infer" : nullptr;
                char sbuf[16];
                if (!stage) {
                    (void)snprintf(sbuf, sizeof(sbuf), "%d", status.stage);
                    stage = sbuf;
                }
                if (isfinite(u->last_loss))
                    scr_printf(sc, x, yy + 2, ST_DIM,
                        "episode %d  stage %s  iter %d  loss %.5g",
                        status.episode, stage, status.iteration, u->last_loss);
                else
                    scr_printf(sc, x, yy + 2, ST_DIM,
                        "episode %d  stage %s  iter %d",
                        status.episode, stage, status.iteration);
            } else {
                scr_printf(sc, x, yy + 2, ST_DIM, "iteration %d", status.iteration);
            }
        } else {
            const int mx = s->sym_x ? s->size_x / 2 : 0, my = s->sym_y ? s->size_y / 2 : 0, mz = s->sym_z ? s->size_z / 2 : 0;
            const size_t orbits = (size_t)(s->size_x - mx) * (size_t)(s->size_y - my) * (size_t)(s->size_z - mz);
            scr_printf(sc, x, yy, ST_NORMAL, "X/Y/Z %d/%d/%d (rows/layers/columns) = %zu blocks, %zu independent positions", s->size_x, s->size_y, s->size_z, volume, orbits);
            scr_printf(sc, x, yy + 1, ST_DIM, "heuristic %s, goal %s, casing %zu blocks", heuristic_name(u->run.heuristic), goal_labels[s->goal < 0 || s->goal > 2 ? 0 : s->goal], casing);
        }
        yy += 3;
    }
    if (ss) {
        const char *l, *un;
        char tail[48];
        fmt_group(tail, sizeof(tail), objective_value(s, &status.best->value, &l, &un), 2);
        draw_spark(sc, x, yy, w, "best", u->hist, u->hist_n, tail);
        ++yy;
        if (mlp && status.loss_history_count) {
            double loss[FISSION_LOSS_HISTORY];
            const size_t count = status.loss_history_count;
            const size_t start = count < FISSION_LOSS_HISTORY ? 0 : status.loss_history_next;
            for (size_t i = 0; i < count; ++i)
                loss[i] = status.loss_history[(start + i) % FISSION_LOSS_HISTORY];
            (void)snprintf(tail, sizeof(tail), "%.4g", loss[count - 1U]);
            draw_spark(sc, x, yy, w, "loss", loss, count, tail);
            ++yy;
        } else if (mlp) {
            ++yy;
        }
    }
    if (sb) yy += draw_blocks(sc, s, x, yy, w, 4, entries, n_entries, casing, true);
    if (sp || ss || sb) ++yy;
    if (h - (yy - y) >= 2) draw_layers(u, x, yy, w, h - (yy - y), s, state);
    scr_unclip(sc);
}

static void draw_help(Ui *u, int rows, int cols) {
    Screen *s = &u->scr;
    static const char *const lines[] = {
        "Navigation",
        "  Up / Down        select an option          Shift+Up/Down  skip 5 options",
        "  Ctrl+Up/Down     previous / next category  Home / End  first / last",
        "  Left / Right     change the value          Shift+Left/Right  change by x10",
        "  Enter            toggle or edit; fuel presets open a live substring search (Esc cancels)",
        "  Fuel search      type to filter, Up/Down choose, Enter select, Backspace erase",
        "  Backspace        reset the option to its starting value",
        "  Shift+Delete     reset every option to its application default",
        "  Tab / Shift+Tab  next / previous section   Left/Right on a header folds it",
        "Run control",
        "  r run / pause / resume     p pause     s stop (writes the checkpoint)",
        "  w switch efficiency -> power, preserving current best efficiency (pre-overhaul only)",
        "  c continue a finished run  j save reactor.json     q quit",
        "View",
        "  PgUp / PgDn or [ ] layer pages     v switch settings / preview (narrow)",
        "  Locked options unlock after Stop. Timeout and RSS cap stay editable.",
        "Overhaul fuel setup",
        "  Add custom fuel, or press Enter on Fuel preset to filter and select from the list.",
        "  Each configured fuel has a Remove fuel action; at least one fuel must remain.",
        "Legend (uppercase + underline = active cooler)",
    };
    const int nl = (int)(sizeof(lines) / sizeof(lines[0]));
    const bool overhaul = u->edit.algorithm == ALGORITHM_OVERHAUL;
    const int tile_count = overhaul ? OV_AIR + 1 : TILE_AIR + 1;
    const int w = cols < 92 ? cols - 2 : 90;
    const int h = nl + 2 + (tile_count + 2) / 3;
    const int x = (cols - w) / 2, y = rows > h + 2 ? (rows - h) / 2 : 0;
    scr_unclip(s);
    scr_fill(s, x, y, w, h < rows ? h : rows, ST_NORMAL);
    scr_box(s, x, y, w, h < rows ? h : rows, "Help (any key closes)", ST_BOLD);
    scr_clip(s, x + 1, y + 1, w - 2, h - 2);
    for (int i = 0; i < nl; ++i) {
        const char *line = overhaul && i == nl - 1 ?
            "Legend (Overhaul tile abbreviations and colors)" : lines[i];
        scr_text(s, x + 2, y + 1 + i, line,
            (i == 0 || i == 9 || i == 13 || i == 16 || i == nl - 1) ? ST_HEAD : ST_NORMAL);
    }
    const int colw = (w - 4) / 3;
    for (int t = 0; t < tile_count; ++t) {
        const int cx = x + 2 + (t % 3) * colw, cy = y + 1 + nl + t / 3;
        const char *code = overhaul ? overhaul_tile_code(t) : pre_overhaul_tile_code(t);
        const char *name = overhaul ? overhaul_tile_display_name(t) : pre_overhaul_tile_display_name(t);
        scr_text(s, cx, cy, code, overhaul ? overhaul_tile_style(t) : tile_style(t));
        scr_printf(s, cx + 3, cy, ST_NORMAL, "%.*s", colw - 4, name);
    }
    scr_unclip(s);
}

static void draw_all(Ui *u) {
    int rows, cols;
    term_size(&rows, &cols);
    Screen *s = &u->scr;
    if (scr_resize(s, rows, cols)) return;
    memset(s->cur, 0, (size_t)rows * (size_t)cols * sizeof(Cell));
    scr_unclip(s);
    if (rows < 18 || cols < 60) {
        scr_text(s, 0, 0, "Terminal too small: need at least 60x18.", ST_BAD);
        scr_text(s, 0, 1, "Resize the window, or press q to quit.", ST_DIM);
        scr_flush(s);
        return;
    }
    const double now = runtime_monotonic_seconds();
    scr_fill(s, 0, 0, cols, 1, ST_TITLE);
    scr_text(s, 1, 0, u->edit.algorithm == ALGORITHM_OVERHAUL ?
        "FissionOpt - NuclearCraft: Overhauled reactor optimizer" :
        "FissionOpt - pre-overhaul NuclearCraft reactor optimizer", ST_TITLE);
    char badge[64];
    switch (u->state) {
        case RUN_RUNNING: (void)snprintf(badge, sizeof(badge), "RUNNING %s",
            heuristic_name(opt_get_status(u->opt).heuristic)); break;
        case RUN_PAUSED: (void)snprintf(badge, sizeof(badge), "PAUSED %s",
            heuristic_name(opt_get_status(u->opt).heuristic)); break;
        case RUN_DONE: (void)snprintf(badge, sizeof(badge), "DONE (%s)", u->done_reason ? u->done_reason : "stopped"); break;
        default: (void)snprintf(badge, sizeof(badge), "IDLE"); break;
    }
    scr_text(s, cols - text_width(badge) - 1, 0, badge, ST_TITLE);

    const int panels_h = rows - 4;
    const bool split = cols >= 100;
    if (split) {
        const int lw = 46;
        draw_settings(u, 0, 1, lw, panels_h);
        draw_preview(u, lw, 1, cols - lw, panels_h);
    } else if (u->view == 0) {
        draw_settings(u, 0, 1, cols, panels_h);
    } else {
        draw_preview(u, 0, 1, cols, panels_h);
    }

    const Row *sel = &u->rows[u->sel];
    char err[256];
    if (u->msg[0] && now < u->msg_until) {
        scr_text(s, 1, rows - 3, u->msg, u->msg_err ? ST_BAD : ST_GOOD);
    } else if (!run_active(u) && settings_validate(&u->edit, err, sizeof(err))) {
        scr_printf(s, 1, rows - 3, ST_WARN, "! %s", err);
    } else if (sel->hint) {
        scr_text(s, 1, rows - 3, sel->hint, ST_DIM);
    }
    if (u->preset_search)
        scr_text(s, 1, rows - 2, "Type to filter  Up/Dn choose  Enter select  Backspace erase  Esc cancel", ST_DIM);
    else
        scr_text(s, 1, rows - 2, "Up/Dn select  Shift+Up/Dn skip 5  Ctrl+Up/Dn category  Left/Right change", ST_DIM);
    scr_text(s, 1, rows - 1, "r run/pause  s stop  c cont  w power  j json  PgUp/Dn layers  v view  ? help  q quit", ST_DIM);
    if (u->help) draw_help(u, rows, cols);
    scr_flush(s);
}

static void move_sel(Ui *u, int delta) {
    build_vis(u);
    size_t pos = 0;
    for (size_t i = 0; i < u->vis_n; ++i) if (u->vis[i] == u->sel) pos = i;
    if (delta < 0) {
        const size_t step = (size_t)(-delta);
        pos = pos > step ? pos - step : 0;
    } else {
        const size_t step = (size_t)delta;
        pos = pos + step < u->vis_n ? pos + step : u->vis_n - 1;
    }
    u->sel = u->vis[pos];
}

static void jump_section(Ui *u, int dir) {
    size_t cur = 0;
    for (size_t i = 0; i <= u->sel; ++i) if (u->rows[i].kind == R_SECTION) cur = i;
    if (dir > 0) {
        for (size_t i = u->sel + 1; i < u->row_n; ++i)
            if (u->rows[i].kind == R_SECTION) { u->sel = i; return; }
        u->sel = 0;
    } else if (u->sel != cur) {
        u->sel = cur;
    } else {
        for (size_t i = cur; i-- > 0;)
            if (u->rows[i].kind == R_SECTION) { u->sel = i; return; }
        for (size_t i = u->row_n; i-- > 0;)
            if (u->rows[i].kind == R_SECTION) { u->sel = i; return; }
    }
}

static void jump_category(Ui *u, int dir) {
    size_t current = 0;
    for (size_t i = 0; i <= u->sel; ++i)
        if (u->rows[i].kind == R_SECTION) current = i;

    if (dir > 0) {
        for (size_t i = current + 1; i < u->row_n; ++i) {
            if (u->rows[i].kind == R_SECTION) {
                u->sel = i;
                return;
            }
        }
    } else {
        for (size_t i = current; i-- > 0;) {
            if (u->rows[i].kind == R_SECTION) {
                u->sel = i;
                return;
            }
        }
    }
}

static void row_activate(Ui *u) {
    const Row *r = &u->rows[u->sel];
    switch (r->kind) {
        case R_SECTION: u->expanded[r->section] = !u->expanded[r->section]; break;
        case R_ACTION:
            if (r->action == A_RUN) action_run(u);
            else if (r->action == A_STOP) action_stop(u);
            else if (r->action == A_POWER) action_power(u);
            else if (r->action == A_SAVE) action_save_json(u);
            else if (r->action == A_QUIT) action_quit(u);
            else if (r->action == A_ADD_FUEL) add_overhaul_fuel(u, nullptr, nullptr);
            else if (r->action == A_REMOVE_FUEL) remove_overhaul_fuel(u, r->offset);
            break;
        case R_FUEL: case R_OV_FUEL_PRESET:
            preset_search_open(u, r);
            break;
        case R_BOOL: case R_ENUM: row_adjust(u, r, 1, 1); break;
        default:
            if (row_locked(u, r)) {
                set_msg(u, true, "Locked while a run is active: stop it (s) to edit this option.");
            } else {
                u->editing = true;
                u->ebuf[0] = '\0';
                u->elen = 0;
            }
    }
}

static void handle_edit_key(Ui *u, int k) {
    if (k == K_ENTER) {
        const Row *r = &u->rows[u->sel];
        if (u->elen && row_commit(u, r, u->ebuf)) u->editing = false;
        else if (!u->elen) u->editing = false;
    } else if (k == K_ESC || k == K_CTRL_C) {
        u->editing = false;
    } else if (k == K_BACKSPACE) {
        if (u->elen) u->ebuf[--u->elen] = '\0';
    } else if (k == K_CTRL_U) {
        u->elen = 0;
        u->ebuf[0] = '\0';
    } else if (k >= 0x20 && k < 0x7f && u->elen + 1 < sizeof(u->ebuf)) {
        u->ebuf[u->elen++] = (char)k;
        u->ebuf[u->elen] = '\0';
    }
}

static void handle_key(Ui *u, int k) {
    if (k == K_RESIZE)
        return;
    if (k == K_SDEL) {
        reset_all_options(u);
        return;
    }
    if (u->help) {
        u->help = false;
        return;
    }
    if (u->preset_search) {
        handle_preset_search_key(u, k);
        return;
    }
    if (u->editing) {
        handle_edit_key(u, k);
        return;
    }
    const Row *r = &u->rows[u->sel];
    switch (k) {
        case K_UP: move_sel(u, -1); break;
        case K_DOWN: move_sel(u, 1); break;
        case K_SUP: move_sel(u, -5); break;
        case K_SDOWN: move_sel(u, 5); break;
        case K_CUP: jump_category(u, -1); break;
        case K_CDOWN: jump_category(u, 1); break;
        case K_HOME: u->sel = 0; break;
        case K_END: build_vis(u); u->sel = u->vis[u->vis_n - 1]; break;
        case K_TAB: jump_section(u, 1); break;
        case K_STAB: jump_section(u, -1); break;
        case K_LEFT: case K_RIGHT: case K_SLEFT: case K_SRIGHT: {
            const int dir = (k == K_LEFT || k == K_SLEFT) ? -1 : 1;
            if (r->kind == R_SECTION) u->expanded[r->section] = dir > 0;
            else if (r->kind != R_ACTION) row_adjust(u, r, dir, (k == K_SLEFT || k == K_SRIGHT) ? 10 : 1);
            break;
        }
        case K_ENTER: row_activate(u); break;
        case K_BACKSPACE: case K_DEL: row_reset(u, r); break;
        case K_PGUP: case '[': if (u->layer_page > 0) --u->layer_page; break;
        case K_PGDN: case ']': if (u->layer_page + 1 < u->layer_pages) ++u->layer_page; break;
        case 'r': case 'R': action_run(u); break;
        case 'p': case 'P': pause_toggle(u); break;
        case 's': case 'S': action_stop(u); break;
        case 'w': case 'W': action_power(u); break;
        case 'c': case 'C': continue_run(u); break;
        case 'j': case 'J': action_save_json(u); break;
        case 'v': case 'V': u->view = !u->view; break;
        case '?': case 'h': case K_F1: u->help = true; break;
        case 'q': case 'Q': case K_CTRL_C: action_quit(u); break;
        default: break;
    }
    build_vis(u);
    bool visible = false;
    for (size_t i = 0; i < u->vis_n; ++i) if (u->vis[i] == u->sel) visible = true;
    if (!visible) {
        for (size_t i = u->sel; i-- > 0;)
            if (u->rows[i].kind == R_SECTION) { u->sel = i; break; }
    }
}

static void ui_loop(Ui *u) {
    double last_draw = 0.0;
    while (!u->quit) {
        if (*u->env->stop_signal) {
            if (run_active(u)) finish_run(u, *u->env->stop_signal == SIGINT ? "SIGINT" : "SIGTERM", 0);
            break;
        }
        if (u->state == RUN_RUNNING) {
            run_slice(u);
            if (u->state == RUN_RUNNING) {
                history_sample(u);
                eps_update(u);
            }
        }
        const double now = runtime_monotonic_seconds();
        if (u->dirty || now - last_draw >= (u->state == RUN_RUNNING ? 0.1 : 0.25)) {
            draw_all(u);
            last_draw = now;
            u->dirty = false;
        }
        if (u->state != RUN_RUNNING) {
#ifdef _WIN32
            (void)WaitForSingleObject(terminal_input, 40U);
#else
            struct pollfd p = {.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
            (void)poll(&p, 1, 40);
#endif
        }
        int k;
        while (!u->quit && (k = read_key()) != K_NONE) {
            handle_key(u, k);
            u->dirty = true;
        }
    }
}

int ui_run(Settings *run_settings, Opt **opt_ptr, bool opt_loaded, UiRunOptions *options,
        const UiEnv *env, UiResult *result) {
    if (!run_settings || !opt_ptr || !options || !env || !result) return 1;
    memset(result, 0, sizeof(*result));
    Ui *u = calloc(1, sizeof(*u));
    if (!u) return 1;
    u->run_settings = run_settings;
    u->opt = *opt_ptr;
    u->env = env;
    u->edit = *run_settings;
    u->edit_default = u->edit;
    ui_settings_defaults(&u->all_default);
    u->all_default.algorithm = run_settings->algorithm;
    u->run = *options;
    u->run_default = u->run;
    u->all_run_default = ui_run_defaults();
    u->expanded[S_CONTROL] = u->expanded[S_CORE] = u->expanded[S_SEARCH] = true;
    u->hist_dt = 0.25;
    u->last_loss = NAN;
    build_rows(u);
    u->sel = 1;
    const char *ct = getenv("COLORTERM");
    u->scr.truecolor = ct && (strstr(ct, "truecolor") || strstr(ct, "24bit"));
    if (opt_loaded) {
        const OptStatus status = opt_get_status(u->opt);
        u->opt_alive = true;
        u->state = RUN_PAUSED;
        u->run.heuristic = status.heuristic;
        u->run.seed = status.seed;
        u->run_default = u->run;
        u->view = 1;
        history_reset(u);
        set_msg(u, false, "Checkpoint loaded. Press r to resume, or s to stop and edit settings.");
    }
    if (term_enter()) {
        free(u->scr.cur);
        free(u->scr.prev);
        free(u->scr.out);
        free(u);
        return 1;
    }
    ui_loop(u);
    term_leave();
    if (ui_preferences_save(&u->edit, &u->run))
        (void)fprintf(stderr, "warning: could not save interactive UI preferences\n");
    result->have_run = u->opt_alive;
    result->checkpoint_saved = u->opt_alive && u->ck_saved && u->state == RUN_DONE;
    result->stop_reason = u->done_reason ? u->done_reason : "UI quit";
    result->status = u->exit_status;
    *options = u->run;
    *opt_ptr = u->opt;
    free(u->scr.cur);
    free(u->scr.prev);
    free(u->scr.out);
    free(u);
    return 0;
}
