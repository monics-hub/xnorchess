#include "config.h"
#include "common.h"

#include <ctype.h>
#include <unistd.h>

Config CFG;

static const char *PATH_KEYS[] = {"dataset_dir", "prepared_dir", "data_dir", "arrays_dir",
                                  "models_dir", "model", "c_model", NULL};

static int is_path_key(const char *k) {
    for (int i = 0; PATH_KEYS[i]; i++)
        if (!strcmp(PATH_KEYS[i], k)) return 1;
    return 0;
}

static int find(const char *key) {
    for (int i = 0; i < CFG.n; i++)
        if (!strcmp(CFG.key[i], key)) return i;
    return -1;
}

static void set(const char *key, const char *val) {
    int i = find(key);
    if (i < 0) {
        if (CFG.n == CFG.cap) {
            CFG.cap = CFG.cap ? CFG.cap * 2 : 64;
            CFG.key = realloc(CFG.key, CFG.cap * sizeof *CFG.key);
            CFG.val = realloc(CFG.val, CFG.cap * sizeof *CFG.val);
            if (!CFG.key || !CFG.val) die("out of memory");
        }
        i = CFG.n++;
        snprintf(CFG.key[i], sizeof CFG.key[i], "%s", key);
    } else free(CFG.val[i]);
    CFG.val[i] = val ? strdup(val) : NULL;
}

static char *trim(char *s) {
    while (isspace((unsigned char)*s)) s++;
    char *e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = 0;
    return s;
}

static int is_null(const char *v) {
    return !*v || !strcmp(v, "null") || !strcmp(v, "Null") || !strcmp(v, "NULL") ||
           !strcmp(v, "~") || !strcmp(v, "None");
}

/* Parse one file; values of a `base:` file are loaded first, then overridden. */
static void load_file(const char *path, int depth) {
    if (depth > 16) die("config inheritance loop at %s", path);
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open config file %s", path);
    char dir[XC_PATH_MAX];
    path_dirname(dir, sizeof dir, path);
    char line[4096];
    /* first pass: base */
    while (fgets(line, sizeof line, f)) {
        char *s = trim(line);
        if (!strncmp(s, "base:", 5)) {
            char *v = trim(s + 5);
            char *hash = strstr(v, " #");
            if (hash) *hash = 0;
            v = trim(v);
            if ((*v == '"' || *v == '\'') && strlen(v) >= 2) { v[strlen(v) - 1] = 0; v++; }
            char base[XC_PATH_MAX];
            path_join(base, sizeof base, dir, v);
            load_file(base, depth + 1);
        }
    }
    rewind(f);
    while (fgets(line, sizeof line, f)) {
        char *s = trim(line);
        if (!*s || *s == '#') continue;
        char *colon = strchr(s, ':');
        if (!colon) continue;
        *colon = 0;
        char *key = trim(s), *v = trim(colon + 1);
        if (!strcmp(key, "base")) continue;
        int quoted = 0;
        if (*v == '"' || *v == '\'') {
            char q = *v, *end = strchr(v + 1, q);
            if (end) { *end = 0; v++; quoted = 1; }
        }
        if (!quoted) {
            char *hash = strstr(v, " #");
            if (hash) *hash = 0;
            if (*v == '#') *v = 0;
            v = trim(v);
        }
        if (!quoted && is_null(v)) { set(key, NULL); continue; }
        if (is_path_key(key) && v[0] != '/') {
            char abs[XC_PATH_MAX];
            path_join(abs, sizeof abs, dir, v);
            set(key, abs);
        } else set(key, v);
    }
    fclose(f);
}

static char default_path[XC_PATH_MAX];

const char *cfg_default_path(void) {
    const char *env = getenv("XNORCHESS_CONFIG");
    if (env && *env) return env;
    /* the binary lives in xnorchess/c/bin/ -> xnorchess/config.yml */
    char exe[XC_PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = 0;
        char dir[XC_PATH_MAX];
        path_dirname(dir, sizeof dir, exe);
        path_join(default_path, sizeof default_path, dir, "../../config.yml");
        if (file_exists(default_path)) return default_path;
    }
    const char *tries[] = {"config.yml", "../config.yml", "xnorchess/config.yml", NULL};
    for (int i = 0; tries[i]; i++)
        if (file_exists(tries[i])) return tries[i];
    return "config.yml";
}

void cfg_load(const char *path) {
    if (!path) path = cfg_default_path();
    char abs[XC_PATH_MAX];
    if (path[0] == '/') snprintf(abs, sizeof abs, "%s", path);
    else {
        char cwd[XC_PATH_MAX];
        if (!getcwd(cwd, sizeof cwd)) die("getcwd failed");
        path_join(abs, sizeof abs, cwd, path);
    }
    for (int i = 0; i < CFG.n; i++) free(CFG.val[i]);
    CFG.n = 0;
    load_file(abs, 0);
    snprintf(CFG.file, sizeof CFG.file, "%s", abs);
}

int cfg_has(const char *key) { return find(key) >= 0; }

const char *cfg_str(const char *key, const char *def) {
    int i = find(key);
    if (i < 0 || !CFG.val[i]) return def;
    return CFG.val[i];
}

long cfg_int(const char *key, long def) {
    const char *v = cfg_str(key, NULL);
    if (!v) return def;
    if (!strcmp(v, "True") || !strcmp(v, "true")) return 1;
    if (!strcmp(v, "False") || !strcmp(v, "false")) return 0;
    char *end;
    double d = strtod(v, &end);
    if (end == v) die("config key %s: expected a number, got '%s' (%s)", key, v, CFG.file);
    return (long)d;
}

double cfg_float(const char *key, double def) {
    const char *v = cfg_str(key, NULL);
    if (!v) return def;
    char *end;
    double d = strtod(v, &end);
    if (end == v) die("config key %s: expected a number, got '%s' (%s)", key, v, CFG.file);
    return d;
}

int cfg_bool(const char *key, int def) {
    const char *v = cfg_str(key, NULL);
    if (!v) return def;
    if (!strcmp(v, "True") || !strcmp(v, "true") || !strcmp(v, "yes") || !strcmp(v, "1")) return 1;
    if (!strcmp(v, "False") || !strcmp(v, "false") || !strcmp(v, "no") || !strcmp(v, "0")) return 0;
    die("config key %s: expected True or False, got '%s' (%s)", key, v, CFG.file);
}

void cfg_print(void) {
    printf("# %s\n", CFG.file);
    for (int i = 0; i < CFG.n; i++) printf("%s: %s\n", CFG.key[i], CFG.val[i] ? CFG.val[i] : "null");
}

void cfg_c_model(char *out, int n) {
    const char *m = cfg_str("c_model", NULL);
    if (m) { snprintf(out, n, "%s", m); return; }
    char run[XC_PATH_MAX];
    path_join(run, sizeof run, cfg_str("models_dir", "models"), cfg_str("run_name", "run"));
    path_join(out, n, run, "latest.ckpt");
}
