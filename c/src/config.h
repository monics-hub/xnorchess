/*
 * Reads the SAME settings files as the Python code (xnorchess/config.yml and
 * the profiles in xnorchess/configs/), so one file drives both implementations.
 *
 * Supported YAML subset (all the project needs): `key: value` lines, # comments,
 * blank lines, `base: <file>` inheritance. Paths in PATH_KEYS are relative to the
 * file that contains them and are resolved to absolute paths, like settings.py.
 *
 * Which file: --config <file> on the command line, else $XNORCHESS_CONFIG, else
 * the config.yml two folders above the xnorc binary (xnorchess/config.yml).
 */
#ifndef XC_CONFIG_H
#define XC_CONFIG_H

typedef struct {
    int n, cap;
    char (*key)[64];
    char **val;            /* NULL = null */
    char file[1024];       /* absolute path of the top config file */
} Config;

extern Config CFG;

void cfg_load(const char *path);          /* path NULL = default lookup */
const char *cfg_default_path(void);
int cfg_has(const char *key);
const char *cfg_str(const char *key, const char *def);   /* NULL if null/missing and def NULL */
long cfg_int(const char *key, long def);
double cfg_float(const char *key, double def);
int cfg_bool(const char *key, int def);
void cfg_print(void);
/* checkpoint path of the C trainer for this config: c_model, or
   <models_dir>/<run_name>/latest.ckpt when c_model is null */
void cfg_c_model(char *out, int n);

#endif
