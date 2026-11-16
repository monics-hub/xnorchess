"""
Shared configuration loader for every xnorchess script.

Which config file is used:
    1. the XNORCHESS_CONFIG environment variable, if set, otherwise
    2. config.yml next to this file.
Every command-line script also accepts --config <file>, which simply sets
XNORCHESS_CONFIG before the other project modules are imported.

Config files may inherit from another one with a `base:` key, e.g.
    base: ../config.yml
    num_filters: 32
Only the keys you write override the base.

Paths (see PATH_KEYS) are written relative to the config file that contains
them and are turned into absolute paths here, so the project works from any
folder, on any unix-like machine, for any user name.
"""
import os
import sys

import yaml

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(PROJECT_DIR, "config.yml")
PATH_KEYS = ("dataset_dir", "prepared_dir", "data_dir", "arrays_dir", "models_dir", "model", "c_model")


def use_config_from_argv():
    """If the command line has --config <file>, switch to that config (and export
    it so child processes use it too). Call this BEFORE importing any other
    project module."""
    argv = sys.argv
    chosen = None
    for i, arg in enumerate(argv):
        if arg == "--config" and i + 1 < len(argv):
            chosen = argv[i + 1]
        elif arg.startswith("--config="):
            chosen = arg.split("=", 1)[1]
    if chosen:
        os.environ["XNORCHESS_CONFIG"] = os.path.abspath(chosen)
        # `config` was loaded when this module was imported: refresh it in place
        # so every `from settings import config` sees the chosen file.
        config.clear()
        config.update(load_config())


def _load(path, seen):
    path = os.path.abspath(path)
    if path in seen:
        raise ValueError(f"config inheritance loop at {path}")
    seen.add(path)
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    folder = os.path.dirname(path)
    for key in PATH_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value and not os.path.isabs(value):
            data[key] = os.path.normpath(os.path.join(folder, value))
    base = data.pop("base", None)
    if base:
        merged = _load(os.path.join(folder, base), seen)
        merged.update(data)
        return merged
    return data


def load_config(path=None):
    path = path or os.environ.get("XNORCHESS_CONFIG") or DEFAULT_CONFIG
    cfg = _load(path, set())
    cfg["_config_file"] = os.path.abspath(path)
    return cfg


config = load_config()


def path(key, *parts):
    """Absolute path built from a config path key, e.g. path('models_dir', 'x.pt')."""
    return os.path.join(config[key], *parts)


def dump_dirs():
    """Folders used by store_values debug dumps (created on demand)."""
    for key in ("arrays_dir", "data_dir"):
        os.makedirs(config[key], exist_ok=True)
    return config["arrays_dir"], config["data_dir"]
