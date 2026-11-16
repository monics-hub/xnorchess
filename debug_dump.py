"""
Layer-by-layer tensor dumps (config: store_values: True).

Every call writes the tensor twice, with the same file names the C++ tests in
cpp/ already use:
    arrays_dir/<stage>_<suffix>.npy   (numpy, for Python checks)
    data_dir/<stage>_<suffix>.bin     (raw float32, read by the C++ code)
and the layer parameters as arrays_dir/<stage>_<name>.npy.

Example: dump("value1_conv", "output", x, weight=w, bias=b) writes
value1_conv_output.npy/.bin, value1_conv_weight.npy and value1_conv_bias.npy.
"""
import os

import numpy as np

from settings import config, dump_dirs

enabled = bool(config.get("store_values", False))


def _np(t):
    return t.detach().cpu().numpy()


def dump(stage, suffix, x, **params):
    if not enabled:
        return
    arrays_dir, data_dir = dump_dirs()
    name = f"{stage}_{suffix}"
    arr = _np(x)
    np.save(os.path.join(arrays_dir, name + ".npy"), arr)
    arr.astype(np.float32).tofile(os.path.join(data_dir, name + ".bin"))
    for key, value in params.items():
        if value is not None:
            np.save(os.path.join(arrays_dir, f"{stage}_{key}.npy"), _np(value))
