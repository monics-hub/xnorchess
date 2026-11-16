import os

import numpy as np

from settings import config

file = os.path.join(config["data_dir"], "value0_input.bin")

array = np.fromfile(file, dtype=np.float32, count=-1, sep='')   # dumps are float32
print(array.ndim, array.shape)
