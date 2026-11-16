import numpy as np
file = "arrays\\value0_input.bin"

array = np.fromfile(file, dtype=float, count=-1, sep='')
print(array.ndim)