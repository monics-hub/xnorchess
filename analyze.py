import numpy as np
import bits_to_text as bits
import struct
import sys
import sys
import io

import os
from settings import config
xnor_net = config["xnor_net"]
arrays_dir = os.path.join(config["arrays_dir"], "")
data_dir = os.path.join(config["data_dir"], "")

def analyze(file_name, file_new_name, mode, dim_data = None, get_abs = False):
    array = np.load(arrays_dir+file_name+".npy")
    print("The array:")
    print(array)
    print()
    print("Array type:", array.dtype)
    dimentions = int(array.ndim)
    print("Dimentions:", dimentions)
    shape = list(array.shape)
    print("Array shape:", shape)
    maximum = float(np.max(array))
    minimum = float(np.min(array))
    print("Maximum element:", maximum)
    print("Minimum element:", minimum)
    #print(array[:, 0, 0, 0])

    if mode == "b_matrix":
        text = bits.b_matrix_to_text(array)
        f = open(data_dir+file_new_name+".txt", "w")
        f.write(text)
        f.close()

    if mode == "alpha":
        with open(data_dir+file_new_name+".bin", 'wb') as file:
            text = struct.pack('f', maximum)
            file.write(text)

    if mode == "policy_linear_weight_alphas":
      # one scale per output row: every weight of a binary row is +-alpha, so
      # |W[row, 0]| is the row's alpha (4608 values, not all 294,912 weights)
      data = np.abs(array.reshape(array.shape[0], -1)[:, 0])
      data = data * 10000
      data = data.round().astype('int')
      data = np.abs(data)
      data = data.tolist()
      with open(data_dir+file_new_name, 'wb') as file:
        for num in data:
            file.write(struct.pack('h', num))  # 'h' represents short integer in struct
      print(f"Data written to {file_name}.")

    if mode == "float_list":
        if dim_data != None:
          data = eval(dim_data)
          if get_abs:
            data = np.abs(data)
          data = data.tolist()
        else:
          data = array.tolist()
        
        with open(data_dir+file_new_name+".bin", 'wb') as file:
          for number in data:
            file.write(struct.pack('f', number))

def analyze_all():
    analyze("value1_conv_weight", "a_v1ca", "alpha")
    analyze("value1_conv_weight", "b_v1cm", "b_matrix")
    analyze("value1_conv_bias", "a_v1cb", "alpha")
    analyze("value2_batch_bias", "a_v2bb", "alpha")
    analyze("value2_batch_mean", "a_v2bm", "alpha")
    analyze("value2_batch_variance", "a_v2bv", "alpha")
    analyze("value2_batch_weight", "a_v2bw", "alpha")
    analyze("value5_linear_weight", "f_v5la", "float_list", "array[:, 0]", True)
    analyze("value5_linear_weight", "b_v5lm", "b_matrix")
    analyze("value7_linear_weight", "a_v7la", "alpha")
    analyze("value7_linear_weight", "b_v7lm", "b_matrix")
    analyze("policy1_conv_bias", "a_p1cb", "alpha")
    analyze("policy1_conv_weight", "a_p1ca", "alpha")
    analyze("policy1_conv_weight", "b_p1cm", "b_matrix")
    analyze("policy2_batch_bias", "a_p2bb", "alpha")
    analyze("policy2_batch_weight", "a_p2bw", "alpha")
    analyze("policy2_batch_variance", "a_p2bv", "alpha")
    analyze("policy2_batch_mean", "a_p2bm", "alpha")
    analyze("policy5_linear_weight", "f_p5la.bin", "policy_linear_weight_alphas")  # read by cpp/decoder.cpp
    analyze("policy5_linear_weight", "b_p5lm", "b_matrix")
    analyze("alpha1_conv_weight", "f_a1ca", "float_list", "array[:, 0, 0, 0]", True)
    analyze("alpha1_conv_weight", "b_a1cm", "b_matrix")
    analyze("alpha1_conv_bias", "f_a1cb", "float_list", None)
    analyze("alpha2_batch_bias", "f_a2bb", "float_list", None)
    analyze("alpha2_batch_mean", "f_a2bm", "float_list", None)
    analyze("alpha2_batch_variance", "f_a2bv", "float_list", None)
    analyze("alpha2_batch_weight", "f_a2bw", "float_list", None)
    analyze("block0_resnet1_conv_weight", "f_r1ca", "float_list", "array[:, 0, 0, 0]", True)
    analyze("block0_resnet1_conv_weight", "b_r1cm", "b_matrix")
    analyze("block0_resnet3_conv_bias", "r3cb", "float_list", None)
    analyze("block0_resnet3_conv_weight", "f_r3ca", "float_list", "array[:, 0, 0, 0]", True)
    analyze("block0_resnet3_conv_weight", "b_b0r3cm", "b_matrix")


def analyze_inputs():
   analyze("value0_input", "v0in", None)
   analyze("value1_conv_output", "v1co", None)
   analyze("value1_conv_output", "v1co", None)
   

class PrintToFile:
    def __init__(self, filename):
        self.filename = filename
        self.original_stdout = sys.stdout

    def __enter__(self):
        self.file = open(self.filename, 'w')
        sys.stdout = self.file

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self.original_stdout
        self.file.close()



# Exports the legacy (policy_head: fc) network dumped with store_values: True
# into the text/bin files read by the C++ code in cpp/.
if __name__ == "__main__":
    analyze_all()
#with PrintToFile('output.txt'):
#  analyze_dimentions()