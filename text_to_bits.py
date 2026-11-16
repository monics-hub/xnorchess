import numpy as np

def text_to_binary(input_string) -> str:
    byte_data = input_string.encode('utf-8')
    binary_string = ''.join(format(byte, '08b') for byte in byte_data)
    chars = [binary_string[i : i+8] for i in range(0, len(binary_string), 8)]
    output = ""
    for char in chars:
        output = output + char[2:]
    return output


def binary_to_int(binary_string: str) -> int:
    return int(binary_string, 2)


def binary_to_float17(binary_string: str):
    sign = binary_string[0]
    fraction = binary_to_int(binary_string[1:])
    output = fraction / 10000
    if sign == '1':
        output = - output
    return output


def split_string(input_string: str, size: int) -> list:
    if size <= 0:
        raise ValueError("Size must be a positive integer.")
    return [input_string[i:i+size] for i in range(0, len(input_string), size)]


def file_to_array(file_path, b_matrix = False):
    f = open(file_path, "r")
    text =  f.read()
    # Header written by bits_to_text.b_matrix_to_text: the number of dimensions
    # (1 digit) followed by every dimension as 4 decimal digits, e.g. "246080064".
    dim = int(text[0])
    shapes = [int(text[1 + 4 * i: 5 + 4 * i]) for i in range(dim)]
    data_index = 1 + 4 * dim
    data = text[data_index:]
    data = text_to_binary(data)
    if b_matrix:
        data = data[:int(np.prod(shapes))]     # drop the padding bits of the last character
    if b_matrix:
        values = []
        for value in list(data):
            if value == '0':
                values.append(-1)
            else:
                values.append(1)
    else:
        values  = []
        chars = split_string(data, 18)
        for char in chars:
            rational = binary_to_float17(char)
            values.append(rational)
    array = np.array(values)
    array = array.reshape(tuple(shapes))
    return array