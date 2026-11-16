import numpy as np

def add_zeros(binary_string : str, n_bits : int) -> str:
    zeros_added = n_bits - len(binary_string)
    if zeros_added != 0:
        for i in range(zeros_added):
            binary_string = "0" + binary_string
    return binary_string


def convert_chars(chars : list) -> str:
    output = ""
    for char in chars:
        if char == "111111":
            output = output + "00" + char
        else:
            output = output + "01" + char
    
    return output


def divide_into_groups_of_6(input_list) -> list:
    modulo = len(input_list) % 6
    for i in range(6 - modulo):
        input_list.append(0)
    biglist = []
    for i in range(0, len(input_list), 6):
        sublist = input_list[i:i + 6]
        sublist = ''.join(map(str, sublist))
        biglist.append(sublist)
    return biglist


def split_string_into_chunks(input_string, chunk_size=6):
    modulo = len(input_string) % chunk_size
    for i in range(6 - modulo):
        input_string = input_string + "0"
    chunks = []
    for i in range(0, len(input_string), chunk_size):
        chunk = input_string[i:i + chunk_size]
        chunks.append(chunk)
    return chunks


def float_to_binary17(number: float) -> str:
    number = int(number * 10000)
    negative = False
    if number < 0:
        negative = True
        number = abs(number)
    binary_string = bin(number)[2:]
    binary_string = add_zeros(binary_string, 17)
    if negative:
        binary_string = "1" + binary_string
    else:
        binary_string = "0" + binary_string
    chars = [binary_string[:6], binary_string[6:12], binary_string[12:]]
    return convert_chars(chars)


def binary_to_text(input: str) -> str:
    # Ensure the binary string's length is a multiple of 8
    if len(input) % 8 != 0:
        print("The binary string length must be a multiple of 8.")
        return ""
    # Split the binary string into 8-bit chunks
    byte_array = [input[i:i+8] for i in range(0, len(input), 8)]
    # Convert the binary chunks to bytes
    byte_values = bytes([int(byte, 2) for byte in byte_array])
    try:
        # Decode the byte array into a string
        uncoded_string = byte_values.decode('utf-8')
        return uncoded_string
    except UnicodeDecodeError:
        print("The binary string does not represent valid UTF-8 encoding.")
        return ""


def b_matrix_to_text(array: np.ndarray) -> str:
    shapes = list(array.shape)
    dim = len(shapes)
    # Store the number of dimentions as brute text
    text = str(dim)
    # Store the dimentions size
    for integer in shapes:
      if integer < 10:
        text = text + "000" + str(integer)
      elif integer < 100:
        text = text + "00" + str(integer)
      elif integer < 1000:
        text = text + "0" + str(integer)
      else:
        text = text + str(integer)
    # Store the array data
    data = np.sign(array).astype('int32')
    data = data.flatten()
    data[data == -1] = 0
    data = data.tolist()
    chars = divide_into_groups_of_6(data)
    chars = convert_chars(chars)
    text = text + binary_to_text(chars)
    return text