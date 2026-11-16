#include "decoder.h"
#include "layers.h"

// Read Numpy Array
std::vector<float> readNumpyArray(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Could not open file");
    }

    // Get the size of the file
    file.seekg(0, std::ios::end);
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    // Read the file content into a vector of bytes
    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) {
        throw std::runtime_error("Error reading file");
    }

    // Convert bytes to floats
    std::vector<float> floatVector(size / sizeof(float));
    std::memcpy(floatVector.data(), buffer.data(), floatVector.size() * sizeof(float));

    return floatVector;
}

template <typename T>
void printVector(const std::vector<T>& vec) {
    for (const auto& value : vec) {
        std::cout << value << " ";
    }
    std::cout << std::endl;
}

// Extract float lists
std::vector<float> extractFloatList(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Could not open file");
    }

    // Get the size of the file
    file.seekg(0, std::ios::end);
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    // Read the file content into a vector of bytes
    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) {
        throw std::runtime_error("Error reading file");
    }

    // Convert bytes to floats
    std::vector<float> floatVector(size / sizeof(float));
    std::memcpy(floatVector.data(), buffer.data(), size);

    return floatVector;
}

std::vector<float> extractPolicyLinearAlphas(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Could not open file");
    }

    // Get the size of the file
    file.seekg(0, std::ios::end);
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    // Read the file content into a vector of bytes
    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) {
        throw std::runtime_error("Error reading file");
    }

    // Convert bytes to int16_t and then to float
    std::vector<float> floatVector(size / sizeof(int16_t));
    for (size_t i = 0; i < floatVector.size(); ++i) {
        int16_t value;
        std::memcpy(&value, &buffer[i * sizeof(int16_t)], sizeof(int16_t));
        floatVector[i] = static_cast<float>(value) / 10000.0f;
    }

    return floatVector;
}

// Extract B-Matrix
tensor1D stringToBinary(const std::string& str) {
    tensor1D binaryList;
    for (char c : str) {
        std::bitset<8> binary(c);
        for (int i = binary.size(); i > 0; --i) {
            binaryList.push_back(static_cast<float>(binary[i - 1]));
        }
    }
    return binaryList;
}

std::tuple<tensor1D, int, std::vector<int>> extractBMatrix(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) {
        throw std::runtime_error("Could not open file");
    }
    std::string numString;
    numString.assign((std::istreambuf_iterator<char>(file)),
                     std::istreambuf_iterator<char>());

    int length = numString.length();
    int n_dim = numString[0] - '0';
    std::cout << n_dim << std::endl;

    std::vector<int> dimensions(n_dim);
    for (int i = 0; i < n_dim; ++i) {
        int start = i * 4 + 1;
        if (start + 4 <= length) {
            std::string dimension = numString.substr(start, 4);
            dimensions[i] = std::stoi(dimension);
        } else {
            std::string dimension = numString.substr(start);
            dimensions[i] = std::stoi(dimension);
        }
        std::cout << dimensions[i] << " ";
    }
    std::cout << std::endl;

    int num_elements = 1;
    for (int i = 0; i < n_dim; ++i) {
        num_elements *= dimensions[i];
    }

    std::cout << num_elements << std::endl;

    std::string dataString = numString.substr(n_dim * 4 + 1, length - (n_dim * 4 + 1));
    tensor1D dataVector = stringToBinary(dataString);

    // Erase the first two characters of each byte
    for (int i = dataVector.size() - 1; i >= 0; --i) {
        if (i % 8 == 0 || i % 8 == 1) {
            dataVector.erase(dataVector.begin() + i);
        }
    }

    // Erase the zeros if the dataVector size does not match with num_elements
    int elementsDiff = dataVector.size() - num_elements;
    if (elementsDiff > 0 && elementsDiff < 8) {
        dataVector.erase(dataVector.end() - elementsDiff, dataVector.end());
    } else {
        std::cout << "The difference between the dataVector size and the expected number of elements is: " << elementsDiff << std::endl;
    }
    std::cout << std::endl;

    // Replace 0 with -1
    for (float& value : dataVector) {
        if (value == 0) {
            value = -1;
        }
    }

    return std::make_tuple(dataVector, n_dim, dimensions);
}

// Reshape functions
void print1DVector(const tensor1D& vec) {
    for (float value : vec) {
        std::cout << value << " ";
    }
    std::cout << std::endl;
}

tensor2D reshape2D(const tensor1D& flatArray, int rows, int cols) {
    if (rows * cols != flatArray.size()) {
        std::cout << "Rows: " << rows << ", Columns: " << cols << ", vectorSize: " << flatArray.size() << std::endl;  
        throw std::invalid_argument("The total number of elements does not match the specified shape");
    }
    tensor2D reshape2DArray(rows, tensor1D(cols));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            reshape2DArray[i][j] = flatArray[i * cols + j];
        }
    }
    return reshape2DArray;
}

void print2DArray(const tensor2D& vec) {
    for (size_t i = 0; i < vec.size(); ++i) {
        for (size_t j = 0; j < vec[i].size(); ++j) {
            std::cout << vec[i][j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}

tensor3D reshape3D(const tensor1D& flatArray, int dim1, int dim2, int dim3) {
    if (dim1 * dim2 * dim3 != flatArray.size()) {
        throw std::invalid_argument("The total number of elements does not match the specified shape");
    }

    tensor3D reshapedArray(dim1, tensor2D(dim2, tensor1D(dim3)));
    for (int i = 0; i < dim1; ++i) {
        for (int j = 0; j < dim2; ++j) {
            for (int k = 0; k < dim3; ++k) {
                reshapedArray[i][j][k] = flatArray[i * dim2 * dim3 + j * dim3 + k];
            }
        }
    }
    return reshapedArray;
}

void print3DArray(const tensor3D& vec) {
    for (size_t i = 0; i < vec.size(); ++i) {
        for (size_t j = 0; j < vec[i].size(); ++j) {
            for (size_t k = 0; k < vec[i][j].size(); ++k) {
                std::cout << vec[i][j][k] << " ";
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }
}

tensor4D reshape4D(const tensor1D& flatArray, int dim1, int dim2, int dim3, int dim4) {
    if (dim1 * dim2 * dim3 * dim4 != flatArray.size()) {
        throw std::invalid_argument("The total number of elements does not match the specified shape");
    }

    tensor4D reshapedArray(dim1, tensor3D(dim2, tensor2D(dim3, tensor1D(dim4))));
    for (int i = 0; i < dim1; ++i) {
        for (int j = 0; j < dim2; ++j) {
            for (int k = 0; k < dim3; ++k) {
                for (int l = 0; l < dim4; ++l) {
                    reshapedArray[i][j][k][l] = flatArray[i * dim2 * dim3 * dim4 + j * dim3 * dim4 + k * dim4 + l];
                }
            }
        }
    }
    return reshapedArray;
}

void print4DArray(const tensor4D& vec) {
    int dim1 = vec.size();
    int dim2 = dim1 > 0 ? vec[0].size() : 0;
    int dim3 = dim2 > 0 ? vec[0][0].size() : 0;
    int dim4 = dim3 > 0 ? vec[0][0][0].size() : 0;

    for (size_t i = 0; i < vec.size(); ++i) {
        for (size_t j = 0; j < vec[i].size(); ++j) {
            for (size_t k = 0; k < vec[i][j].size(); ++k) {
                for (size_t l = 0; l < vec[i][j][k].size(); ++l) {
                    std::cout << vec[i][j][k][l] << " ";
                }
                std::cout << std::endl;
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }
    std::cout << "Dimensions of tensor4D: (" << dim1 << ", " << dim2 << ", " << dim3 << ", " << dim4 << ")" << std::endl;
}


tensor1D flatten(const tensor4D& input) {
    tensor1D output;
    for (const auto& batch : input) {
        for (const auto& channel : batch) {
            for (const auto& row : channel) {
                for (const auto& value : row) {
                    output.push_back(value);
                }
            }
        }
    }
    return output;
}


tensor1D flatten(const tensor3D& input) {
    tensor1D output;
    for (const auto& channel : input) {
        for (const auto& row : channel) {
            for (const auto& value : row) {
                output.push_back(value);
            }
        }
    }
    return output;
}

tensor1D flatten(const tensor2D& input) {
    tensor1D output;
    for (const auto& row : input) {
        for (const auto& value : row) {
            output.push_back(value);
        }
    }
    return output;
}


tensor2D multiply2DEachRow(const tensor2D& matrix, const tensor1D& vec) {
    tensor2D result = matrix;
    
    for (size_t i = 0; i < result.size(); ++i) {
        for (size_t j = 0; j < result[i].size(); ++j) {
            result[i][j] *= vec[j];
        }
    }
    return result;
}


tensor2D multiply2DEachColumn(const tensor2D& matrix, const tensor1D& vec) {
    tensor2D result = matrix;
    
    for (size_t i = 0; i < result.size(); ++i) {
        for (size_t j = 0; j < result[i].size(); ++j) {
            result[i][j] *= vec[i];
        }
    }
    return result;
}


tensor2D multiply2DByConstant(const tensor2D& matrix, float constant) {
    tensor2D result = matrix;
    for (size_t i = 0; i < result.size(); ++i) {
        for (size_t j = 0; j < result[i].size(); ++j) {
            result[i][j] *= constant;
        }
    }
    return result;
}
