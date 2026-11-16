#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include "layers.h" // Include the header file

#include <vector>
using tensor1D = std::vector<float>;
using tensor2D = std::vector<tensor1D>;
using tensor3D = std::vector<tensor2D>;
using tensor4D = std::vector<tensor3D>;

tensor4D multiplyByScalar(const tensor4D& vec, float scalar) {
    tensor4D result = vec;
    // Iterate over each element and multiply by scalar
    for (int i = 0; i < vec.size(); ++i) {
        for (int j = 0; j < vec[i].size(); ++j) {
            for (int k = 0; k < vec[i][j].size(); ++k) {
                for (int l = 0; l < vec[i][j][k].size(); ++l) {
                    result[i][j][k][l] *= scalar;
                }
            }
        }
    }
    return result;
}


// Constructor implementation with biases as tensor1D
Conv2D::Conv2D(int input_channels, int output_channels, int kernel_size, int stride, int padding, tensor4D weights, tensor1D biases)
    : input_channels(input_channels), output_channels(output_channels), kernel_size(kernel_size), stride(stride), padding(padding), weights(weights), biases(biases) {
        std::cout << "Biases initialized with size: " << biases.size() << std::endl;
    }

// Constructor implementation with biases as a single float
Conv2D::Conv2D(int input_channels, int output_channels, int kernel_size, int stride, int padding, tensor4D weights, float bias)
    : input_channels(input_channels), output_channels(output_channels), kernel_size(kernel_size), stride(stride), padding(padding), weights(weights), biases(tensor1D(output_channels, bias)) {
    std::cout << "Biases initialized with size: " << biases.size() << std::endl;
}

tensor4D Conv2D::forward(const tensor4D& input) {
    std::cout << "Entering forward function..." << std::endl;

    int batch_size = input.size();  // Number of batches
    int input_height = input[0][0].size();  // Height of the input image
    int input_width = input[0][0][0].size();  // Width of the input image

    // Calculate the output dimensions
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    // Initialize the output tensor (batch_size x output_channels x output_height x output_width)
    tensor4D output(batch_size, tensor3D(output_channels, tensor2D(output_height, tensor1D(output_width, 0.0f))));

    for (int b = 0; b < batch_size; ++b) {
        std::cout << "Processing Batch " << b << std::endl;
        for (int c = 0; c < output_channels; ++c) {
            std::cout << "  Processing Channel " << c << std::endl;
            for (int i = 0; i < output_height; ++i) {
                std::cout << "    Processing Height " << i << std::endl;
                for (int j = 0; j < output_width; ++j) {
                    std::cout << "      Processing Width " << j << std::endl;
                    float value = 0.0f;
                    for (int k = 0; k < input_channels; ++k) {
                        for (int ki = 0; ki < kernel_size; ++ki) {
                            for (int kj = 0; kj < kernel_size; ++kj) {
                                int x = i * stride + ki - padding;
                                int y = j * stride + kj - padding;
    
                                if (x >= 0 && x < input_height && y >= 0 && y < input_width) {
                                    std::cout << "        Accessing input[" << b << "][" << k << "][" << x << "][" << y << "]" << std::endl;
                                    std::cout << "        Accessing weights[" << c << "][" << k << "][" << ki << "][" << kj << "]" << std::endl;
                                    value += input[b][k][x][y] * weights[c][k][ki][kj];
                                } else {
                                    std::cout << "        Skipping invalid access at (" << x << ", " << y << ")" << std::endl;
                                }
                            }
                        }
                    }
                    value += biases[c];  // Access bias
                    std::cout << "        Accessing bias[" << c << "]: " << biases[c] << std::endl;
    
                    // Set the output value
                    output[b][c][i][j] = value;
                }
            }
        }
    }
    
    std::cout << "Exiting forward function..." << std::endl;
    return output;
}

tensor1D Relu1D::forward(const tensor1D& input) {
    tensor1D output(input.size());
    // Apply ReLU: output = max(0, input)
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = std::max(0.0f, input[i]);
    }
    return output;
}

tensor2D Relu2D::forward(const tensor2D& input) {
    tensor2D output(input.size(), tensor1D(input[0].size()));

    // Apply ReLU: output[i][j] = max(0, input[i][j])
    for (size_t i = 0; i < input.size(); ++i) {
        for (size_t j = 0; j < input[i].size(); ++j) {
            output[i][j] = std::max(0.0f, input[i][j]);
        }
    }
    return output;
}

tensor3D Relu3D::forward(const tensor3D& input) {
    tensor3D output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i].resize(input[i].size());
        for (size_t j = 0; j < input[i].size(); ++j) {
            output[i][j].resize(input[i][j].size());
            for (size_t k = 0; k < input[i][j].size(); ++k) {
                output[i][j][k] = std::max(0.0f, input[i][j][k]);
            }
        }
    }
    return output;
}


tensor4D Relu4D::forward(const tensor4D& input) {
    tensor4D output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i].resize(input[i].size());
        for (size_t j = 0; j < input[i].size(); ++j) {
            output[i][j].resize(input[i][j].size());
            for (size_t k = 0; k < input[i][j].size(); ++k) {
                output[i][j][k].resize(input[i][j][k].size());
                for (size_t l = 0; l < input[i][j][k].size(); ++l) {
                    output[i][j][k][l] = std::max(0.0f, input[i][j][k][l]);
                }
            }
        }
    }
    return output;
}



BatchNorm2d::BatchNorm2d(int num_features, float eps)
    : num_features(num_features), eps(eps) {}

void BatchNorm2d::set_params(const tensor1D& weight, const tensor1D& bias,
                             const tensor1D& mean, const tensor1D& var) {
    this->weight = weight;
    this->bias = bias;
    this->mean = mean;
    this->var = var;
}

tensor4D BatchNorm2d::forward(const tensor4D& input) {
    int N = input.size();    // Batch size
    int C = input[0].size(); // Number of channels
    int H = input[0][0].size(); // Height
    int W = input[0][0][0].size(); // Width

    tensor4D output(N, tensor3D(C, tensor2D(H, tensor1D(W))));

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    float normalized = (input[n][c][h][w] - mean[c]) / std::sqrt(var[c] + eps);
                    output[n][c][h][w] = weight[c] * normalized + bias[c];
                }
            }
        }
    }

    return output;
}

// Constructor to initialize the layer with input size, output size, and weights
Linear1D::Linear1D(int in_features, int out_features, const tensor2D& weights)
    : in_features(in_features), out_features(out_features), weights(weights) {
    
    if (weights.size() != out_features || weights[0].size() != in_features) {
        throw std::invalid_argument("Weight dimensions are inconsistent with in_features and out_features.");
    }
}
    
// Forward propagation: Computes the output of the layer
tensor1D Linear1D::forward(const tensor1D& input) {
    if (input.size() != in_features) {
        throw std::invalid_argument("Input size does not match in_features.");
    }

    tensor1D output(out_features, 0.0f);

    // Perform the matrix-vector multiplication (weights * input)
    for (int i = 0; i < out_features; ++i) {
        for (int j = 0; j < in_features; ++j) {
            output[i] += weights[i][j] * input[j];
        }
    }

    return output;
}


// Constructor to initialize the layer with input size, output size, and weights
Linear2D::Linear2D(int in_features, int out_features, const tensor2D& weights)
    : in_features(in_features), out_features(out_features), weights(weights) {

    if (weights.size() != out_features || weights[0].size() != in_features) {
        throw std::invalid_argument("Weight dimensions are inconsistent with in_features and out_features.");
    }
}

// Forward propagation: Computes the output of the layer
tensor2D Linear2D::forward(const tensor2D& input) {
    if (input.empty() || input[0].size() != in_features) {
        throw std::invalid_argument("Input size does not match in_features.");
    }

    tensor2D output(input.size(), tensor1D(out_features, 0.0f));

    // Perform the matrix-matrix multiplication (weights * input)
    for (size_t b = 0; b < input.size(); ++b) {
        for (int i = 0; i < out_features; ++i) {
            for (int j = 0; j < in_features; ++j) {
                output[b][i] += weights[i][j] * input[b][j];
            }
        }
    }

    return output;
}

tensor1D tanhFunction(const tensor1D& vec) {
    tensor1D result(vec.size());

    for (size_t i = 0; i < vec.size(); ++i) {
        result[i] = std::tanh(vec[i]);
    }

    return result;
}

/*
int main() {
    // Define the number of features
    int num_features = 3;
    
    // Create a BatchNorm2d instance
    BatchNorm2d batch_norm(num_features);
    
    // Define the parameters
    tensor1D weight = {1.0f, 0.5f, 2.0f};
    tensor1D bias = {0.0f, 0.1f, -0.1f};
    tensor1D mean = {0.5f, 0.5f, 0.5f};
    tensor1D var = {0.01f, 0.01f, 0.01f};
    
    // Set the parameters
    batch_norm.set_params(weight, bias, mean, var);
    
    // Define an input tensor
    tensor4D input = {{{{0.6f, 0.4f}, {0.5f, 0.5f}},
                       {{0.3f, 0.7f}, {0.2f, 0.8f}},
                       {{0.9f, 0.1f}, {0.4f, 0.6f}}}};
    
   // Perform the forward pass
   tensor4D output = batch_norm.forward(input);
    
   // Print the output tensor
   for (int n = 0; n < output.size(); ++n) {
       for (int c = 0; c < output[n].size(); ++c) {
           for (int h = 0; h < output[n][c].size(); ++h) {
               for (int w = 0; w < output[n][c][h].size(); ++w) {
                   std::cout << "output[" << n << "][" << c << "][" << h << "][" << w << "] = "
                             << output[n][c][h][w] << std::endl;
               }
           }
       }
   }
   return 0;

}
   */