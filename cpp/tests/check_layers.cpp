#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include "layers.h"

int main() {
    // Set the weights manually
    tensor4D weights = {
        {
            {
                {1.0f, 0.0f, -1.0f},
                {1.0f, 0.0f, -1.0f},
                {1.0f, 0.0f, -1.0f}
            }
        }
    };

    // Set the biases manually
    tensor1D biases = {0.0f};

    // Create a convolutional layer with 1 input channel, 1 output channel, kernel size 3, stride 1, padding 0
    Conv2D conv(1, 1, 3, 1, 0, weights, biases);

    // Define an input tensor with 1 channel, 5x5 size
    tensor3D input = {
        {
            {1.0f, 2.0f, 3.0f, 4.0f, 5.0f},
            {6.0f, 7.0f, 8.0f, 9.0f, 10.0f},
            {11.0f, 12.0f, 13.0f, 14.0f, 15.0f},
            {16.0f, 17.0f, 18.0f, 19.0f, 20.0f},
            {21.0f, 22.0f, 23.0f, 24.0f, 25.0f}
        }
    };

    // Perform a forward pass
    auto output = conv.forward(input);

    // Print the output
    for (const auto& channel : output) {
        for (const auto& row : channel) {
            for (const auto& elem : row) {
                std::cout << elem << " ";
            }
            std::cout << std::endl;
        }
    }

    return 0;
}

/*

int main() {
    Relu1D reluLayer1D;
    tensor1D input1 = {-1.0f, 2.0f, -3.0f, 4.0f, 0.0f};
    tensor1D output1 = reluLayer1D.forward(input1);
    std::cout << "ReLU Output: ";
    for (const float& val : output1) {
        std::cout << val << " ";
    }
    std::cout << std::endl;

    Relu2D reluLayer2D;
    tensor2D input2 = {
        {-1.0f, 2.0f, -3.0f},
        {4.0f, -5.0f, 6.0f},
        {7.0f, 8.0f, -9.0f}
    };
    tensor2D output2 = reluLayer2D.forward(input2);
    std::cout << "ReLU Output (2D Tensor):\n";
    for (const auto& row : output2) {
        for (const auto& val : row) {
            std::cout << val << " ";
        }
        std::cout << std::endl;
    }

    Relu3D reluLayer3D;
    tensor3D input3 = {
        {
            {-1.0f, 2.0f, -3.0f},
            {4.0f, -5.0f, 6.0f}
        },
        {
            {7.0f, -8.0f, 9.0f},
            {-10.0f, 11.0f, 12.0f}
        }
    };
    tensor3D output3 = reluLayer3D.forward(input3);
    std::cout << "ReLU Output (3D Tensor):\n";
    for (const auto& matrix : output3) {
        for (const auto& row : matrix) {
            for (const auto& val : row) {
                std::cout << val << " ";
            }
            std::cout << "\n";
        }
        std::cout << "-----\n";
    }
    return 0;
}


int main() {
    // Example usage with a 4D input tensor (batch_size, num_channels, height, width)
    int num_features = 2;  // 2 channels/features
    float eps = 1e-5f;     // Small epsilon for numerical stability
    float momentum = 0.9f; // Momentum for running stats
    bool affine = true;    // Use affine (learnable gamma/beta)

    // Define gamma (weights) and beta (biases)
    tensor1D gamma = {1.0f, 1.0f};  // Initialize gamma to 1
    tensor1D beta = {0.0f, 0.0f};   // Initialize beta to 0

    // Create BatchNormalization4D layer
    BatchNorm2D bnLayer(num_features, eps, momentum, affine, gamma, beta);

    // Define a 4D input tensor (batch_size = 2, num_channels = 2, height = 2, width = 2)
    tensor4D input = {
        {
            {{1.0f, 2.0f}, {3.0f, 4.0f}},  // Channel 1, Sample 1
            {{5.0f, 6.0f}, {7.0f, 8.0f}}   // Channel 2, Sample 1
        },
        {
            {{1.5f, 2.5f}, {3.5f, 4.5f}},  // Channel 1, Sample 2
            {{5.5f, 6.5f}, {7.5f, 8.5f}}   // Channel 2, Sample 2
        }
    };

    // Perform forward pass
    auto output = bnLayer.forward(input);

    // Output the result
    std::cout << "Batch Normalization Output:\n";
    for (const auto& batch : output) {
        for (const auto& channel : batch) {
            for (const auto& row : channel) {
                for (const auto& val : row) {
                    std::cout << val << " ";
                }
                std::cout << "\n";
            }
            std::cout << "-----\n";
        }
    }

    return 0;
}

int main() {
    // Example input and weights
    int in_features = 3;
    int out_features = 2;
    tensor2D weights = {
        {0.5f, 0.2f, 0.1f},  // Weights for output neuron 1
        {0.3f, 0.7f, 0.6f}   // Weights for output neuron 2
    };

    // Create the LinearLayer
    Linear layer(in_features, out_features, weights);

    // Example input
    tensor1D input = {1.0f, 2.0f, 3.0f};

    // Perform forward propagation
    tensor1D output = layer.forward(input);

    // Print the output
    std::cout << "Output: ";
    for (float value : output) {
        std::cout << value << " ";
    }
    std::cout << std::endl;

    return 0;
}

*/