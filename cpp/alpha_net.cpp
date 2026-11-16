#include "decoder.h"
#include "layers.h"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
#include <bitset>
#include <iterator>
#include <cstring>
#include <algorithm>
using tensor1D = std::vector<float>;
using tensor2D = std::vector<tensor1D>;
using tensor3D = std::vector<tensor2D>;
using tensor4D = std::vector<tensor3D>;


class ValueHead {
public:
    ValueHead(int num_filters, const std::string& data_dir) 
    : num_filters(num_filters), data_dir(data_dir) {}

    // Method to set a filter value
    tensor2D forward(tensor1D input) {
        tensor4D value0_input = reshape4D(input, 10, 24, 8, 8);
        auto[b_v1cm, n_dim, dim] = extractBMatrix(data_dir + "b_v1cm.txt");
        float value1_conv_alpha = extractFloatList(data_dir + "a_v1ca.bin")[0];
        float value1_conv_bias = extractFloatList(data_dir + "a_v1cb.bin")[0];
        tensor4D value1_conv_matrix = reshape4D(b_v1cm, dim[0], dim[1], dim[2], dim[3]);
        value1_conv_matrix = multiplyByScalar(value1_conv_matrix, value1_conv_alpha);
        Conv2D value1_conv(num_filters, 1, 1, 1, 0, value1_conv_matrix, value1_conv_bias);
        tensor4D value1_conv_output = value1_conv.forward(value0_input);
        //print1DVector(flatten(value1_conv_output));
        
        tensor1D value2_batch_bias = extractFloatList(data_dir + "a_v2bb.bin");
        tensor1D value2_batch_mean = extractFloatList(data_dir + "a_v2bm.bin");
        tensor1D value2_batch_variance = extractFloatList(data_dir + "a_v2bv.bin");
        tensor1D value2_batch_weight = extractFloatList(data_dir + "a_v2bw.bin");
        BatchNorm2d value2_batch(1, 0.0001f);
        value2_batch.set_params(value2_batch_weight, value2_batch_bias, value2_batch_mean, value2_batch_variance);
        tensor4D value2_batch_output = value2_batch.forward(value1_conv_output);
        
        Relu4D value3_relu;
        tensor4D value3_relu_output = value3_relu.forward(value2_batch_output);
        
        tensor1D value4_view = flatten(value3_relu_output);
        tensor2D value4_view_output = reshape2D(value4_view, 10, 64);

        auto[b_v5lm, v5n_dim, v5dim] = extractBMatrix(data_dir + "b_v5lm.txt");
        tensor2D value5_linear_matrix = reshape2D(b_v5lm, v5dim[0], v5dim[1]);
        tensor1D value5_linear_alphas = extractFloatList(data_dir + "f_v5la.bin");
        tensor2D value5_linear_weights = multiply2DEachColumn(value5_linear_matrix, value5_linear_alphas);
        Linear2D value5_linear(64, 256, value5_linear_weights);
        tensor2D value5_linear_output = value5_linear.forward(value4_view_output);
        
        Relu2D value6_relu;
        tensor2D value6_relu_output = value6_relu.forward(value5_linear_output);
        
        auto[b_v7lm, v7n_dim, v7dim] = extractBMatrix(data_dir + "b_v7lm.txt");
        tensor2D value7_linear_matrix = reshape2D(b_v7lm, v7dim[0], v7dim[1]);
        float value7_linear_alpha = extractFloatList(data_dir + "a_v7la.bin")[0];
        tensor2D value7_linear_weights = multiply2DByConstant(value7_linear_matrix, value7_linear_alpha);
        Linear2D value7_linear(256, 1, value7_linear_weights);
        tensor2D value7_linear_output = value7_linear.forward(value6_relu_output);

        tensor2D value8_tanh_output = reshape2D(tanhFunction(flatten(value7_linear_output)), 10, 1);
        return value8_tanh_output;
    }

private:
    int num_filters;
    std::string data_dir; 
};


class PolicyHead {
    public:
        PolicyHead(int num_filters, const std::string& data_dir) 
        : num_filters(num_filters), data_dir(data_dir) {}
    
        // Method to set a filter value
        tensor2D forward(tensor1D input) {
            tensor4D policy0_input = reshape4D(input, 10, 24, 8, 8);
            auto[b_p1cm, p_n_dim, p_dim] = extractBMatrix(data_dir + "b_p1cm.txt");
            float policy1_conv_alpha = extractFloatList(data_dir + "a_p1ca.bin")[0];
            float policy1_conv_bias = extractFloatList(data_dir + "a_p1cb.bin")[0];
            tensor4D policy1_conv_matrix = reshape4D(b_p1cm, p_dim[0], p_dim[1], p_dim[2], p_dim[3]);
            policy1_conv_matrix = multiplyByScalar(policy1_conv_matrix, policy1_conv_alpha);
            tensor1D policy1_conv_biases(2, policy1_conv_bias);
            tensor4D modified_weights(2, tensor3D(24, tensor2D(1, tensor1D(1, 0.0f))));

            // Replicate the weights for both output channels
            for (int c = 0; c < 2; ++c) {
                for (int k = 0; k < 24; ++k) {
                    for (int ki = 0; ki < 1; ++ki) {
                        for (int kj = 0; kj < 1; ++kj) {
                            modified_weights[c][k][ki][kj] = policy1_conv_matrix[0][k][ki][kj];  // Copy weights from the first channel
                        }
                    }
                }
            }

            Conv2D policy1_conv(num_filters, 2, 1, 1, 0, modified_weights, policy1_conv_bias);
            std::cout << "Calling forward pass..." << std::endl;
            tensor4D policy1_conv_output = policy1_conv.forward(policy0_input);
            std::cout << "Forward pass completed!" << std::endl;
            
            tensor1D policy2_batch_bias = extractFloatList(data_dir + "a_p2bb.bin");
            tensor1D policy2_batch_mean = extractFloatList(data_dir + "a_p2bm.bin");
            tensor1D policy2_batch_variance = extractFloatList(data_dir + "a_p2bv.bin");
            tensor1D policy2_batch_weight = extractFloatList(data_dir + "a_p2bw.bin");
            BatchNorm2d policy2_batch(2, 0.0001f);
            policy2_batch.set_params(policy2_batch_weight, policy2_batch_bias, policy2_batch_mean, policy2_batch_variance);
            tensor4D policy2_batch_output = policy2_batch.forward(policy1_conv_output);
            
            Relu4D policy3_relu;
            tensor4D policy3_relu_output = policy3_relu.forward(policy2_batch_output);
            
            tensor1D policy4_view = flatten(policy3_relu_output);
            // TODO:
            tensor2D policy4_view_output = reshape2D(policy4_view, 10, 64);
    
            auto[b_p5lm, p5n_dim, p5dim] = extractBMatrix(data_dir + "b_p5lm.txt");
            tensor2D policy5_linear_matrix = reshape2D(b_p5lm, p5dim[0], p5dim[1]);
            tensor1D policy5_linear_alphas = extractPolicyLinearAlphas(data_dir + "f_p5la.bin");
            // TODO:
            tensor2D policy5_linear_weights = multiply2DEachColumn(policy5_linear_matrix, policy5_linear_alphas);
            Linear2D policy5_linear(64, 4608, policy5_linear_weights);
            tensor2D policy5_linear_output = policy5_linear.forward(policy4_view_output);
            return policy5_linear_output;
        }
    
    private:
        int num_filters;
        std::string data_dir; 
    };


int main() {
    //tensor1D input = readNumpyArray("data/value0_input.bin");
    //ValueHead value_layer(24, "data/");
    //tensor2D value_output = value_layer.forward(input);
    tensor1D input = readNumpyArray("data/policy0_input.bin");
    PolicyHead policy_layer(24, "data/");
    tensor2D policy_output = policy_layer.forward(input);
    return 0;
}