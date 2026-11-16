#ifndef LAYERS_H
#define LAYERS_H


#include <vector>
using tensor1D = std::vector<float>;
using tensor2D = std::vector<tensor1D>;
using tensor3D = std::vector<tensor2D>;
using tensor4D = std::vector<tensor3D>;

tensor4D multiplyByScalar(const tensor4D& vec, float scalar);

class Conv2D {
    public:
        Conv2D(int input_channels, int output_channels, int kernel_size, int stride, int padding, tensor4D weights, tensor1D biases);
        Conv2D(int input_channels, int output_channels, int kernel_size, int stride, int padding, tensor4D weights, float bias);
        tensor4D forward(const tensor4D& input);
    private:
        int input_channels;
        int output_channels;
        int kernel_size;
        int stride;
        int padding;
        tensor4D weights;
        tensor1D biases;
};



class Relu1D {
    public:
        tensor1D forward(const tensor1D& input);
};

class Relu2D {
    public:
        tensor2D forward(const tensor2D& input);
};

class Relu3D {
    public:
        tensor3D forward(const tensor3D& input);
};

class Relu4D {
    public:
        tensor4D forward(const tensor4D& input);
};



class BatchNorm2d {
    public:
        BatchNorm2d(int num_features, float eps=1e-4);
    
        void set_params(const tensor1D& weight, const tensor1D& bias,
                        const tensor1D& mean, const tensor1D& var);
    
        tensor4D forward(const tensor4D& input);
    
    private:
        int num_features;
        float eps;
        tensor1D weight;
        tensor1D bias;
        tensor1D mean;
        tensor1D var;
};

class Linear1D {
    public:
        Linear1D(int in_features, int out_features, const tensor2D& weights);
        tensor1D forward(const tensor1D& input);

    private:
        int in_features;               // Number of input features
        int out_features;              // Number of output features
        tensor2D weights; // Weight matrix (out_features x in_features)
};

class Linear2D {
    public:
        Linear2D(int in_features, int out_features, const tensor2D& weights);
        tensor2D forward(const tensor2D& input);
    
    private:
        int in_features;
        int out_features;
        tensor2D weights;
    };

tensor1D tanhFunction(const tensor1D& vec);

#endif // LAYERS_H


