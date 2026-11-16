#ifndef DECODER_H
#define DECODER_H

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
#include <bitset>
#include <iterator>
#include <cstring>

using tensor1D = std::vector<float>;
using tensor2D = std::vector<tensor1D>;
using tensor3D = std::vector<tensor2D>;
using tensor4D = std::vector<tensor3D>;

// Read Numpy Array
std::vector<float> readNumpyArray(const std::string& filename);

// Extract float lists
std::vector<float> extractFloatList(const std::string& filename);
std::vector<float> extractPolicyLinearAlphas(const std::string& filename);

// Extract B-Matrix
tensor1D stringToBinary(const std::string& str);
std::tuple<tensor1D, int, std::vector<int>> extractBMatrix(const std::string& filename);

// Reshape functions
void print1DVector(const tensor1D& vec);
tensor2D reshape2D(const tensor1D& flatArray, int rows, int cols);
void print2DArray(const tensor2D& vec);
tensor3D reshape3D(const tensor1D& flatArray, int dim1, int dim2, int dim3);
void print3DArray(const tensor3D& vec);
tensor4D reshape4D(const tensor1D& flatArray, int dim1, int dim2, int dim3, int dim4);
void print4DArray(const tensor4D& vec);
tensor1D flatten(const tensor4D& input);
tensor1D flatten(const tensor3D& input);
tensor1D flatten(const tensor2D& input);
tensor2D multiply2DEachRow(const tensor2D& matrix, const tensor1D& vec);
tensor2D multiply2DEachColumn(const tensor2D& matrix, const tensor1D& vec);
tensor2D multiply2DByConstant(const tensor2D& matrix, float constant);

#endif // DECODER_H

