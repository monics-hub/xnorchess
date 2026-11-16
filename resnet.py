"""
This class codifies of the neccessary layers for the resnet. For more information:
    - Original base code (jackdawkins11): 
        https://github.com/jackdawkins11/pytorch-alpha-zero/blob/master/AlphaZeroNetwork.py
    - Resnet paper: https://arxiv.org/abs/1512.03385
    - How to code a resnet in Pytorch: https://www.youtube.com/watch?v=DkNIBBBvcPs
    - How to view a model summary Pytoch: 
        https://stackoverflow.com/questions/42480111/how-do-i-print-the-model-summary-in-pytorch
"""
# Python modules
import yaml
import torch
import torch.nn as nn
import sys
import numpy as np

# Own modules
with open('config.yml', 'r') as file:
    config = yaml.safe_load(file)
xnor_net = config["xnor_net"]
arrays_dir = config["arrays_dir"]
data_dir = config["data_dir"]
store_values = config["store_values"]
sys.path.append(config["project_dir"])
from xnor_cnn import *


class ResidualBlock(nn.Module):
    def __init__(self, num_filters: int, xnor: bool):
        """
            num_filters (int) the number of filters in the conv layers. Assumes this is the
            same as the number of input channels
        """
        super().__init__()
        kernel = config["resnet_kernel_size"]
        stride = config["resnet_stride"]
        padding = config["resnet_padding"]
        self.xnor = xnor
        if self.xnor:
            self.conv1 = XNORConv2d(num_filters, num_filters, kernel, stride, padding, bias = False)
            self.relu1 = nn.ReLU(inplace = True)
            self.conv2 = XNORConv2d(num_filters, num_filters, kernel, stride, padding)
            self.relu2 = nn.ReLU(inplace = True)
        else:
            self.conv1 = nn.Conv2d(num_filters, num_filters, kernel, stride, padding, bias = False)
            self.bn1 = nn.BatchNorm2d(num_filters)
            self.relu1 = nn.ReLU()
            self.conv2 = nn.Conv2d(num_filters, num_filters, kernel, stride, padding)
            self.bn2 = nn.BatchNorm2d(num_filters)
            self.relu2 = nn.ReLU()

    def __call__(self, index: int, x: torch.Tensor) -> torch.Tensor:
        residual = x
        if store_values:
            np.save(f"{arrays_dir}block{index}_resnet0_input.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(f"{data_dir}block{index}_resnet0_input.bin")

        x = self.conv1(x)
        if store_values:
            np.save(f"{arrays_dir}block{index}_resnet1_conv_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(f"{data_dir}block{index}_resnet1_conv_output.bin")
            np.save(f"{arrays_dir}block{index}_resnet1_conv_weight.npy", self.conv1.conv.weight.detach().numpy())

        if not self.xnor:
            x = self.bn1(x)

        x = self.relu1(x)
        if store_values:
            np.save(f"{arrays_dir}block{index}_resnet2_relu_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(f"{data_dir}block{index}_resnet2_relu_output.bin")
        
        x = self.conv2(x)
        if store_values:
            np.save(f"{arrays_dir}block{index}_resnet3_conv_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(f"{data_dir}block{index}_resnet3_conv_output.bin")
            np.save(f"{arrays_dir}block{index}_resnet3_conv_weight.npy", self.conv2.conv.weight.detach().numpy())
            np.save(f"{arrays_dir}block{index}_resnet3_conv_bias.npy", self.conv2.conv.bias.detach().numpy())

        if not self.xnor:
            x = self.bn2(x)
        
        x += residual
        if store_values:
            np.save(f"{arrays_dir}block{index}_resnet4_residual_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(f"{data_dir}block{index}_resnet4_residual_output.bin")

        x = self.relu2(x)
        if store_values:
            np.save(f"{arrays_dir}block{index}_resnet5_relu_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(f"{data_dir}block{index}_resnet5_relu_output.bin")
        return x
    
    def update_gradient(self):
        self.conv1.update_gradient()
        self.conv2.update_gradient()