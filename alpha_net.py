"""
This class codifies of the neccessary layers for the resnet. For more information:
    - Original base code (jackdawkins11): 
        https://github.com/jackdawkins11/pytorch-alpha-zero/blob/master/AlphaZeroNetwork.py
    - How AlphaGo was created: https://www.youtube.com/watch?v=WXuK6gekU1Y
    - Alpha Zero from Scratch: https://www.youtube.com/watch?v=wuSQpLinRB4
    - Why not use Reinforcement Learning: 
        https://hengbin.medium.com/training-budget-alphazero-to-play-chess-with-an-8-month-gpu-in-pytorch-d8e3d2556c16

To see weights:
        for name, param in self.fc1.named_parameters():
            print(name, param.data.shape, param.data.dtype, param)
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
sys.path.append(config["project_dir"])
arrays_dir = config["arrays_dir"]
data_dir = config["data_dir"]
store_values = config["store_values"]
from xnor_cnn import *
from resnet import *


class ValueHead(nn.Module):
    def __init__(self, input_channels: int):
        """
            Estimated size for 1024 filters is 17,728 bits or 2,954* bytes.
            conv1 size = kernels + 32 bits
            bn1 size = 32 bits
            f1 size = 16,384 bits
            f2 size = 272 bits. 
        """
        super().__init__()
        kernel = config["value_conv_kernel_size"]
        output_channels = config["value_conv_output_channels"]
        linear_in = config["value_linear_in"]
        linear_mid = config["value_linear_mid"]
        linear_out = config["value_linear_out"]
        if xnor_net:
            self.conv = XNORConv2d(input_channels, output_channels, kernel, padding = 0)
            self.bn = nn.BatchNorm2d(output_channels, eps=1e-4, momentum=0.1, affine=True)
            self.relu1 = nn.ReLU(inplace=True)
            self.fc1 = XNORLinear(linear_in, linear_mid, bias = False)
            self.relu2 = nn.ReLU()
            self.fc2 = XNORLinear(linear_mid, linear_out, bias = False)
        else:
            self.conv = nn.Conv2d(input_channels, output_channels, kernel, padding = 0)
            self.bn = nn.BatchNorm2d(output_channels)
            self.relu1 = nn.ReLU(inplace = False)
            self.fc1 = nn.Linear(linear_in, linear_mid, bias = False)
            self.relu2 = nn.ReLU()
            self.fc2 = nn.Linear(linear_mid, linear_out, bias = False)
        self.tanh = nn.Tanh()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
            LAYERS: 4 (1 conv, 1 batchnorm, 2 linear)
            INPUT: a tensor of size 250 x 32 x 8 x 8
            OUTPUT: a tensor of size 250 x 1
        """
        if store_values:
            np.save(arrays_dir + "value0_input.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "value0_input.bin")

        x = self.conv(x)
        if store_values:
            np.save(arrays_dir + "value1_conv_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "value1_conv_output.bin")
            np.save(arrays_dir + "value1_conv_weight.npy", self.conv.conv.weight.detach().numpy())
            np.save(arrays_dir + "value1_conv_bias.npy", self.conv.conv.bias.detach().numpy())

        x = self.bn(x)
        if store_values:
            np.save(arrays_dir + "value2_batch_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "value2_batch_output.bin")
            np.save(arrays_dir + "value2_batch_weight.npy", self.bn.weight.detach().numpy())
            np.save(arrays_dir + "value2_batch_bias.npy", self.bn.bias.detach().numpy())
            np.save(arrays_dir + "value2_batch_variance.npy", self.bn.running_var.detach().numpy())
            np.save(arrays_dir + "value2_batch_mean.npy", self.bn.running_mean.detach().numpy())
        
        x = self.relu1(x)
        if store_values:
            np.save(arrays_dir + "value3_relu_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "value3_relu_output.bin")

        x = x.view(x.shape[0], config["value_linear_in"])
        if store_values:
            np.save(arrays_dir + "value4_view_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "value4_view_output.bin")

        x = self.fc1(x)
        if store_values:
            np.save(arrays_dir + "value5_linear_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "value5_linear_output.bin")
            np.save(arrays_dir + "value5_linear_weight.npy", self.fc1.linear.weight.detach().numpy())

        x = self.relu2(x)
        if store_values:
            np.save(arrays_dir + "value6_relu_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "value6_relu_output.bin")

        x = self.fc2(x)
        if store_values:
            np.save(arrays_dir + "value7_linear_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "value7_linear_output.bin")
            np.save(arrays_dir + "value7_linear_weight.npy", self.fc2.linear.weight.detach().numpy())

        x = self.tanh(x)
        if store_values:
            np.save(arrays_dir + "value8_tanh_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "value8_tanh_output.bin")
        return x



class PolicyHead(nn.Module):
    def __init__(self, input_channels: int):
        super().__init__()
        self.input_channels = input_channels
        output_channels = config["policy_conv_output_channels"] # default 2
        kernel = config["policy_conv_kernel_size"] #default 1
        if xnor_net:
            self.conv = XNORConv2d(input_channels, output_channels, kernel, padding = 0)
        else:
            self.conv = nn.Conv2d(input_channels, output_channels, kernel, padding = 0)
        self.bn = nn.BatchNorm2d(output_channels, eps=1e-4, momentum=0.1, affine=True)
        self.relu = nn.ReLU(inplace=True)
        linear_input_channels = config["policy_linear_input_channels"] #default 128
        linear_output_channels = config["policy_linear_output_channels"] #default 4608
        if xnor_net:
            self.fc = XNORLinear(linear_input_channels, linear_output_channels, bias = False) #bias is set to False to economize
        else:
            self.fc = nn.Linear(linear_input_channels, linear_output_channels)
        
            
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
            LAYERS: 3 (1 conv, 1 batchnorm, 1 linear)
            INPUT: of size 250 x 32 x 8 x 8
            OUTPUT: of size 250 x 4608
        """
        if store_values:
            np.save(arrays_dir + "policy0_input.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "policy0_input.bin")

        x = self.conv(x)
        if store_values:
            np.save(arrays_dir + "policy1_conv_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "policy1_conv_output.bin")
            np.save(arrays_dir + "policy1_conv_output.npy", x.detach().numpy())
            np.save(arrays_dir + "policy1_conv_weight.npy", self.conv.conv.weight.detach().numpy())
            np.save(arrays_dir + "policy1_conv_bias.npy", self.conv.conv.bias.detach().numpy())
        
        x = self.bn(x)
        if store_values:
            np.save(arrays_dir + "policy2_batch_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "policy2_batch_output.bin")
            np.save(arrays_dir + "policy2_batch_weight.npy", self.bn.weight.detach().numpy())
            np.save(arrays_dir + "policy2_batch_bias.npy", self.bn.bias.detach().numpy())
            np.save(arrays_dir + "policy2_batch_variance.npy", self.bn.running_var.detach().numpy())
            np.save(arrays_dir + "policy2_batch_mean.npy", self.bn.running_mean.detach().numpy())
        
        x = self.relu(x)
        if store_values:
            np.save(arrays_dir + "policy3_relu_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "policy3_relu_output.bin")
            np.save(arrays_dir + "policy3_relu_output.npy", x.detach().numpy())
        
        x = x.view(x.shape[0], config["policy_linear_input_channels"])
        if store_values:
            np.save(arrays_dir + "policy4_view_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "policy4_view_output.bin")
            np.save(arrays_dir + "policy4_view_output.npy", x.detach().numpy())
        
        x = self.fc(x)
        if store_values:
            np.save(arrays_dir + "policy5_linear_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "policy5_linear_output.bin")
            np.save(arrays_dir + "policy5_linear_weight.npy", self.fc.linear.weight.detach().numpy())
        return x



class AlphaZeroNet(nn.Module):
    """
    Neural network with AlphaZero architecture.
    """
    def __init__(self, num_blocks: int, num_filters: int):
        """
            num_blocks (int) the number of residual blocks
            filters_per_conv (int) the number of filters in each conv layer
        """
        super().__init__()
        input_planes = config["input_planes"]
        kernel = config["alpha_kernel_size"]
        if xnor_net:
            self.conv = XNORConv2d(input_planes, num_filters, kernel, padding = 1)
            self.bn = nn.BatchNorm2d(num_filters, eps=1e-4, momentum=0.1, affine=True)
            self.relu = nn.ReLU(inplace=True)
        else:
            self.conv = nn.Conv2d(input_planes, num_filters, kernel, padding = 1)
            self.bn = nn.BatchNorm2d(num_filters)
            self.relu = nn.ReLU(inplace = False)
        residualBlocks = [ResidualBlock(num_filters, xnor = xnor_net) for i in range(num_blocks)]
        self.residualBlocks = nn.ModuleList(residualBlocks)
        self.valueHead = ValueHead(num_filters)
        self.policyHead = PolicyHead(num_filters)
        self.softmax1 = nn.Softmax(dim = 1)
        self.mseLoss = nn.MSELoss()
        self.crossEntropyLoss = nn.CrossEntropyLoss()


    def __call__(self, x: torch.Tensor, valueTarget:torch.Tensor = None, 
                 policyTarget:torch.Tensor = None, policyMask:torch.Tensor = None):
        """
            LAYERS: 9 + #ResBlocks (2 conv per block)
            input x: represents the position as a collection a torch tensor of 
                dim 250 x 16 x 8 x 8 consisting of 1 and -1
            valueTarget: a tensor of 1, -1, 0
            policyTarget: torch tensor of ints
            policyMask: is the legal move mask
        """
        if store_values:
            np.save(arrays_dir + "alpha0_input.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "alpha0_input.bin", sep='', format='%s')

        x = self.conv(x)
        if store_values:
            np.save(arrays_dir + "alpha1_conv_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "alpha1_conv_output.bin")
            np.save(arrays_dir + "alpha1_conv_weight.npy", self.conv.conv.weight.detach().numpy())
            np.save(arrays_dir + "alpha1_conv_bias.npy", self.conv.conv.bias.detach().numpy())
        
        x = self.bn(x)
        if store_values:
            np.save(arrays_dir + "alpha2_batch_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "alpha2_batch_output.bin")
            np.save(arrays_dir + "alpha2_batch_weight.npy", self.bn.weight.detach().numpy())
            np.save(arrays_dir + "alpha2_batch_bias.npy", self.bn.bias.detach().numpy())
            np.save(arrays_dir + "alpha2_batch_variance.npy", self.bn.running_var.detach().numpy())
            np.save(arrays_dir + "alpha2_batch_mean.npy", self.bn.running_mean.detach().numpy())
        
        x = self.relu(x)
        if store_values:
            np.save(arrays_dir + "alpha3_relu_output.npy", x.detach().numpy())
            x.detach().numpy().astype(np.float32).tofile(data_dir + "alpha3_relu_output.bin")

        for index, block in enumerate(self.residualBlocks):
            x = block(index, x)
        # No more CNN layers -----------------------------------------------------------
        value = self.valueHead(x)

        policy = self.policyHead(x)

        if self.training:
            valueLoss = self.mseLoss(value, valueTarget)
            policyTarget = policyTarget.view(policyTarget.shape[0])
            policyLoss = self.crossEntropyLoss(policy, policyTarget)
            
            return valueLoss, policyLoss

        else:
            if store_values:
                np.save(arrays_dir + "alpha4_policymask_input.npy", policyMask.detach().numpy())
                policyMask.detach.numpy().astype(np.float32).tofile(data_dir + "alpha4_policymask_input.bin")

            policyMask = policyMask.view(policyMask.shape[0], -1)
            if store_values:
                np.save(arrays_dir + "alpha5_policymask_view.npy", policyMask.detach().numpy())
                policyMask.detach.numpy().astype(np.float32).tofile(data_dir + "alpha5_policymask_view.bin")
            
            policy_exp = torch.exp(policy)
            if store_values:
                np.save(arrays_dir + "alpha6_policyexp.npy", policy_exp.detach().numpy())
                policy_exp.detach.numpy().astype(np.float32).tofile(data_dir + "alpha6_policyexp.bin")

            policy_exp *= policyMask.type(torch.float32)
            if store_values:
                np.save(arrays_dir + "alpha7_policyexp_product.npy", policy_exp.detach().numpy())
                policy_exp.detach.numpy().astype(np.float32).tofile(data_dir + "alpha7_policyexp_product.bin")

            policy_exp_sum = torch.sum(policy_exp, dim=1, keepdim=True)
            if store_values:
                np.save(arrays_dir + "alpha8_policyexp_sum.npy", policy_exp_sum.detach().numpy())
                policy_exp_sum.detach.numpy().astype(np.float32).tofile(data_dir + "alpha8_policyexp_sum.bin")

            policy_softmax = policy_exp / policy_exp_sum
            if store_values:
                np.save(arrays_dir + "alpha9_policysoftmax.npy", policy_softmax.detach().numpy())
                policy_softmax.detach.numpy().astype(np.float32).tofile(data_dir + "alpha9_policysoftmax.bin")

            return value, policy_softmax