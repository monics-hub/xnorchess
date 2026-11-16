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
import torch
import torch.nn as nn

# Own modules
from settings import config
from debug_dump import dump
from xnor_cnn import XNORConv2d


class ResidualBlock(nn.Module):
    def __init__(self, num_filters: int, xnor: bool, batchnorm: bool = True):
        """
            num_filters (int) the number of filters in the conv layers. Assumes this is the
            same as the number of input channels
            xnor (bool) binary weights (XNORConv2d) instead of ordinary convolutions
            batchnorm (bool) batch normalisation after each convolution. Always on for
                the full-precision block; optional for the binary block, whose old
                checkpoints (2025) were trained without it.
        """
        super().__init__()
        kernel = config["resnet_kernel_size"]
        stride = config["resnet_stride"]
        padding = config["resnet_padding"]
        self.xnor = xnor
        self.use_bn = batchnorm or not xnor
        conv = XNORConv2d if xnor else nn.Conv2d
        self.conv1 = conv(num_filters, num_filters, kernel, stride, padding, bias = False)
        self.conv2 = conv(num_filters, num_filters, kernel, stride, padding)
        if self.use_bn:
            self.bn1 = nn.BatchNorm2d(num_filters)
            self.bn2 = nn.BatchNorm2d(num_filters)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()

    def _weights(self, layer):
        return layer.conv.weight if self.xnor else layer.weight

    def _bias(self, layer):
        return layer.conv.bias if self.xnor else layer.bias

    def __call__(self, index: int, x: torch.Tensor) -> torch.Tensor:
        stage = f"block{index}_resnet"
        residual = x
        dump(stage + "0", "input", x)

        x = self.conv1(x)
        dump(stage + "1_conv", "output", x, weight = self._weights(self.conv1))
        if self.use_bn:
            x = self.bn1(x)

        x = self.relu1(x)
        dump(stage + "2_relu", "output", x)

        x = self.conv2(x)
        dump(stage + "3_conv", "output", x, weight = self._weights(self.conv2),
             bias = self._bias(self.conv2))
        if self.use_bn:
            x = self.bn2(x)

        x = x + residual
        dump(stage + "4_residual", "output", x)

        x = self.relu2(x)
        dump(stage + "5_relu", "output", x)
        return x

    def update_gradient(self):
        self.conv1.update_gradient()
        self.conv2.update_gradient()
