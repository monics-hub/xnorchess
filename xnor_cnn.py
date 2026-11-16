"""
This class codifies of the neccessary layers for the xnor convolutional network. For more information:
    - Original base code (lucamocerino): 
        https://github.com/lucamocerino/Binary-Neural-Networks-PyTorch-1.0/blob/master/models/xnor_layers.py
    - Xnor paper: https://arxiv.org/abs/1603.05279
    - CNN's explained: https://towardsdatascience.com/convolutional-neural-networks-explained-9cc5188c4939
    - How to do the calculations of a CNN: https://www.youtube.com/watch?v=bikmA-VmSbY
        And also: https://www.youtube.com/watch?v=Y1qxI-Df4Lk
    - What are output_channels in Pytorch:
        https://discuss.pytorch.org/t/convolution-input-and-output-channels/10205
        (in summary is the number of kernels: it does not depend of the number of 
        channels of the previous layer; the parameter that depends in the previous
        layers channels is the input_channels)
    - Video explaining BNN's: https://www.youtube.com/watch?v=rHa0-mG5SuM
"""
# Python modules
import torch
from torch import zeros
from torch.autograd import Function
import torch.nn as nn

# A 2D convolutional layer using XNOR architecture: https://arxiv.org/abs/1603.05279
class XNORConv2d(nn.Module):
    """
        - out_channels is the numbers of filters / kernels
        - self.conv.weight.data.normal_(0, 0.05): Initialize weights following a normal distribution, 
            with mean 0 and standard deviation of 0.05
        - self.conv.bias.data.zero_(): Initialize bias at 0
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1, 
                 stride: int = 1, padding: int = 0, groups: int = 1, bias: bool = True):
        super(XNORConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.bias = bias
        self.conv = nn.Conv2d(in_channels = in_channels, out_channels = out_channels, kernel_size = kernel_size, 
                           stride = stride, padding = padding, groups = groups, bias = bias)
        self.conv.weight.data.normal_(0, 0.05)
        if self.bias:
          self.conv.bias.data.zero_()
        self.fp_weights = nn.Parameter(zeros(self.conv.weight.size()))
        self.fp_weights.data.copy_(self.conv.weight.data)
        self._cache_version = None

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        # In eval mode the binarised weights only change when fp_weights is
        # modified (e.g. load_state_dict), so they are computed once and cached.
        if not self.training and self._cache_version == self.fp_weights._version:
            return self.conv(x)
        """
            - self.fp_weights: is a (Parameter)
            - self.fp_weights.data: is a (Tensor)
            - self.fp_weights.data.mean(1, keepdim = True) compute the mean of each row
            - view(self.out_channels, -1): reshape the tensor to have the # of rows we specified and
                automatically infer the # of columns
        """
        # Normalize kernel inputs: Center at 0 and  Std.dev of 1
        self.fp_weights.data = self.fp_weights.data - self.fp_weights.data.mean(1, keepdim = True)
        self.fp_weights.data.clamp_(-1, 1)
        # Calculate alpha: equation(6)
        self.alpha = self.fp_weights.abs()
        self.alpha = self.alpha.view(self.out_channels, -1)
        self.alpha = self.alpha.mean(1, keepdim=True)
        # Calculate the B matrix: equation(4)
        self.b_matrix = self.fp_weights.data.sign()
        # Make the convolution: equation(2)
        self.conv.weight.data.copy_(self.b_matrix * self.alpha.view(-1, 1, 1, 1))
        self._cache_version = None if self.training else self.fp_weights._version
        x = self.conv(x)
        return x

    def update_gradient(self):
        proxy = self.fp_weights.abs().sign()
        proxy[self.fp_weights.data.abs()>1] = 0
        binary_grad = self.conv.weight.grad * self.alpha.view(-1, 1, 1, 1) * proxy
        mean_grad = self.conv.weight.data.sign() * self.conv.weight.grad
        mean_grad = mean_grad.view(self.out_channels, -1).mean(1).view(-1, 1, 1, 1)
        mean_grad = mean_grad * self.conv.weight.data.sign()
        self.fp_weights.grad = binary_grad + mean_grad
        self.fp_weights.grad = self.fp_weights.grad * self.fp_weights.data[0].nelement() * (1-1/self.fp_weights.data.size(1))



class XNORLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(XNORLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear = nn.Linear(in_features = in_features, out_features = out_features, bias = bias)
        self.fp_weights = nn.Parameter(zeros(self.linear.weight.size()))
        self.fp_weights.data.copy_(self.linear.weight.data)
        self._cache_version = None

    def forward(self, x):
        if not self.training and self._cache_version == self.fp_weights._version:
            return self.linear(x)
        self.fp_weights.data = self.fp_weights.data - self.fp_weights.data.mean(1, keepdim = True)
        self.fp_weights.data.clamp_(-1, 1)
        self.mean_val = self.fp_weights.abs().view(self.out_features, -1).mean(1, keepdim=True)
        self.linear.weight.data.copy_(self.fp_weights.data.sign() * self.mean_val.view(-1, 1))
        self._cache_version = None if self.training else self.fp_weights._version
        x = self.linear(x)
        return x

    def update_gradient(self):
        proxy = self.fp_weights.abs().sign()
        proxy[self.fp_weights.data.abs()>1] = 0
        binary_grad = self.linear.weight.grad * self.mean_val.view(-1, 1) * proxy

        mean_grad = self.linear.weight.data.sign() * self.linear.weight.grad
        mean_grad = mean_grad.view(self.out_features, -1).mean(1).view(-1, 1)
        mean_grad = mean_grad * self.linear.weight.data.sign()

        self.fp_weights.grad = binary_grad + mean_grad
        self.fp_weights.grad = self.fp_weights.grad * self.fp_weights.data[0].nelement() * (1-1/self.fp_weights.data.size(1))
        return


def xnor_layers(model):
    """All binarised layers of a model."""
    return [m for m in model.modules() if isinstance(m, (XNORConv2d, XNORLinear))]


def shadow_weights(model):
    """The conv.weight / linear.weight tensors of binarised layers. They are
    overwritten with sign(W)*alpha on every forward pass, so the optimiser must
    not update them (only fp_weights is trained)."""
    out = []
    for m in xnor_layers(model):
        out.append(m.conv.weight if isinstance(m, XNORConv2d) else m.linear.weight)
    return out
