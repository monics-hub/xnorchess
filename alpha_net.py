"""
This class codifies of the neccessary layers for the resnet. For more information:
    - Original base code (jackdawkins11):
        https://github.com/jackdawkins11/pytorch-alpha-zero/blob/master/AlphaZeroNetwork.py
    - How AlphaGo was created: https://www.youtube.com/watch?v=WXuK6gekU1Y
    - Alpha Zero from Scratch: https://www.youtube.com/watch?v=wuSQpLinRB4
    - Why not use Reinforcement Learning:
        https://hengbin.medium.com/training-budget-alphazero-to-play-chess-with-an-8-month-gpu-in-pytorch-d8e3d2556c16

Every size comes from the config (see config.yml), so one file describes every
bot version. Two policy heads are available:
    policy_head: conv  -> AlphaZero-style convolution num_filters -> 72 move planes.
                          Output (72, 8, 8) flattens to exactly the 4608 move
                          indices of encoder.moveToIdx (plane*64 + rank*8 + file).
    policy_head: fc    -> legacy head of the 2025 checkpoints (1x1 conv -> 1 channel,
                          fully connected 64 -> 4608: 294,912 weights).

To see weights:
        for name, param in self.fc1.named_parameters():
            print(name, param.data.shape, param.data.dtype, param)
"""
# Python modules
import torch
import torch.nn as nn

# Own modules
from settings import config
from debug_dump import dump
from xnor_cnn import XNORConv2d, XNORLinear
from resnet import ResidualBlock

NUM_MOVE_PLANES = 72    # encoder.moveToIdx: 64 queen-like planes + 8 knight planes


def _conv(binary, *args, **kwargs):
    return XNORConv2d(*args, **kwargs) if binary else nn.Conv2d(*args, **kwargs)


def _linear(binary, *args, **kwargs):
    return XNORLinear(*args, **kwargs) if binary else nn.Linear(*args, **kwargs)


def _w(layer):
    """The weight tensor actually used in the forward pass."""
    if isinstance(layer, XNORConv2d):
        return layer.conv.weight
    if isinstance(layer, XNORLinear):
        return layer.linear.weight
    return layer.weight


def _b(layer):
    inner = layer.conv if isinstance(layer, XNORConv2d) else layer
    return getattr(inner, "bias", None)


def _bn(bn):
    return dict(weight = bn.weight, bias = bn.bias, variance = bn.running_var, mean = bn.running_mean)


class ValueHead(nn.Module):
    def __init__(self, input_channels: int, xnor: bool):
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
        linear_in = output_channels * 64
        linear_mid = config["value_linear_mid"]
        linear_out = config["value_linear_out"]
        self.linear_in = linear_in
        self.conv = _conv(xnor, input_channels, output_channels, kernel, padding = 0)
        if xnor:
            self.bn = nn.BatchNorm2d(output_channels, eps=1e-4, momentum=0.1, affine=True)
        else:
            self.bn = nn.BatchNorm2d(output_channels)
        self.relu1 = nn.ReLU()
        self.fc1 = _linear(xnor, linear_in, linear_mid, bias = False)
        self.relu2 = nn.ReLU()
        self.fc2 = _linear(xnor, linear_mid, linear_out, bias = False)
        self.tanh = nn.Tanh()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
            LAYERS: 4 (1 conv, 1 batchnorm, 2 linear)
            INPUT: a tensor of size batch x num_filters x 8 x 8
            OUTPUT: a tensor of size batch x 1
        """
        dump("value0", "input", x)
        x = self.conv(x)
        dump("value1_conv", "output", x, weight = _w(self.conv), bias = _b(self.conv))
        x = self.bn(x)
        dump("value2_batch", "output", x, **_bn(self.bn))
        x = self.relu1(x)
        dump("value3_relu", "output", x)
        x = x.reshape(x.shape[0], self.linear_in)
        dump("value4_view", "output", x)
        x = self.fc1(x)
        dump("value5_linear", "output", x, weight = _w(self.fc1))
        x = self.relu2(x)
        dump("value6_relu", "output", x)
        x = self.fc2(x)
        dump("value7_linear", "output", x, weight = _w(self.fc2))
        x = self.tanh(x)
        dump("value8_tanh", "output", x)
        return x


class PolicyHeadFC(nn.Module):
    """Legacy policy head (2025 checkpoints). 64 x 4608 fully connected weights."""
    def __init__(self, input_channels: int, xnor: bool):
        super().__init__()
        output_channels = config["policy_conv_output_channels"]
        kernel = config.get("policy_fc_conv_kernel_size", 1)
        self.linear_in = output_channels * 64
        linear_out = config["policy_linear_output_channels"]
        self.conv = _conv(xnor, input_channels, output_channels, kernel, padding = 0)
        self.bn = nn.BatchNorm2d(output_channels, eps=1e-4, momentum=0.1, affine=True)
        self.relu = nn.ReLU()
        if xnor:
            self.fc = XNORLinear(self.linear_in, linear_out, bias = False)  # bias is set to False to economize
        else:
            self.fc = nn.Linear(self.linear_in, linear_out)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
            INPUT: batch x num_filters x 8 x 8
            OUTPUT: batch x 4608 logits
        """
        dump("policy0", "input", x)
        x = self.conv(x)
        dump("policy1_conv", "output", x, weight = _w(self.conv), bias = _b(self.conv))
        x = self.bn(x)
        dump("policy2_batch", "output", x, **_bn(self.bn))
        x = self.relu(x)
        dump("policy3_relu", "output", x)
        x = x.reshape(x.shape[0], self.linear_in)
        dump("policy4_view", "output", x)
        x = self.fc(x)
        dump("policy5_linear", "output", x, weight = _w(self.fc))
        return x


class PolicyHeadConv(nn.Module):
    """
    AlphaZero-style convolutional policy head. Each of the 72 output planes is a
    move direction/distance (encoder.moveToIdx) and each square of a plane is the
    move's starting square, so the logit of a move sits directly on its square.
    Weights: num_filters x 72 x k x k (15,552 for 24 filters and k = 3), instead
    of the 294,912 of the legacy fully connected head.
    """
    def __init__(self, input_channels: int, binary: bool):
        super().__init__()
        kernel = config["policy_conv_kernel_size"]
        self.conv = _conv(binary, input_channels, NUM_MOVE_PLANES, kernel, padding = kernel // 2)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        dump("policy0", "input", x)
        x = self.conv(x)
        dump("policy1_conv", "output", x, weight = _w(self.conv), bias = _b(self.conv))
        x = x.reshape(x.shape[0], NUM_MOVE_PLANES * 64)
        dump("policy2_view", "output", x)
        return x


class AlphaZeroNet(nn.Module):
    """
    Neural network with AlphaZero architecture.
    """
    def __init__(self, num_blocks: int = None, num_filters: int = None):
        """
            num_blocks (int) the number of residual blocks (default: config num_blocks)
            num_filters (int) the number of filters in each conv layer (default: config num_filters)
        """
        super().__init__()
        num_blocks = config["num_blocks"] if num_blocks is None else num_blocks
        num_filters = config["num_filters"] if num_filters is None else num_filters
        xnor = bool(config["xnor_net"])
        fp_ends = bool(config.get("full_precision_first_last", False))
        self.xnor = xnor
        # Binary networks were trained on inputs of -1/+1 (empty = -1). The
        # conversion lives here, inside the network, so that training and
        # playing can never feed different encodings again.
        self.signed_input = xnor
        input_planes = config["input_planes"]
        kernel = config["alpha_kernel_size"]
        self.conv = _conv(xnor and not fp_ends, input_planes, num_filters, kernel, padding = 1)
        if xnor:
            self.bn = nn.BatchNorm2d(num_filters, eps=1e-4, momentum=0.1, affine=True)
        else:
            self.bn = nn.BatchNorm2d(num_filters)
        self.relu = nn.ReLU()
        batchnorm = bool(config.get("resnet_batchnorm", True))
        self.residualBlocks = nn.ModuleList(
            [ResidualBlock(num_filters, xnor = xnor, batchnorm = batchnorm) for _ in range(num_blocks)])
        self.valueHead = ValueHead(num_filters, xnor)
        head = config.get("policy_head", "conv")
        if head == "conv":
            self.policyHead = PolicyHeadConv(num_filters, binary = xnor and not fp_ends)
        elif head == "fc":
            self.policyHead = PolicyHeadFC(num_filters, xnor)
        else:
            raise ValueError(f"policy_head must be 'conv' or 'fc', not {head!r}")
        self.mseLoss = nn.MSELoss()
        self.crossEntropyLoss = nn.CrossEntropyLoss()

    def forward_raw(self, x: torch.Tensor):
        """
            x: batch x 16 x 8 x 8 position planes of 0/1 (encoder output).
            Returns value (batch x 1, tanh) and policy logits (batch x 4608).
        """
        if self.signed_input:
            x = x * 2.0 - 1.0
        dump("alpha0", "input", x)
        x = self.conv(x)
        dump("alpha1_conv", "output", x, weight = _w(self.conv), bias = _b(self.conv))
        x = self.bn(x)
        dump("alpha2_batch", "output", x, **_bn(self.bn))
        x = self.relu(x)
        dump("alpha3_relu", "output", x)
        for index, block in enumerate(self.residualBlocks):
            x = block(index, x)
        # No more CNN layers -----------------------------------------------------------
        value = self.valueHead(x)
        policy = self.policyHead(x)
        return value, policy

    def __call__(self, x: torch.Tensor, valueTarget:torch.Tensor = None,
                 policyTarget:torch.Tensor = None, policyMask:torch.Tensor = None):
        """
            LAYERS: 9 + #ResBlocks (2 conv per block)
            input x: the position as a tensor of dim batch x 16 x 8 x 8 of 0/1
            valueTarget: a tensor of 1, -1, 0
            policyTarget: torch tensor of ints
            policyMask: is the legal move mask
            Training mode returns (valueLoss, policyLoss); eval mode returns
            (value, policy probabilities over the legal moves).
        """
        value, policy = self.forward_raw(x)

        if self.training:
            valueLoss = self.mseLoss(value, valueTarget)
            policyTarget = policyTarget.view(policyTarget.shape[0])
            policyLoss = self.crossEntropyLoss(policy, policyTarget)
            return valueLoss, policyLoss

        dump("alpha4_policymask", "input", policyMask)
        policyMask = policyMask.reshape(policyMask.shape[0], -1)
        dump("alpha5_policymask", "view", policyMask)
        # Softmax over the legal moves only. Subtracting the maximum (done inside
        # softmax) avoids the exp() overflow -> inf/inf = NaN of the old version.
        masked = policy.masked_fill(policyMask == 0, float("-inf"))
        policy_softmax = torch.softmax(masked, dim = 1)
        dump("alpha9_policysoftmax", "output", policy_softmax)
        return value, policy_softmax
