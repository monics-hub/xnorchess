import torch
import torch.nn as nn
import numpy as np
import os
from settings import config
arrays_dir = os.path.join(config["arrays_dir"], "")
data_dir = os.path.join(config["data_dir"], "")
torch.set_printoptions(threshold=10_000)

class ValueHead(nn.Module):
    def __init__(self, input_channels: int):
        # Input channels will be num_filters
        super().__init__()
        self.conv = nn.Conv2d(input_channels, 1, kernel_size = 1, padding = 0)
        conv_weight = torch.from_numpy(np.load(arrays_dir + "value1_conv_weight.npy"))
        conv_bias = torch.from_numpy(np.load(arrays_dir + "value1_conv_bias.npy"))
        self.conv.weight = nn.Parameter(conv_weight)
        self.conv.bias = nn.Parameter(conv_bias)

        self.bn = nn.BatchNorm2d(num_features = 1, eps=1e-4)   # the value head has 1 channel
        batch_weight = torch.from_numpy(np.load(arrays_dir + "value2_batch_weight.npy"))
        batch_bias = torch.from_numpy(np.load(arrays_dir + "value2_batch_bias.npy"))
        self.bn.weight = nn.Parameter(batch_weight)
        self.bn.bias = nn.Parameter(batch_bias)
        self.bn.running_var = torch.from_numpy(np.load(arrays_dir + "value2_batch_variance.npy"))
        self.bn.running_mean = torch.from_numpy(np.load(arrays_dir + "value2_batch_mean.npy"))

        self.relu1 = nn.ReLU(inplace=True)

        self.fc1 = nn.Linear(64, 256, bias = False)
        linear1_weight = torch.from_numpy(np.load(arrays_dir + "value5_linear_weight.npy"))
        self.fc1.weight = nn.Parameter(linear1_weight)

        self.relu2 = nn.ReLU()

        self.fc2 = nn.Linear(256, 1, bias = False)
        linear2_weight = torch.from_numpy(np.load(arrays_dir + "value7_linear_weight.npy"))
        self.fc2.weight = nn.Parameter(linear2_weight)

        self.tanh = nn.Tanh()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # Input tensor of shape 10 x num_filters x 8 x 8
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu1(x)
        x = x.reshape(x.shape[0], 64)
        x = self.fc1(x)
        x = self.relu2(x)
        x = self.fc2(x)
        x = self.tanh(x)
        print(x)
        return x
    
value_net = ValueHead(config["num_filters"])
value_net.eval()
input_array = np.load(arrays_dir + "value0_input.npy").astype(np.float32)
value_net(torch.from_numpy(input_array))