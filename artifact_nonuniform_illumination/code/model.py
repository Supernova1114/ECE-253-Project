"""Original Zero-DCE (CVPR 2020), compatible with official parameter names."""

import torch
from torch import nn


class enhance_net_nopool(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        channels = [(3, 32), (32, 32), (32, 32), (32, 32),
                    (64, 32), (64, 32), (64, 24)]
        for index, (inputs, outputs) in enumerate(channels, 1):
            setattr(self, f"e_conv{index}", nn.Conv2d(inputs, outputs, 3, 1, 1))

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat((x3, x4), dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat((x2, x5), dim=1)))
        curves = torch.tanh(self.e_conv7(torch.cat((x1, x6), dim=1)))
        for index, curve in enumerate(curves.chunk(8, dim=1)):
            x = x + curve * (x.square() - x)
            if index == 3:
                intermediate = x
        return intermediate, x, curves


ZeroDCE = enhance_net_nopool
EXPECTED_PARAMETERS = 79416


def initialize_random(model):
    """Official training initialization: N(0, .02) weights, default conv biases."""
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)


def verify_parameter_count(model):
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count != EXPECTED_PARAMETERS:
        raise AssertionError(f"Expected {EXPECTED_PARAMETERS} parameters, got {count}")
    print(f"Trainable parameters: {count:,}")
    return count
