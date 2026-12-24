"""Model 1 - CNN baseline: DenseNet-121 with a 1-channel stem and 5 output logits.

Shapes for a 224x224 input: stem [B,64,56,56] -> dense blocks -> [B,1024,7,7]
-> ReLU + global average pool [B,1024] -> Linear 1024->5.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import DenseNet, DenseNet121_Weights, densenet121


def adapt_conv_to_grayscale(conv: nn.Conv2d) -> nn.Conv2d:
    """Return a copy of an RGB-input conv layer that takes one input channel.

    The new kernel is the sum of the three pretrained RGB kernels, so its response
    to a grayscale image equals the RGB network's response to that image replicated
    over three channels (the same rule timm uses for ``in_chans=1``).
    """
    gray = nn.Conv2d(1, conv.out_channels, kernel_size=conv.kernel_size, stride=conv.stride,
                     padding=conv.padding, dilation=conv.dilation, groups=conv.groups,
                     bias=conv.bias is not None, padding_mode=conv.padding_mode)
    with torch.no_grad():
        gray.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None:
            gray.bias.copy_(conv.bias)
    return gray


def densenet121_grayscale(pretrained: bool = True, memory_efficient: bool = False) -> DenseNet:
    """torchvision DenseNet-121 (optionally ImageNet-pretrained) with a 1-channel ``conv0``."""
    weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    net = densenet121(weights=weights, memory_efficient=memory_efficient)
    net.features.conv0 = adapt_conv_to_grayscale(net.features.conv0)
    return net


class DenseNet121Classifier(nn.Module):
    def __init__(self, num_classes: int = 5, pretrained: bool = True, drop_rate: float = 0.0,
                 memory_efficient: bool = False):
        super().__init__()
        net = densenet121_grayscale(pretrained, memory_efficient)
        self.features = net.features  # ends with norm5
        self.head_drop = nn.Dropout(drop_rate)
        self.classifier = nn.Linear(net.classifier.in_features, num_classes)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = F.relu(self.features(x))
        f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        return self.classifier(self.head_drop(f))
