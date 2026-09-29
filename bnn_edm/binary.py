"""1-bit building blocks (ReActNet / Bi-Real Net style).

`BinaryActivation`, `LearnableBias` and `HardBinaryConv` are copied verbatim
from ReActNet (https://github.com/liuzechun/ReActNet, resnet/2_step2/birealnet.py,
Liu et al., ECCV 2020). Binarization is simulated in fp32 with straight-through
estimators.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- BEGIN VERBATIM (ReActNet) ---
class BinaryActivation(nn.Module):
    def __init__(self):
        super(BinaryActivation, self).__init__()

    def forward(self, x):
        out_forward = torch.sign(x)
        #out_e1 = (x^2 + 2*x)
        #out_e2 = (-x^2 + 2*x)
        out_e_total = 0
        mask1 = x < -1
        mask2 = x < 0
        mask3 = x < 1
        out1 = (-1) * mask1.type(torch.float32) + (x*x + 2*x) * (1-mask1.type(torch.float32))
        out2 = out1 * mask2.type(torch.float32) + (-x*x + 2*x) * (1-mask2.type(torch.float32))
        out3 = out2 * mask3.type(torch.float32) + 1 * (1- mask3.type(torch.float32))
        out = out_forward.detach() - out3.detach() + out3

        return out

class LearnableBias(nn.Module):
    def __init__(self, out_chn):
        super(LearnableBias, self).__init__()
        self.bias = nn.Parameter(torch.zeros(1,out_chn,1,1), requires_grad=True)

    def forward(self, x):
        out = x + self.bias.expand_as(x)
        return out


class HardBinaryConv(nn.Module):
    def __init__(self, in_chn, out_chn, kernel_size=3, stride=1, padding=1):
        super(HardBinaryConv, self).__init__()
        self.stride = stride
        self.padding = padding
        self.number_of_weights = in_chn * out_chn * kernel_size * kernel_size
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)
        #self.weight = nn.Parameter(torch.rand((self.number_of_weights,1)) * 0.001, requires_grad=True)
        self.weight = nn.Parameter(torch.rand((self.shape)) * 0.001, requires_grad=True)

    def forward(self, x):
        #real_weights = self.weights.view(self.shape)
        real_weights = self.weight
        scaling_factor = torch.mean(torch.mean(torch.mean(abs(real_weights),dim=3,keepdim=True),dim=2,keepdim=True),dim=1,keepdim=True)
        #print(scaling_factor, flush=True)
        scaling_factor = scaling_factor.detach()
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        cliped_weights = torch.clamp(real_weights, -1.0, 1.0)
        binary_weights = binary_weights_no_grad.detach() - cliped_weights.detach() + cliped_weights
        #print(binary_weights, flush=True)
        y = F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)

        return y
# --- END VERBATIM ---


@dataclass
class BinaryConfig:
    enabled: bool = False
    weight: bool = True
    activation: bool = True
    backbone: bool = True
    neck: bool = True

    @classmethod
    def from_config(cls, config, section):
        """section is "backbone" or "neck"; opting a section out makes it full-precision."""
        cfg = cls(**(config.get("binary") or {}))
        return cfg if getattr(cfg, section) else cls(enabled=False)

    @property
    def binarize_weight(self):
        return self.enabled and self.weight

    @property
    def binarize_activation(self):
        return self.enabled and self.activation


class BinaryConvBlock(nn.Module):
    """One binary conv with its own real-valued shortcut (ReActNet BasicBlock body).

        move0 -> sign -> binary_conv -> bn1 -> + shortcut(x) -> move1 -> prelu -> move2

    With binarization disabled the block keeps the same topology and parameter
    names, so a full-precision control can share checkpoints with the BNN.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, binary_cfg=None, drop=None):
        super().__init__()
        cfg = binary_cfg or BinaryConfig(enabled=False)

        self.move0 = LearnableBias(in_channels)
        self.binary_activation = (
            BinaryActivation() if cfg.binarize_activation else nn.Identity())
        if cfg.binarize_weight:
            self.binary_conv = HardBinaryConv(
                in_channels, out_channels, kernel_size=kernel_size,
                stride=stride, padding=padding)
        else:
            self.binary_conv = nn.Conv2d(
                in_channels, out_channels, kernel_size, stride=stride,
                padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        if stride == 1 and in_channels == out_channels:
            self.shortcut = None
        else:
            # Real-valued path: AvgPool (only when striding) -> 1x1 -> BN.
            pool = [nn.AvgPool2d(kernel_size=2, stride=stride)] if stride != 1 else []
            self.shortcut = nn.Sequential(
                *pool,
                nn.Conv2d(in_channels, out_channels, 1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        # RPReLU: PReLU(x - gamma) + zeta
        self.move1 = LearnableBias(out_channels)
        self.prelu = nn.PReLU(out_channels)
        self.move2 = LearnableBias(out_channels)
        self.drop = nn.Dropout(drop) if drop is not None else None

    def forward(self, x):
        identity = x if self.shortcut is None else self.shortcut(x)
        out = self.bn1(self.binary_conv(self.binary_activation(self.move0(x))))
        out = self.move2(self.prelu(self.move1(out + identity)))
        return out if self.drop is None else self.drop(out)
