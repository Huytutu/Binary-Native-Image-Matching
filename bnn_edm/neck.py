import torch
import torch.nn as nn
import torch.nn.functional as F

from .binary import BinaryConfig, BinaryConvBlock


class Conv2d_BN_Act(nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, groups=1, act=None, drop=None):
        super().__init__()
        self.add_module("c", nn.Conv2d(a, b, ks, stride, pad, 1, groups, bias=False))
        bn = nn.BatchNorm2d(b)
        nn.init.constant_(bn.weight, 1)
        nn.init.constant_(bn.bias, 0)
        self.add_module("bn", bn)
        if act is not None:
            self.add_module("a", act)
        if drop is not None:
            self.add_module("d", nn.Dropout(drop))


class CIM(nn.Module):
    """Conv-only multi-scale fusion (EDM's CIM without the attention layers).

    The 1x1 projections fc32/fc16/fc8 are binary; the sigmoid gates and the
    depthwise convs stay full-precision.
    """

    def __init__(self, config):
        super().__init__()
        dims = config["backbone"]["block_dims"]
        drop = config["fine"]["droprate"]
        d = dims[-1]
        binary_cfg = BinaryConfig.from_config(config, "neck")

        def proj(a, b):
            return BinaryConvBlock(a, b, 1, 1, 0, binary_cfg, drop)

        def dwconv():
            return nn.Sequential(
                Conv2d_BN_Act(d, d, ks=3, pad=1, groups=d, act=nn.GELU()),
                Conv2d_BN_Act(d, d, 1),
            )

        self.fc32 = proj(dims[-1], d)
        self.fc16 = proj(dims[-2], d)
        self.fc8 = proj(dims[-3], d)
        self.att32 = Conv2d_BN_Act(d, d, 1, act=nn.Sigmoid(), drop=drop)
        self.att16 = Conv2d_BN_Act(d, d, 1, act=nn.Sigmoid(), drop=drop)
        self.dwconv16 = dwconv()
        self.dwconv8 = dwconv()

    def fuse(self, f8, f16, f32):
        """Top-down fusion; f32 must already be projected by fc32."""
        up = lambda x, ref: F.interpolate(x, size=ref.shape[-2:], mode="bilinear")
        f16 = self.dwconv16(self.fc16(f16) * up(self.att32(f32), f16) + up(f32, f16))
        return self.dwconv8(self.fc8(f8) * up(self.att16(f16), f8) + up(f16, f8))

    def forward(self, ms_feats):
        if len(ms_feats) == 3:  # both images batched together
            f8, f16, f32 = ms_feats
            return self.fuse(f8, f16, self.fc32(f32)).chunk(2)
        f8_0, f16_0, f32_0, f8_1, f16_1, f32_1 = ms_feats
        return (self.fuse(f8_0, f16_0, self.fc32(f32_0)),
                self.fuse(f8_1, f16_1, self.fc32(f32_1)))
