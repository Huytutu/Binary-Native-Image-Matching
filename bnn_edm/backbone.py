import torch.nn as nn

from .binary import BinaryConfig, BinaryConvBlock, HardBinaryConv


class BasicBlock(nn.Module):
    """Two 3x3 binary convs, each with its own real-valued shortcut (Bi-Real Net)."""

    def __init__(self, in_planes, planes, stride=1, binary_cfg=None):
        super().__init__()
        self.block1 = BinaryConvBlock(in_planes, planes, 3, stride, 1, binary_cfg)
        self.block2 = BinaryConvBlock(planes, planes, 3, 1, 1, binary_cfg)

    def forward(self, x):
        return self.block2(self.block1(x))


class ResNet18(nn.Module):
    """EDM's slim ResNet18 (no maxpool, extra 1/32 stage), binarized.

    conv1 and the fine_conv 1x1 projection stay full-precision.
    """

    def __init__(self, config):
        super().__init__()
        dims = config["backbone"]["block_dims"]
        self.binary_cfg = BinaryConfig.from_config(config, "backbone")

        self.conv1 = nn.Conv2d(1, dims[0], kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(dims[0])
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(dims[0], dims[0], stride=1)  # 1/2
        self.layer2 = self._make_layer(dims[0], dims[1], stride=2)  # 1/4
        self.layer3 = self._make_layer(dims[1], dims[2], stride=2)  # 1/8
        self.layer4 = self._make_layer(dims[2], dims[3], stride=2)  # 1/16
        self.layer5 = self._make_layer(dims[3], dims[4], stride=2)  # 1/32

        self.fine_conv = nn.Sequential(
            self._make_layer(dims[2], dims[2], stride=1),
            nn.Conv2d(dims[2], dims[4], kernel_size=1, bias=False),
            nn.BatchNorm2d(dims[4]),
        )

        for m in self.modules():
            if isinstance(m, HardBinaryConv):
                continue  # keep ReActNet's latent-weight init
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_dim, out_dim, stride=1):
        return nn.Sequential(
            BasicBlock(in_dim, out_dim, stride, self.binary_cfg),
            BasicBlock(out_dim, out_dim, 1, self.binary_cfg),
        )

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer2(self.layer1(x))
        x3 = self.layer3(x)  # 1/8
        x4 = self.layer4(x3)  # 1/16
        x5 = self.layer5(x4)  # 1/32
        return x3, x4, x5, self.fine_conv(x3)
