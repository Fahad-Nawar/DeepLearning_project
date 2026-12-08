"""U-Net segmentation models with a ResNet encoder.

Three configurations are compared in the project:

* ``scratch``    - ResNet-34 U-Net, random initialization (baseline)
* ``pretrained`` - same network, encoder initialized from ImageNet (transfer learning)
* ``attention``  - pretrained encoder plus attention gates on the skip connections
                   (Attention U-Net, Oktay et al., 2018)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def conv_bn_relu(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class AttentionGate(nn.Module):
    """Additive attention gate: the decoder signal ``g`` decides which skip pixels pass."""

    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.wx = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        a = self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))
        return x * a


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, attention=False):
        super().__init__()
        self.gate = AttentionGate(in_ch, skip_ch, max(skip_ch // 2, 16)) if (attention and skip_ch) else None
        self.conv = nn.Sequential(conv_bn_relu(in_ch + skip_ch, out_ch), conv_bn_relu(out_ch, out_ch))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            if self.gate is not None:
                skip = self.gate(x, skip)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNetUNet(nn.Module):
    def __init__(self, n_classes=5, encoder="resnet34", pretrained=True, attention=False):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        enc = getattr(torchvision.models, encoder)(weights=weights)
        chs = [64, 64, 128, 256, 512] if encoder in ("resnet18", "resnet34") else [64, 256, 512, 1024, 2048]
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)   # 1/2
        self.pool = enc.maxpool                                    # 1/4
        self.layer1, self.layer2 = enc.layer1, enc.layer2          # 1/4, 1/8
        self.layer3, self.layer4 = enc.layer3, enc.layer4          # 1/16, 1/32
        self.dec4 = DecoderBlock(chs[4], chs[3], 256, attention)   # -> 1/16
        self.dec3 = DecoderBlock(256, chs[2], 128, attention)      # -> 1/8
        self.dec2 = DecoderBlock(128, chs[1], 64, attention)       # -> 1/4
        self.dec1 = DecoderBlock(64, chs[0], 64, attention)        # -> 1/2
        self.dec0 = DecoderBlock(64, 0, 32)                        # -> 1/1
        self.head = nn.Conv2d(32, n_classes, 1)

    def encoder_parameters(self):
        for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from m.parameters()

    def decoder_parameters(self):
        enc = {id(p) for p in self.encoder_parameters()}
        return (p for p in self.parameters() if id(p) not in enc)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        d = self.dec4(s4, s3)
        d = self.dec3(d, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        d = self.dec0(d)
        return self.head(d)


CONFIGS = {
    "scratch": dict(pretrained=False, attention=False),
    "pretrained": dict(pretrained=True, attention=False),
    "attention": dict(pretrained=True, attention=True),
}


def build_model(name: str, n_classes: int = 5, encoder: str = "resnet34") -> ResNetUNet:
    if name not in CONFIGS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(CONFIGS)}")
    return ResNetUNet(n_classes=n_classes, encoder=encoder, **CONFIGS[name])


class DiceCELoss(nn.Module):
    """Weighted cross-entropy plus soft Dice over the non-background classes.

    Cross-entropy alone lets the large room/background areas dominate; Dice rewards
    overlap on thin walls and small doors and windows.
    """

    def __init__(self, weight=None, dice_weight=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        ce = self.ce(logits, target)
        probs = logits.float().softmax(dim=1)
        onehot = F.one_hot(target, probs.shape[1]).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice = 1 - (2 * inter + 1) / (denom + 1)
        return ce + self.dice_weight * dice[1:].mean()
