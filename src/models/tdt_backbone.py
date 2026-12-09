"""Shared ResNet-18 encoder and ResidualTidalFiLM conditioning components."""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def _load_pretrained_resnet18() -> nn.Module:
    return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)


class ResidualTidalFiLM(nn.Module):

    def __init__(self, channels: int, cond_dim: int = 6, hidden_dim: int = 64) -> None:
        super().__init__()
        self.channels = int(channels)
        self.fc1 = nn.Linear(cond_dim, hidden_dim)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, 2 * self.channels)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        params = self.fc2(self.act(self.fc1(cond)))
        d_gamma, d_beta = params.chunk(2, dim=-1)
        scale = 1.0 + 0.5 * torch.tanh(d_gamma).unsqueeze(-1).unsqueeze(-1)
        shift = 0.5 * torch.tanh(d_beta).unsqueeze(-1).unsqueeze(-1)
        return scale * x + shift


class TidalResNet18(nn.Module):

    def __init__(
        self,
        in_channels: int,
        sensor: str = "s2",
        pretrained: bool = False,
        cond_dim: int = 6,
        film_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.sensor = sensor.lower()
        self.out_channels = [64, 128, 256, 512]

        base = _load_pretrained_resnet18() if pretrained else resnet18(weights=None)
        if in_channels == 3:
            self.conv1 = base.conv1
        else:
            new_conv = nn.Conv2d(
                in_channels,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            )
            if pretrained:
                rgb_w = base.conv1.weight.data
                with torch.no_grad():
                    nn.init.normal_(new_conv.weight, mean=0.0, std=0.01)
                    if self.sensor == "s2" and in_channels >= 4:
                        new_conv.weight[:, 3] = rgb_w[:, 0]
                        new_conv.weight[:, 2] = rgb_w[:, 1]
                        new_conv.weight[:, 1] = rgb_w[:, 2]
                    else:
                        rgb_mean = rgb_w.mean(dim=1, keepdim=True)
                        new_conv.weight.copy_(rgb_mean.repeat(1, in_channels, 1, 1) * (1.0 / max(in_channels, 1)))
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
            self.conv1 = new_conv

        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.film2 = ResidualTidalFiLM(128, cond_dim=cond_dim, hidden_dim=film_hidden)
        self.film3 = ResidualTidalFiLM(256, cond_dim=cond_dim, hidden_dim=film_hidden)
        self.film4 = ResidualTidalFiLM(512, cond_dim=cond_dim, hidden_dim=film_hidden)

    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        apply_film: bool = True,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c1 = self.layer1(x)
        raw_f2 = self.layer2(c1)

        c2 = self.film2(raw_f2, cond) if (apply_film and cond is not None) else raw_f2
        raw_f3 = self.layer3(c2)
        c3 = self.film3(raw_f3, cond) if (apply_film and cond is not None) else raw_f3
        raw_f4 = self.layer4(c3)
        c4 = self.film4(raw_f4, cond) if (apply_film and cond is not None) else raw_f4

        return [c1, c2, c3, c4], raw_f2


class TideHead(nn.Module):

    def __init__(self, in_channels: int = 128, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(in_channels, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, raw_feat: torch.Tensor) -> torch.Tensor:
        return self.net(raw_feat).squeeze(-1)
