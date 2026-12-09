"""Feature Pyramid Network (FPN) decoder building block."""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class FPN(nn.Module):

    def __init__(
        self,
        in_channels_list: List[int] = [64, 128, 256, 512],
        out_channels: int = 256,
    ):
        super().__init__()

        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, 1)
            for in_ch in in_channels_list
        ])

        self.output_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in in_channels_list
        ])

    def forward(self, features_list: List[torch.Tensor]) -> List[torch.Tensor]:
        laterals = [
            conv(feat) for conv, feat in zip(self.lateral_convs, features_list)
        ]

        for i in range(len(laterals) - 1, 0, -1):
            upsampled = F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            laterals[i - 1] = laterals[i - 1] + upsampled

        return [conv(lat) for conv, lat in zip(self.output_convs, laterals)]
