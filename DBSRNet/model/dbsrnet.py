"""DBSRNet 的训练和推理共用同一条前向路径。"""

import math

import timm
import torch
from torch import nn

from .deform_regressor import Pixel_Prediction, deform_fusion


class Conv2dBnRelu(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class BasicRFB(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1, scale=0.1, visual=1):
        super().__init__()
        self.scale = scale
        self.out_channels = out_planes
        inter_planes = in_planes // 8

        self.branch0 = nn.Sequential(
            Conv2dBnRelu(in_planes, 2 * inter_planes, kernel_size=1, stride=stride),
            Conv2dBnRelu(2 * inter_planes, 2 * inter_planes, kernel_size=3,
                         padding=visual, dilation=visual, relu=False),
        )
        self.branch1 = nn.Sequential(
            Conv2dBnRelu(in_planes, inter_planes, kernel_size=1),
            Conv2dBnRelu(inter_planes, 2 * inter_planes, kernel_size=3, stride=stride, padding=1),
            Conv2dBnRelu(2 * inter_planes, 2 * inter_planes, kernel_size=3,
                         padding=visual + 1, dilation=visual + 1, relu=False),
        )
        self.branch2 = nn.Sequential(
            Conv2dBnRelu(in_planes, inter_planes, kernel_size=1),
            Conv2dBnRelu(inter_planes, (inter_planes // 2) * 3, kernel_size=3, padding=1),
            Conv2dBnRelu((inter_planes // 2) * 3, 2 * inter_planes, kernel_size=3,
                         stride=stride, padding=1),
            Conv2dBnRelu(2 * inter_planes, 2 * inter_planes, kernel_size=3,
                         padding=2 * visual + 1, dilation=2 * visual + 1, relu=False),
        )
        self.ConvLinear = Conv2dBnRelu(6 * inter_planes, out_planes, kernel_size=1, relu=False)
        self.shortcut = Conv2dBnRelu(in_planes, out_planes, kernel_size=1, stride=stride, relu=False)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        out = torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), dim=1)
        return self.relu(self.ConvLinear(out) * self.scale + self.shortcut(x))


class DBSRNet(nn.Module):
    def __init__(self, patch_size: int = 16, pretrained: bool = True):
        super().__init__()
        if patch_size not in (8, 16):
            raise ValueError("patch_size must be 8 or 16")

        # 与原来的 hook 一致，只保留 ResNet 第一阶段和 ViT 前五个块。
        self.resnet50 = timm.create_model("resnet50", pretrained=pretrained)
        self.resnet50.prune_intermediate_layers([1])
        self.vit = timm.create_model(
            f"vit_base_patch{patch_size}_224", pretrained=pretrained,
            features_only=True, out_indices=(0, 1, 2, 3, 4),
        )
        self.resnet50.requires_grad_(False).eval()
        self.vit.requires_grad_(False).eval()

        self.deform_net = deform_fusion(opt=None)
        self.rfb = BasicRFB(768, 3840, scale=0.11)
        self.conv1x1_4 = nn.Conv2d(3840, 3840, kernel_size=1)
        self.regressor = Pixel_Prediction()

    def train(self, mode: bool = True):
        super().train(mode)
        # 冻结骨干的参数和 BatchNorm 统计量，RFB 等可训练层随模型切换模式。
        self.resnet50.eval()
        self.vit.eval()
        return self

    def _local_features(self, images: torch.Tensor) -> torch.Tensor:
        net = self.resnet50
        x = net.maxpool(net.act1(net.bn1(net.conv1(images))))
        features = []
        for block in net.layer1:
            x = block(x)
            features.append(x)
        return torch.cat(features, dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        vit_dis = torch.cat(self.vit(images), dim=1)
        cnn_dis = self.deform_net(self._local_features(images))
        cnn_dis = self.conv1x1_4(self.rfb(cnn_dis))

        # 全局特征查询局部特征，K 和 V 沿用共享投影。两条分支允许不同的 token 数。
        query = vit_dis.flatten(2).transpose(1, 2)
        key_value = self.conv1x1_4(cnn_dis).flatten(2)
        scores = torch.bmm(query, key_value) / math.sqrt(query.size(-1))
        enhanced = torch.bmm(scores.softmax(dim=-1), key_value.transpose(1, 2))
        enhanced = enhanced.transpose(1, 2).reshape_as(vit_dis)
        return self.regressor(self.conv1x1_4(enhanced), vit_dis).squeeze(1)
