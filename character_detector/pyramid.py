"""캐릭터용 3단계 FPN. 기존 단일 헤드 모델은 변경하지 않는다."""
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from .prepare_dataset import INPUT_SIZE, STRIDES, create_face_detector


def is_pyramid_state(state):
    return "base.s1.conv.0.weight" in state


class PyramidDetector(nn.Module):
    def __init__(self, base=None):
        super().__init__()
        self.base = base if base is not None else create_face_detector(dropout=0.1)
        self.detail = nn.Sequential(nn.Conv2d(64, 128, 1, bias=False), nn.BatchNorm2d(128))
        self.context = nn.Sequential(nn.Conv2d(160, 128, 1, bias=False), nn.BatchNorm2d(128))
        # 처음에는 중간 해상도 특징과 가중치를 활용하고 새로운 경로를 점차 학습한다.
        for branch in (self.detail, self.context):
            nn.init.constant_(branch[1].weight, 0.1)
        self.extra_cls = nn.ModuleList(deepcopy(self.base.cls_head) for _ in range(2))
        self.extra_box = nn.ModuleList(deepcopy(self.base.box_head) for _ in range(2))

    def forward(self, x):
        b = self.base
        f2 = b.s2(b.s1(x))
        f3 = b.s3(f2)
        f4 = b.s4(f3)
        f5 = b.s5(f4)
        p4 = b.fuse16(torch.cat([f4, F.interpolate(f5, size=f4.shape[-2:])], 1))
        mid = b.fuse32(torch.cat([f3, F.interpolate(p4, size=f3.shape[-2:])], 1))
        small = F.interpolate(mid, size=f2.shape[-2:], mode="bilinear", align_corners=False) + self.detail(f2)
        large = F.avg_pool2d(mid, 2) + self.context(p4)
        heads = ((self.extra_cls[0], self.extra_box[0]), (b.cls_head, b.box_head),
                 (self.extra_cls[1], self.extra_box[1]))
        outputs = []
        for feature, stride, (cls, box) in zip((small, mid, large), STRIDES, heads):
            raw = box(feature)
            offset = 3 * raw[:, :2].sigmoid() - 1
            # 위치는 각 격자 단위, 크기는 현재 입력 변 길이에 대한 비율이다.
            size = raw[:, 2:].sigmoid() * (INPUT_SIZE * stride / 8 / x.shape[-1])
            outputs.append(torch.cat([cls(feature), offset, size], 1))
        return outputs
