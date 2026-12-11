import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = 256
GRID_SIZE = 32


class _ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x):
        out = self.act(self.conv(x) + self.shortcut(x))
        return self.pool(out)


def _conv_bn_relu(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class FaceDetector(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        # Residual 백본: 256 -> 128 -> 64 -> 32 -> 16 -> 8
        self.s1 = _ResidualStage(3, 32)
        self.s2 = _ResidualStage(32, 64)
        self.s3 = _ResidualStage(64, 128)
        self.s4 = _ResidualStage(128, 192)
        self.s5 = _ResidualStage(192, 256)

        # 2단계 FPN 결합: 8x8 -> 16x16 -> 32x32
        self.fuse16 = _conv_bn_relu(192 + 256, 160)
        self.fuse32 = _conv_bn_relu(128 + 160, 128)

        # Decoupled Head: 존재 여부(cls)와 위치·크기(box) 예측 브랜치 분리
        self.cls_head = nn.Sequential(
            _conv_bn_relu(128, 128),
            nn.Dropout2d(dropout),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        self.box_head = nn.Sequential(
            _conv_bn_relu(128, 128),
            nn.Dropout2d(dropout),
            nn.Conv2d(128, 4, kernel_size=1),
        )

        # 초기 학습 시 배경 칸 손실 폭주 방지용 Focal prior bias
        nn.init.constant_(self.cls_head[-1].bias, -4.5)

    def forward(self, x):
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)  # (B, 128, 32, 32)
        f4 = self.s4(f3)  # (B, 192, 16, 16)
        f5 = self.s5(f4)  # (B, 256, 8, 8)

        up5 = F.interpolate(f5, size=f4.shape[-2:], mode="nearest")
        p16 = self.fuse16(torch.cat([f4, up5], dim=1))

        up16 = F.interpolate(p16, size=f3.shape[-2:], mode="nearest")
        p32 = self.fuse32(torch.cat([f3, up16], dim=1))

        obj_logit = self.cls_head(p32)
        box_raw = self.box_head(p32)
        # dx, dy 범위를 [-1, 2]로 확장해 중심 주변 3x3 인접 칸도 정확한 얼굴 중심을 예측 가능
        box_xy = 3.0 * torch.sigmoid(box_raw[:, 0:2]) - 1.0
        box_wh = torch.sigmoid(box_raw[:, 2:4])
        return torch.cat([obj_logit, box_xy, box_wh], dim=1)


def decode_grid_predictions(grid_pred):
    """(B, 5, G, G) 격자 출력을 최고 점수 칸 기준 (B, 5) [score, cx, cy, w, h]로 복원한다."""
    batch_size, _, grid_h, grid_w = grid_pred.shape
    obj_probs = torch.sigmoid(grid_pred[:, 0])

    flat_idx = obj_probs.flatten(1).argmax(dim=1)
    gy = flat_idx // grid_w
    gx = flat_idx % grid_w
    batch_idx = torch.arange(batch_size, device=grid_pred.device)

    scores = obj_probs[batch_idx, gy, gx]
    dx = grid_pred[batch_idx, 1, gy, gx]
    dy = grid_pred[batch_idx, 2, gy, gx]
    bw = grid_pred[batch_idx, 3, gy, gx]
    bh = grid_pred[batch_idx, 4, gy, gx]

    cx = ((gx.float() + dx) / float(grid_w)).clamp(0.0, 1.0)
    cy = ((gy.float() + dy) / float(grid_h)).clamp(0.0, 1.0)
    return torch.stack([scores, cx, cy, bw, bh], dim=-1)


def create_face_detector(dropout=0.2):
    return FaceDetector(dropout=dropout)
