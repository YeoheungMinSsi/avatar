import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = 112
HEATMAP_SIZE = 28
NUM_LANDMARKS = 98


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
        return self.pool(self.act(self.conv(x) + self.shortcut(x)))


def _conv_bn_relu(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class FaceLandmarkNet(nn.Module):
    def __init__(self, num_landmarks=NUM_LANDMARKS, dropout=0.15):
        super().__init__()
        self.num_landmarks = num_landmarks

        # 112 -> 56 -> 28 -> 14 -> 7
        self.s1 = _ResidualStage(3, 32)
        self.s2 = _ResidualStage(32, 64)
        self.s3 = _ResidualStage(64, 128)
        self.s4 = _ResidualStage(128, 192)

        # FPN: 7 -> 14 -> 28
        self.fuse14 = _conv_bn_relu(128 + 192, 128)
        self.fuse28 = _conv_bn_relu(64 + 128, 128)

        # 98채널 28x28 히트맵 출력 헤드
        self.head = nn.Sequential(
            _conv_bn_relu(128, 128),
            nn.Dropout2d(dropout),
            nn.Conv2d(128, num_landmarks, kernel_size=1),
        )

        # Spatial Soft-Argmax(DSNT)용 0~1 정규화 좌표 격자
        coords = (torch.arange(HEATMAP_SIZE, dtype=torch.float32) + 0.5) / float(HEATMAP_SIZE)
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
        # meshgrid의 겹치는 메모리를 분리해 load_state_dict가 각 좌표에 쓸 수 있게 한다.
        self.register_buffer("grid_x", grid_x.contiguous().view(1, 1, HEATMAP_SIZE, HEATMAP_SIZE))
        self.register_buffer("grid_y", grid_y.contiguous().view(1, 1, HEATMAP_SIZE, HEATMAP_SIZE))

    def forward(self, x, *, return_logits=False, return_features=False):
        f1 = self.s1(x)
        f2 = self.s2(f1)  # (B, 64, 28, 28)
        f3 = self.s3(f2)  # (B, 128, 14, 14)
        f4 = self.s4(f3)  # (B, 192, 7, 7)
        if return_features:
            # 7×7 출력을 2×2로 축소. MPS에서도 동일한 고정 커널을 사용한다.
            return F.avg_pool2d(f4, kernel_size=4, stride=3).flatten(1)

        up4 = F.interpolate(f4, size=f3.shape[-2:], mode="nearest")
        p14 = self.fuse14(torch.cat([f3, up4], dim=1))

        up14 = F.interpolate(p14, size=f2.shape[-2:], mode="nearest")
        p28 = self.fuse28(torch.cat([f2, up14], dim=1))

        logits = self.head(p28)  # (B, 98, 28, 28)
        batch_size, k, h, w = logits.shape
        probs = F.softmax(logits.view(batch_size, k, -1), dim=-1).view(batch_size, k, h, w)

        pred_x = (probs * self.grid_x).sum(dim=(2, 3))
        pred_y = (probs * self.grid_y).sum(dim=(2, 3))
        points = torch.stack([pred_x, pred_y], dim=-1)  # (B, 98, 2)
        return (points, logits) if return_logits else points


def create_landmark_model(num_landmarks=NUM_LANDMARKS, dropout=0.15):
    return FaceLandmarkNet(num_landmarks=num_landmarks, dropout=dropout)
