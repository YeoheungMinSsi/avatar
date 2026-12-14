"""윤곽 이동량과 획의 불투명도를 별도 모델로 학습한다."""
import torch
from torch import nn
import torch.nn.functional as F

from . import KNOTS, SIZE, SCHEMA
from .geometry import SPAN

N = 2*KNOTS
INPUT = 2*N+9
TASKS = ("mlp", "ink", "polish", "gan", "student")


def guide_points(x):
    return x[:, N:2*N].reshape(-1, 2, KNOTS)


class Contours(nn.Module):
    """원본과 기존 렌더러의 곡선, 표정과 부위 종류로 잔차를 계산한다."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(INPUT, 128), nn.SiLU(), nn.Linear(128, 96),
                                 nn.SiLU(), nn.Linear(96, N))

    def forward(self, x):
        strength = (x[:, -9:-1].abs().amax(1)*5).clamp_max(1)
        delta = self.net(x).float().reshape(-1, 2, KNOTS)
        pts = guide_points(x)+.11*delta.tanh()*strength[:, None, None]
        middle = pts.mean(1, keepdim=True)
        return torch.cat([torch.minimum(pts[:, :1], middle), torch.maximum(pts[:, 1:], middle)], 1)


def ink_inputs(points, eye, stroke):
    """두 경계까지의 부호 있는 거리, 가로 범위, 획 두께, 부위와 기본 획 마스크."""
    axis = torch.arange(SIZE, device=points.device, dtype=torch.float32)+.5-SIZE/2
    position = ((axis/SPAN+.5)*(KNOTS-1)).clamp(0, KNOTS-1)
    left = position.long()
    right = (left+1).clamp_max(KNOTS-1)
    edges = points[:, :, left]*(1-(position-left))+points[:, :, right]*(position-left)
    d = axis[None, None, :, None]-SPAN*edges[:, :, None]
    width = SPAN*stroke[:, None, None, None]
    is_eye = eye[:, None, None, None]
    x = (2*axis/SPAN).abs().reshape(1, 1, 1, -1)
    support = ((1-x)*SPAN/2+.5).clamp(0, 1)
    base = (width+.5-d.abs().amin(1, keepdim=True)).clamp(0, 1)*support
    return torch.cat([(d/4).clamp(-1, 1), x.expand_as(base), width.expand_as(base),
                      is_eye.expand_as(base), base], 1)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.SiLU())


class InkUNet(nn.Module):
    """눈·입 공용 U-Net. 부위 마스크만 출력하므로 원화 색과 치아 픽셀을 생성하지 않는다."""
    def __init__(self):
        super().__init__()
        self.enc = block(6, 12)
        self.mid = block(12, 24)
        self.dec = block(36, 12)
        self.out = nn.Conv2d(12, 1, 1)

    def forward(self, x):
        a = self.enc(x)
        b = self.mid(F.avg_pool2d(a, 2))
        high = F.interpolate(b, size=a.shape[2:], mode="nearest")
        return self.out(self.dec(torch.cat([a, high], 1))).float().sigmoid()


def build(task):
    if task == "mlp":
        return Contours()
    if task == "student":
        return nn.Sequential(nn.Conv2d(6, 8, 3, padding=1), nn.SiLU(),
                             nn.Conv2d(8, 8, 1), nn.SiLU(), nn.Conv2d(8, 1, 3, padding=1), nn.Sigmoid())
    if task in ("ink", "polish", "gan"):
        return InkUNet()
    raise ValueError(f"알 수 없는 학습 종류 {task}")


def discriminator():
    # 입력 곡선에 조건을 둔 작은 PatchGAN. 추론 시에는 불러오지 않는다.
    return nn.Sequential(nn.Conv2d(7, 12, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(12, 24, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(24, 1, 3, 1, 1))


def load_model(path, device, expected=None, *, mlp_path=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    task = saved["task"]
    if saved["schema"] != SCHEMA or (expected is not None and task != expected):
        raise ValueError(f"표정 모델의 형식이나 학습 종류가 다릅니다. {path}")
    if task != "mlp":
        if mlp_path is not None and saved["source"]["mlp"] != mlp_path.name:
            raise ValueError(f"{path.name}의 학습에 사용한 MLP가 다릅니다. {saved['source']['mlp']}")
        if any(saved["valid"][part]["iou_pct"] <= 0 for part in ("eye", "mouth")):
            raise ValueError(f"검증에서 획을 복원하지 못한 가중치입니다. {path}")
    model = build(task)
    model.load_state_dict(saved["state"])
    return model.to(device).eval()
