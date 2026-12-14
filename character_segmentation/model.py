"""얼굴과 입에 각각 학습하는 경량 U-Net."""
import torch
from torch import nn
import torch.nn.functional as F

if "." in __package__:
    from ..character_detector.train import device_for_model
else:
    from character_detector.train import device_for_model

from . import CLASSES

ARCHITECTURES = ("base", "context", "detail", "dual", "eye_fusion")


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU())


class Segmenter(nn.Module):
    def __init__(self, task, architecture="base"):
        super().__init__()
        self.task = task
        self.flip_weight = .5
        self.enc1 = block(3, 16)
        self.enc2 = block(16, 32)
        self.enc3 = block(32, 64)
        self.mid = block(64, 96)
        self.dec3 = block(96 + 64, 64)
        self.dec2 = block(64 + 32, 32)
        self.dec1 = block(32 + 16, 16)
        self.head = nn.Conv2d(16, len(CLASSES[task]), 1)
        self.context = self.detail = self.eye_fusion = None
        self.extend(architecture)

    def extend(self, architecture):
        """기존 경로를 유지한 채 새 잔차 경로의 초기 출력을 0으로 둔다."""
        if architecture not in ARCHITECTURES:
            raise ValueError(f"지원하지 않는 분할 구조입니다. {architecture}")
        eyes = architecture == "eye_fusion"
        if eyes and self.task != "face":
            raise ValueError("eye_fusion은 얼굴 전용 구조입니다.")
        context = architecture in ("context", "dual") or eyes
        detail = architecture in ("detail", "dual") or eyes
        if ((self.context is not None and not context) or (self.detail is not None and not detail)
                or (self.eye_fusion is not None and not eyes)):
            raise ValueError("학습한 경로를 제거할 수 없습니다. 원본 가중치나 --scratch를 사용하세요.")
        if context and self.context is None:
            self.context = nn.Sequential(
                nn.Conv2d(96, 48, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(48), nn.ReLU(),
                nn.Conv2d(48, 48, 3, padding=3, dilation=3, bias=False), nn.BatchNorm2d(48), nn.ReLU(),
                nn.Conv2d(48, 96, 1, bias=False))
            nn.init.zeros_(self.context[-1].weight)
        if detail and self.detail is None:
            self.detail = nn.Sequential(
                nn.Conv2d(32, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                nn.Conv2d(16, len(CLASSES[self.task]), 1, bias=False))
            nn.init.zeros_(self.detail[-1].weight)
        if eyes and self.eye_fusion is None:
            # 절반 해상도의 인코더·디코더를 결합하고 원본 해상도에서 얇은 선을 보완한다.
            self.half_features = nn.Sequential(
                nn.Conv2d(64, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
            self.eye_fusion = block(48, 16)
            self.eye_residual = nn.Conv2d(16, len(CLASSES[self.task]), 1, bias=False)
            self.boundary = nn.Conv2d(16, 1, 1)
            nn.init.zeros_(self.eye_residual.weight)
        self.architecture = architecture

    def forward(self, x, *, return_boundary=False):
        def join(a, b):
            return torch.cat((F.interpolate(a, size=b.shape[2:], mode="nearest"), b), 1)
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        x = self.mid(F.max_pool2d(c, 2))
        if self.context is not None:
            x = x + self.context(x)
        x = self.dec3(join(x, c))
        half = self.dec2(join(x, b))
        x = self.dec1(join(half, a))
        logits = self.head(x)
        if self.detail is not None:
            logits = logits + self.detail(torch.cat((x, a), 1))
        if self.eye_fusion is not None:
            local = self.half_features(torch.cat((b, half), 1))
            features = self.eye_fusion(torch.cat((join(local, a), x), 1))
            logits = logits + self.eye_residual(features)
            if return_boundary:
                return logits, self.boundary(features).squeeze(1)
        return logits


def load_model(task, path, device, *, architecture=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["task"] != task or ckpt["classes"] != CLASSES[task]:
        raise ValueError(f"{task} 가중치가 아닙니다: {path}")
    model = Segmenter(task, ckpt.get("architecture", "base"))
    model.flip_weight = float(ckpt.get("flip_weight", .5))
    if not 0 <= model.flip_weight <= 1:
        raise ValueError("좌우 반전 가중치는 0 이상 1 이하여야 합니다.")
    model.load_state_dict(ckpt["state"])
    if architecture is not None:
        model.extend(architecture)
    return model.to(device).eval()


def inputs(rgb, device):
    return torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)


def predict_logits(model, x, ensemble=True):
    """양쪽 눈·눈썹은 같은 클래스이므로 좌우 반전 후 공간 축만 원복한다."""
    direct = model(x)
    if not ensemble:
        return direct
    flipped = model(x.flip(3)).flip(3)
    weight = getattr(model, "flip_weight", .5)
    return direct * (1-weight) + flipped * weight


def scores(matrix, task):
    tp = matrix.diagonal()
    union = matrix.sum(1) + matrix.sum(0) - tp
    iou = tp / union.clamp_min(1)
    return dict(miou=float(iou[1:].mean()), iou=dict(zip(CLASSES[task], iou.tolist())))
