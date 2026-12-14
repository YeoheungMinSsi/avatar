"""얼굴과 입에 각각 학습하는 경량 U-Net."""
import torch
from torch import nn
import torch.nn.functional as F

if "." in __package__:
    from ..character_detector.train import device_for_model
else:
    from character_detector.train import device_for_model

from . import CLASSES


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU())


class Segmenter(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.enc1 = block(3, 16)
        self.enc2 = block(16, 32)
        self.enc3 = block(32, 64)
        self.mid = block(64, 96)
        self.dec3 = block(96 + 64, 64)
        self.dec2 = block(64 + 32, 32)
        self.dec1 = block(32 + 16, 16)
        self.head = nn.Conv2d(16, len(CLASSES[task]), 1)

    def forward(self, x):
        def join(a, b):
            return torch.cat((F.interpolate(a, size=b.shape[2:], mode="nearest"), b), 1)
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        x = self.mid(F.max_pool2d(c, 2))
        x = self.dec3(join(x, c))
        x = self.dec2(join(x, b))
        return self.head(self.dec1(join(x, a)))


def load_model(task, path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["task"] != task or ckpt["classes"] != CLASSES[task]:
        raise ValueError(f"{task} 가중치가 아닙니다: {path}")
    model = Segmenter(task)
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval()


def inputs(rgb, device):
    return torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)


def predict_logits(model, x, ensemble=True):
    """양쪽 눈·눈썹은 같은 클래스이므로 좌우 반전 후 공간 축만 원복한다."""
    direct = model(x)
    if not ensemble:
        return direct
    return (direct + model(x.flip(3)).flip(3)) * .5


def scores(matrix, task):
    tp = matrix.diagonal()
    union = matrix.sum(1) + matrix.sum(0) - tp
    iou = tp / union.clamp_min(1)
    return dict(miou=float(iou[1:].mean()), iou=dict(zip(CLASSES[task], iou.tolist())))
