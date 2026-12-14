"""사람 모델의 히트맵 구조를 공유하고 캐릭터 가중치와 좌표 체계는 분리한다."""
import torch
from torch.nn import functional as F

if "." in __package__:
    from ..face_landmark.model import INPUT_SIZE, create_landmark_model
    from ..character_detector.train import device_for_model
else:
    from face_landmark.model import INPUT_SIZE, create_landmark_model
    from character_detector.train import device_for_model

from . import ANCHORS, ANCHORS58, COUNT, COUNT58, groups_for
from .dense import INTERPOLATION
from .dense98 import INTERPOLATION98


def create_model(path=None, *, upgrade=False):
    if path is None:
        return create_landmark_model(num_landmarks=COUNT)
    state = torch.load(path, map_location="cpu", weights_only=True)
    count = state["head.2.weight"].shape[0]
    groups_for(count)
    while upgrade and count != COUNT:
        # 28 → 58 → 98 순으로 기존 출력은 복사하고 새 히트맵만 주변 채널로 초기화한다.
        matrix = INTERPOLATION if count == len(ANCHORS) else INTERPOLATION98
        mixing = torch.from_numpy(matrix).clamp_min(0)
        mixing /= mixing.sum(dim=1, keepdim=True)
        for key in ("head.2.weight", "head.2.bias"):
            state[key] = torch.einsum("ij,j...->i...", mixing, state[key])
        count = len(matrix)
    model = create_landmark_model(num_landmarks=count)
    model.load_state_dict(state)
    return model


def input_tensor(rgb, device):
    x = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float().div_(255)
    return F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)


def errors(pred, target):
    """각 점의 오차를 정답 양쪽 눈 바깥점 사이 거리의 백분율로 표시한다."""
    anchors = {COUNT: ANCHORS, COUNT58: ANCHORS58, 28: range(28)}[target.shape[1]]
    left, right = anchors[11], anchors[19]
    distance = torch.linalg.vector_norm(target[:, left] - target[:, right], dim=1)
    return 100 * torch.linalg.vector_norm(pred.float() - target, dim=2) / distance[:, None].clamp_min(1e-6)
