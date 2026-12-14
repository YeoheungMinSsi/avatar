"""98점 캐릭터에서 움직이는 눈과 입만 모아 한 번에 보정한다."""
from dataclasses import dataclass
import pickle

import cv2
import numpy as np
import torch

from . import SIZE, WEIGHTS, weights_path
from .geometry import SPAN, U, blend_lid, controls, features, sample_pair
from .model import TASKS, guide_points, ink_inputs, load_model

MODES = ("auto", "off", *TASKS)


@dataclass
class Adjustment:
    delta: np.ndarray
    ink: np.ndarray | None
    strength: float

    def curves(self, u, top, bottom, width):
        # 가로 좌표는 모든 행에서 같다. 눈·입 양끝은 원본에 고정한다.
        axis = u if u.ndim == 1 else u[0]
        taper = np.clip((1-np.abs(axis))*8, 0, 1)*width
        dy = np.stack([np.interp(axis, U, row) for row in self.delta]).astype(np.float32)*taper
        middle = (top+bottom+dy[0]+dy[1])*.5
        half = np.maximum(0, bottom-top+dy[1]-dy[0])*.5
        # 다문 입과 완전히 감긴 눈에 틈이 생기지 않게 한다.
        half = np.where(bottom-top <= 1e-4, 0., half)
        return middle-half, middle+half

    def blend_ink(self, original, u, v):
        if self.ink is None:
            return original
        center = (SIZE-1)*.5
        pred = cv2.remap(self.ink, (center+u*(SPAN*.5)).astype(np.float32),
                         (center+v*SPAN).astype(np.float32), cv2.INTER_LINEAR)
        # 학습 영역 바깥과 작은 움직임에서는 기존 획으로 연속적으로 돌아간다.
        support = np.clip((.78-np.abs(v))*10, 0, 1)
        return original+.45*self.strength*support*(pred-original)


def eye_input(eye, control):
    lids = eye.lids
    top, bottom = blend_lid(lids.top, lids.bottom, lids.closed, lids.arch, eye.h, *control[:3])
    rest = sample_pair(eye.cx, lids.top, lids.bottom, eye.cy, eye.w)
    guide = sample_pair(eye.cx, top, bottom, eye.cy, eye.w)
    return features(rest, guide, control, True)


def mouth_input(mouth, e, control):
    lips = mouth.lips
    width, height = lips.dimensions(e, mouth.width)
    _, top, bottom = lips.curves(U, e, width, height, mouth.rest_curve)
    mid = np.interp(U, lips.axis, lips.middle)
    rest = .47*mid+.53*mouth.rest_curve*(.34-U*U)
    return features(np.stack([rest, rest]), np.stack([top, bottom])/width, control, False)


class Runtime:
    def __init__(self, device, mlp, ink=None):
        self.device, self.mlp, self.ink = device, mlp, ink

    @torch.inference_mode()
    def predict(self, avatar, e):
        changes = [None]*3
        rows, parts, strengths = [], [], []
        for i, layer in enumerate((*avatar.eyes, avatar.mouth)):
            control = controls(e, i)
            if layer is None or not control.any():
                continue
            rows.append(eye_input(layer, control) if i < 2 else mouth_input(layer, e, control))
            parts.append(i)
            strengths.append(min(1., 5*float(np.abs(control).max())))
        if not rows:
            return changes
        x = torch.from_numpy(np.stack(rows)).to(self.device)
        guide = guide_points(x)
        delta = (self.mlp(x)-guide).clamp(-.06, .06)
        result = delta.flatten(1)
        if self.ink is not None:
            # 기존 렌더러의 속눈썹과 입술 획 두께를 정규화한 반경.
            eye = x[:, -1]
            masks = self.ink(ink_inputs(guide+delta, eye, .018+.008*eye))
            result = torch.cat((result, masks.flatten(1)), 1)
        for part, row, strength in zip(parts, result.cpu().numpy(), strengths):
            if np.isfinite(row).all():
                mask = row[2*len(U):].reshape(SIZE, SIZE) if self.ink is not None else None
                changes[part] = Adjustment(row[:2*len(U)].reshape(2, -1), mask, strength)
        return changes


def load_runtime(mode, device, folder=WEIGHTS):
    if mode == "off":
        return None
    if mode not in MODES:
        raise ValueError(f"지원하지 않는 표정 보정 모드 {mode}")
    errors = (OSError, ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError)
    try:
        path = weights_path("mlp", folder=folder)
        mlp = load_model(path, device, "mlp")
    except errors as exc:
        if mode != "auto":
            raise
        print(f"표정 가중치를 사용할 수 없어 기본 곡선을 사용합니다. {exc}")
        return None
    if mode != "mlp":
        for task in (("student", "polish", "ink") if mode == "auto" else (mode,)):
            try:
                source = weights_path(task, folder=folder)
                ink = load_model(source, device, task, mlp_path=path)
            except errors as exc:
                if mode != "auto":
                    raise
                if not isinstance(exc, FileNotFoundError):
                    print(f"표정 모델 {task} 생략. {exc}")
                continue
            print(f"표정 보정 {path.name} + {source.name} ({device})")
            return Runtime(device, mlp, ink)
    print(f"표정 보정 {path.name} ({device})")
    return Runtime(device, mlp)
