"""카메라와 프레임 처리는 한 스레드에서, 캐릭터 준비는 별도로 수행한다."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time

import cv2
import numpy as np
from PIL import Image

from .composite import StableOutput
from .motion import Motion


def show_landmarks(frame, points):
    """사용자가 얼굴 탐지 화면을 선택했을 때만 원본과 사람 98점을 표시한다."""
    if points is None or np.shape(points) != (98, 2) or not np.isfinite(points).all():
        return frame
    out = frame.copy()
    pts = np.rint(points).astype(np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    pad = max(4, int(.1*w))
    color = (176, 238, 78)
    cv2.rectangle(out, (x-pad, y-2*pad), (x+w+pad, y+h+pad), color, 2, cv2.LINE_AA)
    for xy in pts:
        cv2.circle(out, tuple(xy), 2, color, -1, cv2.LINE_AA)
    return out


def tracking_status(motion, view, output):
    if view == "swap" and output.held:
        return "잠시 추적이 끊겨 직전 모습을 유지하고 있어요"
    if view == "swap" and output.last is None:
        hint = "고개를 정면으로 돌려 주세요" if motion.limited else "얼굴을 화면 가운데에 맞춰 주세요"
        return f"화면 흐림 · {hint}"
    if view == "avatar" and motion.holding:
        return "잠시 추적이 끊겨 직전 표정을 유지하고 있어요"
    if motion.limited:
        return "고개를 정면으로 돌려 주세요"
    if motion.lost:
        return "얼굴을 화면 가운데에 맞춰 주세요"
    if motion.neutral is None:
        return f"정면을 보고 눈을 뜬 채 입을 다물어 주세요  {len(motion.samples)}/{motion.calibration}"
    return "얼굴 추적 중" if view == "points" else "표정 연결 중"


class LiveSession:
    def __init__(self):
        self.cap = self.tracker = self.swap = None
        self.motion = Motion()
        self.output = StableOutput()
        self.previous = None
        self._closing = Event()

    @staticmethod
    def prepare_character(path, box=None):
        """카메라와 현재 캐릭터에 접근하지 않고 새 이미지의 분석을 끝낸다."""
        from . import __main__ as live

        with TemporaryDirectory(prefix="avatar-") as tmp:
            args = live.parse_args([])
            if path is None:
                from .sample import sample_rgb
                path = Path(tmp)/"sample.png"
                Image.fromarray(sample_rgb()).save(path)
            args.image, args.box, args.no_gui = Path(path), box, True
            avatar = live.prepare(args, layer_dir=Path(tmp)/"layers")
            if avatar is None:
                raise ValueError("캐릭터 얼굴을 찾지 못했습니다.")
            swap = live.make_composite(avatar, args.face_scale, args.smooth)
            portrait = Image.fromarray(avatar.rgb.copy())
        return swap, portrait

    def install(self, prepared):
        """카메라 작업과 직렬로 실행해 한 프레임 안에서 캐릭터가 섞이지 않게 한다."""
        self.swap, portrait = prepared
        self.output.reset()
        self.previous = None
        return portrait

    def load(self, path, box=None):
        return self.install(self.prepare_character(path, box))

    def request_close(self):
        # GUI 스레드는 종료 의도만 전달한다. 장치 해제는 카메라 스레드에서 한다.
        self._closing.set()

    def start(self, index):
        if self._closing.is_set():
            return
        from .tracking import Tracker

        self.stop()
        if self.tracker is None:
            self.tracker = Tracker()
        if self._closing.is_set():
            return
        self.cap = cv2.VideoCapture(index)
        try:
            if self._closing.is_set():
                self.stop()
                return
            if not self.cap.isOpened():
                raise RuntimeError(f"카메라 {index}번을 열 수 없습니다. 번호와 권한, 다른 앱의 사용 여부를 확인하세요.")
            self.reset()
        except Exception:
            self.stop()
            raise
        return str(self.tracker.device).upper()

    def reset(self):
        self.previous = None
        self.motion.reset()
        self.output.reset()
        if self.tracker is not None:
            self.tracker.box_filter.reset()
        if self.swap is not None:
            self.swap.reset()

    def stop(self):
        if self.cap is not None:
            cap, self.cap = self.cap, None
            cap.release()
        self.reset()

    def frame(self, view, scale):
        ok, raw = self.cap.read()
        if not ok or raw is None:
            raise RuntimeError("웹캠 영상을 읽을 수 없습니다. 카메라 연결을 확인하세요.")
        now = time.perf_counter()
        dt = min(.25, now-self.previous) if self.previous is not None else 1/30
        self.previous = now
        frame = cv2.flip(raw, 1)
        points, _ = self.tracker.detect(frame, dt)
        command = self.motion.step(points, frame.shape[:2][::-1], dt)
        if view == "points":
            self.output.reset()
            result = show_landmarks(frame, points)
        elif self.swap is None:
            raise RuntimeError("먼저 캐릭터 이미지를 선택하세요.")
        elif view == "swap":
            self.swap.scale = scale
            result = self.output.apply(self.swap, frame, self.motion, dt)
        elif view == "avatar":
            self.output.reset()
            if self.swap.avatar.head is not None:
                result = self.swap.rig.preview(command, dt)
            else:
                result = cv2.cvtColor(self.swap.avatar.render(command), cv2.COLOR_RGB2BGR)
        else:
            raise ValueError("지원하지 않는 화면입니다.")
        return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB)), tracking_status(self.motion, view, self.output)
