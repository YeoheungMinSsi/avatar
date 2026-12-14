"""같은 가상 98점 입력으로 고정 비율 필터와 속도 적응형 필터를 비교한다."""
import json

import numpy as np

from .expression_demo import DURATION, FRAME_SIZE, landmarks
from .motion import Motion


def compare(fps=30):
    dt = 1/fps
    rng = np.random.default_rng(42)
    modes = (False, True)
    names = ("mouth", "pucker", "brow_l", "yaw", "gaze_x")
    pair = [Motion(1, .55, adaptive=mode) for mode in modes]
    for motion in pair:
        motion.step(landmarks(0), FRAME_SIZE, dt)
    fixed = landmarks(5.7)
    trace = []
    for _ in range(6*fps):
        points = fixed+rng.normal(0, .26, fixed.shape)
        commands = [m.step(points, FRAME_SIZE, dt) for m in pair]
        trace.append([[getattr(e, k) for k in names] for e in commands])
    # 1초 동안 초기값에서 정지 표정까지 수렴한 뒤 연속 프레임의 평균 절대 차이를 잰다.
    base, adaptive = np.abs(np.diff(trace[fps:], axis=0)).mean(axis=0)
    output = {
        key: dict(fixed=float(a), adaptive=float(b), reduction_pct=round(float(100*(1-b/a)), 1) if a else None)
        for key, a, b in zip(names, base, adaptive)
    }
    peaks = {}
    for mode in modes:
        m = Motion(15, .55, adaptive=mode)
        sequence = [m.step(landmarks(i*dt), FRAME_SIZE, dt) for i in range(fps*DURATION)]
        values = np.array([(e.blink_l, e.mouth) for e in sequence])
        peaks["adaptive" if mode else "fixed"] = {
            key: dict(frame=int(v.argmax()), value=float(v.max()))
            for key, v in zip(("blink_l", "mouth"), values.T)
        }
    return dict(fps=fps, jitter=output, peaks=peaks)


if __name__ == "__main__":
    print(json.dumps([compare(fps) for fps in (24, 30, 60)], indent=2))
