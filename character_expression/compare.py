"""합성 사람 좌표를 두 번 재생해 학습 보정 전후를 같은 프레임에서 비교한다."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .model import TASKS

if "." in __package__:
    from ..avatar_live import __main__ as live
else:
    from avatar_live import __main__ as live


def label(frame, text, x, y, size=.65, color=(233, 233, 226)):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def compare(layers, mode, out):
    avatar = live.prepare(live.parse_args(["--layers", str(layers), "--no-gui", "--demo-expressions",
                                           "--expression-mode", mode]))
    models = [None, avatar.expression_model]
    rigs = [live.HeadRig(avatar) if avatar.head is not None else None for _ in models]
    motion = live.Motion()
    out.mkdir(exist_ok=False, parents=True)
    writer = cv2.VideoWriter(str(out/"comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1024, 608))
    if not writer.isOpened():
        raise RuntimeError("OpenCV에서 비교 MP4를 만들 수 없습니다.")
    picks = {26: "Half blink", 56: "Wink", 83: "Left smile", 175: "Rounded lips", 209: "Open jaw"}
    names = ["OFF", mode.upper()]
    times = [[], []]
    changes = []
    total = live.expression_demo.DURATION*30
    sheet = np.full((522, 1272, 3), (40, 29, 21), np.uint8)
    for j, name in enumerate(names):
        label(sheet, name, 14, 35+j*246, .6, (147, 229, 216))
    try:
        for i in range(total):
            p = live.expression_demo.landmarks(i/30)
            e = motion.step(p, live.expression_demo.FRAME_SIZE, 1/30)
            card = np.full((608, 1024, 3), (40, 29, 21), np.uint8)
            for j, rig in enumerate(rigs):
                avatar.expression_model = models[j]
                start = time.perf_counter()
                frame = (rig.preview(e, 1/30) if rig else
                         cv2.cvtColor(avatar.render(e), cv2.COLOR_RGB2BGR))
                times[j].append(1000*(time.perf_counter()-start))
                card[48:560, j*512:(j+1)*512] = frame
                label(card, "98 PT   /   "+names[j], 22+j*512, 32, .65, (147, 229, 216))
                if i in picks:
                    x = 98+234*list(picks).index(i)
                    y = 10+j*246
                    sheet[y:y+224, x:x+224] = cv2.resize(frame[164:436, 120:392], (224, 224),
                                                           interpolation=cv2.INTER_AREA)
                    label(sheet, picks[i], x+4, 507, .56)
            changes.append(int(np.any(card[48:560, :512] != card[48:560, 512:], axis=2).sum()))
            label(card, "Same motion   /   frame "+str(i+1), 22, 591, .58)
            label(card, f"{i/30:05.2f} s   /   {total/30:.2f} s", 792, 591, .58)
            writer.write(card)
    finally:
        writer.release()
    cv2.imencode(".png", sheet)[1].tofile(out/"preview.png")
    scores = {name: dict(median_ms=float(np.median(t[15:])), p95_ms=float(np.percentile(t[15:], 95)))
              for name, t in zip(names, times)}
    scores.update(frames=total, changed_frames=int(np.count_nonzero(changes)),
                  first_frame_pixels=changes[0], last_frame_pixels=changes[-1])
    (out/"render.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=Path, required=True)
    parser.add_argument("--mode", choices=TASKS, default="student")
    parser.add_argument("--out", type=Path, required=True, help="결과를 저장할 새 폴더")
    args = parser.parse_args()
    compare(args.layers, args.mode, args.out)
