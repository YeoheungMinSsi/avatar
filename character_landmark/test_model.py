"""캐릭터 28·58·98점 모델을 같은 분할의 자동 라벨과 비교한다."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import ANCHORS58, COMMON58, COUNT, DATA_ROOT, groups_for, weights_path
from .model import create_model, device_for_model, errors, input_tensor
from .prepare_dataset import Faces


@torch.inference_mode()
def evaluate(model, dataset, batch_size):
    device = next(model.parameters()).device
    predictions = []
    for rgb, _ in dataset.batches(batch_size):
        predictions.append(model(input_tensor(rgb, device)).cpu())
    points = torch.cat(predictions)
    distances = errors(points, torch.from_numpy(dataset.points)).numpy()
    per_face = distances.mean(1)
    groups = groups_for(points.shape[1])
    measures = dict(samples=len(dataset), landmarks=points.shape[1], nme_pct=float(per_face.mean()),
                    median_pct=float(np.median(per_face)), p90_pct=float(np.percentile(per_face, 90)),
                    groups_pct={name: float(distances[:, lo:hi].mean())
                                for name, (lo, hi) in groups.items()})
    if points.shape[1] == COUNT:
        measures["added_40_nme_pct"] = float(np.delete(distances, COMMON58, axis=1).mean())
        distances = distances[:, COMMON58]
    if distances.shape[1] == 58:
        measures["common_58_nme_pct"] = float(distances.mean())
        measures["added_30_nme_pct"] = float(np.delete(distances, ANCHORS58, axis=1).mean())
        distances = distances[:, ANCHORS58]
    measures["original_28_nme_pct"] = float(distances.mean())
    return measures, points.numpy(), per_face


def render_preview(rgb, label, pred, i, total, error):
    side = 384
    canvas = np.full((side+80, side*2, 3), 30, np.uint8)
    face = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (side, side))
    nose = groups_for(len(label))["nose"][0]
    panels = [(f"Auto label ({len(label)})", label, (95, 255, 120)), ("Prediction", pred, (90, 100, 255))]
    for col, (title, points, color) in enumerate(panels):
        left = col * side
        cv2.putText(canvas, title, (left+12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
        panel = canvas[40:40+side, left:left+side]
        panel[:] = face
        for j, (x, y) in enumerate(np.rint(points * side).astype(int)):
            center = (int(x), int(y))
            cv2.circle(panel, center, 4, (22, 22, 22), -1, cv2.LINE_AA)
            cv2.circle(panel, center, 2, (0, 205, 255) if j == nose else color, -1, cv2.LINE_AA)
    text = f"{i+1}/{total}   NME {error:.2f}%     A: previous    D / Space: next    Q: quit"
    cv2.putText(canvas, text, (12, side+66), cv2.FONT_HERSHEY_SIMPLEX, .58, (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--report", type=Path, help="새 JSON 파일에 평가 결과 저장")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("배치 크기는 양수여야 합니다.")
    device = device_for_model()
    path = args.weights or weights_path()
    model = create_model(path).to(device).eval()
    data = Faces(args.data_root, args.split, model.num_landmarks)
    metrics, pred, per_face = evaluate(model, data, args.batch_size)
    report = dict(weights=path.name, device=str(device), split=args.split, labels="automatic", **metrics)
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    if args.no_gui:
        return
    i = 0
    try:
        while True:
            canvas = render_preview(data.rgb[data.rows[i]], data.points[i], pred[i], i, len(data), per_face[i])
            cv2.imshow("Character landmarks", canvas)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), ord("Q"), 27, 255):
                break
            if key in (ord("d"), ord("D"), 32):
                i = min(len(data)-1, i+1)
            elif key in (ord("a"), ord("A")):
                i = max(0, i-1)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
