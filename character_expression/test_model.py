"""분리된 디자인에서 윤곽 오차, 획의 겹침과 3개 부위 동시 추론 시간을 비교한다."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import DATA, RESULTS, WEIGHTS, weights_path
from .model import TASKS, load_model
from .train import Split, device_for_model, evaluate


@torch.inference_mode()
def measure(data, model):
    scores = evaluate(data, model)
    x = next(data.batches(3))[0]
    samples = []
    for i in range(60):
        start = time.perf_counter()
        model(x).cpu()  # 결과가 호스트 메모리에 도착할 때까지 포함한다.
        if i >= 10:
            samples.append(1000*(time.perf_counter()-start))
    scores.update(parameters=sum(p.numel() for p in model.parameters()),
                  median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)))
    return scores


def report(root, folder, split, device):
    groups = []
    for name in ("train", "valid", "test"):
        with np.load(root/name/"pairs.npz", allow_pickle=False) as data:
            ids = set(data["identity"].tolist())
        if any(ids & others for others in groups):
            raise ValueError("데이터 분할 사이에 중복된 디자인이 있습니다.")
        groups.append(ids)
    path = weights_path("mlp", folder=folder)
    mlp = load_model(path, device, "mlp")
    coords = Split(root, split, device)
    strokes = Split(root, split, device, mlp)
    result = dict(split=split, device=str(device), identities=len(coords.ids),
                  guide=evaluate(coords, None), mlp=dict(file=path.name, **measure(coords, mlp)),
                  constant_stroke=evaluate(strokes, None))
    for task in TASKS[1:]:
        try:
            source = weights_path(task, folder=folder)
            model = load_model(source, device, task, mlp_path=path)
        except (FileNotFoundError, ValueError) as exc:
            print(f"{task} 평가 생략. {exc}")
            continue
        result[task] = dict(file=source.name, **measure(strokes, model))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--split", choices=("valid", "test"), default="test")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    device = torch.device("cpu") if args.cpu else device_for_model()
    result = report(args.data_root, args.weights, args.split, device)
    out = args.report or RESULTS/f"{args.split}_{device.type}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, row in result.items():
        if isinstance(row, dict):
            print(f"{name:16} MAE {row['mean_mae_pct']:.4f}%", end="")
            if "iou_pct" in row["eye"]:
                print(f"  IoU 눈 {row['eye']['iou_pct']:.2f}% 입 {row['mouth']['iou_pct']:.2f}%", end="")
            if "p95_ms" in row:
                print(f"  p95 {row['p95_ms']:.3f} ms", end="")
            print()
    print(out)
