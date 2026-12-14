"""얼굴·입 내부·머리 분할 모델을 학습하고 검증 mIoU가 가장 높은 가중치를 보관한다."""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import CLASSES, RESULTS, WEIGHTS, weights_path
from .model import Segmenter, device_for_model, inputs, load_model, predict_logits, scores
from .prepare_dataset import dataset


def batches(data, size, device, rng=None):
    order = np.arange(len(data)) if rng is None else rng.permutation(len(data))
    for start in range(0, len(order), size):
        batch = data[order[start:start+size]]
        x = inputs(batch[..., :3], device)
        y = torch.from_numpy(batch[..., 3]).to(device).long()
        if rng is not None:
            if rng.random() < .5:
                x, y = x.flip(3), y.flip(2)
            gain, bias, gray = torch.rand(3, len(x), 1, 1, 1, device=device)
            x = torch.where(gray < .15, x.mean(1, keepdim=True), x)
            x = (x * (.8 + .4*gain) + .3*bias - .15).clamp_(-1, 1)
        yield x, y


def loss_fn(logits, labels, weights):
    logits = logits.float()
    prob = logits.softmax(1)
    truth = F.one_hot(labels, len(weights)).permute(0, 3, 1, 2).float()
    axes = (0, 2, 3)
    dice = (2*(prob * truth).sum(axes)+1) / (prob.sum(axes) + truth.sum(axes)+1)
    return F.cross_entropy(logits, labels, weight=weights) + .6*(1-dice[1:].mean())


@torch.inference_mode()
def evaluate(model, data, size, device, *, ensemble=False):
    model.eval()
    n = len(CLASSES[model.task])
    matrix = torch.zeros(n, n, dtype=torch.int64)
    for x, y in batches(data, size, device):
        pairs = n*y + predict_logits(model, x, ensemble).argmax(1)
        matrix += torch.bincount(pairs.cpu().flatten(), minlength=n*n).reshape(n, n)
    return scores(matrix, model.task)


def train(task, args):
    device = device_for_model()
    if device.type == "cpu" and not args.allow_cpu:
        raise SystemExit("GPU를 찾지 못했습니다. CPU는 --allow-cpu를 지정하세요.")
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    train_data, valid = dataset(task, "train"), dataset(task, "valid")
    source = args.init_weights
    if not args.scratch and source is None:
        try:
            source = weights_path(task)
        except FileNotFoundError:
            pass
    model = load_model(task, source, device) if source else Segmenter(task).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp, init_scale=1024)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr or (.0002 if source else .002))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00002)
    weights = torch.tensor({"face": [.45, 1, 4, 2, 2, 5], "mouth": [.35, 1, 1, 2, 2, 2.5],
                            "head": [.7, 1., 1., 1.4]}[task], device=device)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    path = weights_path(task, new=True)
    logs = RESULTS / "training" / path.stem
    logs.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), task=task, init_weights=source, lr=opt.param_groups[0]["lr"], device=device, seed=42)
    (logs/"config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    print(f"{device} AMP={scaler.is_enabled()} train={len(train_data)} valid={len(valid)} {path}", flush=True)
    best = -1
    with (logs/"history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "miou", "seconds"])
        for epoch in range(1, args.epochs+1):
            start = time.monotonic()
            model.train()
            total = torch.zeros((), device=device)
            for x, y in batches(train_data, args.batch_size, device, rng):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=scaler.is_enabled()):
                    logits = model(x)
                loss = loss_fn(logits, y, weights)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.detach()*len(x)
            schedule.step()
            avg = float(total)/len(train_data)
            if not math.isfinite(avg):
                raise RuntimeError("학습 손실이 유효하지 않습니다. --no-amp로 확인하세요.")
            miou = evaluate(model, valid, args.batch_size, device)["miou"]
            if miou > best:
                best = miou
                tmp = path.with_suffix(".pt.tmp")
                torch.save(dict(task=task, classes=CLASSES[task], state=model.state_dict(), epoch=epoch), tmp)
                tmp.replace(path)
            elapsed = time.monotonic()-start
            writer.writerow([epoch, avg, miou, elapsed])
            f.flush()
            print(f"{task} {epoch}/{args.epochs} {elapsed:.1f}s loss={avg:.4f} valid mIoU={miou:.3f} best={best:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("face", "mouth", "head", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--scratch", action="store_true")
    start.add_argument("--init-weights", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.lr is not None and not 0 < args.lr < math.inf):
        parser.error("epochs, batch-size, lr은 양수여야 합니다.")
    if args.init_weights and args.task == "both":
        parser.error("--init-weights는 작업 하나를 지정해야 합니다.")
    for task in ("face", "mouth") if args.task == "both" else [args.task]:
        train(task, args)
