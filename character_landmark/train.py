"""캐릭터 얼굴 98점 학습. 검증 NME가 가장 낮은 가중치를 저장한다."""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

if "." in __package__:
    from ..face_landmark.train import augment_geometry
    from ..face_landmark.model.losses import heatmap_loss, wing_loss
else:
    from face_landmark.train import augment_geometry
    from face_landmark.model.losses import heatmap_loss, wing_loss

from . import COMMON58, COUNT, DATA_ROOT, MIRROR, RESULTS, WEIGHTS, weights_path
from .model import create_model, device_for_model, errors, input_tensor
from .prepare_dataset import Faces


def run_epoch(model, batches, device, optimizer=None, scaler=None, augment=True):
    training = optimizer is not None
    model.train(training)
    total = torch.zeros(2, device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for rgb, points in batches:
            x = input_tensor(rgb, device)
            target = torch.from_numpy(points).to(device)
            if training and augment:
                x, target = augment_geometry(x, target, flip_order=MIRROR)
                gain, bias, gray = torch.rand((3, len(x), 1, 1, 1), device=device)
                x = torch.where(gray < 0.25, x.mean(1, keepdim=True), x)
                x = (x * (0.7 + 0.6*gain) + 0.2*bias - 0.1).clamp_(0, 1)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=training and scaler.is_enabled()):
                pred, logits = model(x, return_logits=True)
            # 새로 추정한 40점이 기존 좌표 학습을 지배하지 않도록 공통점에 가중치를 둔다.
            coords = pred.float()
            loss = (.65 * wing_loss(coords, target)
                    + .35 * wing_loss(coords[:, COMMON58], target[:, COMMON58])
                    + .05 * heatmap_loss(logits, target))
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += torch.stack((loss.detach(), errors(pred.detach(), target).mean())) * len(x)
            count += len(x)
    values = (total / count).tolist()
    if not all(map(math.isfinite, values)):
        raise RuntimeError("손실 또는 NME가 유효하지 않습니다. --no-amp로 확인하세요.")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scratch", action="store_true")
    source.add_argument("--init-weights", type=Path)
    args = parser.parse_args()
    if not args.scratch and args.init_weights is None:
        try:
            args.init_weights = weights_path()
        except FileNotFoundError:
            pass
    if args.lr is None:
        args.lr = 0.0001 if args.init_weights else 0.001
    if min(args.epochs, args.batch_size, args.lr) <= 0 or not math.isfinite(args.lr):
        parser.error("epochs, batch-size, lr은 양수여야 합니다.")
    device = device_for_model()
    if device.type == "cpu" and not args.allow_cpu:
        parser.error("CUDA/MPS를 찾을 수 없습니다. CPU 학습은 --allow-cpu를 지정하세요.")
    train, valid = (Faces(args.data_root, split) for split in ("train", "valid"))
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    model = create_model(args.init_weights, upgrade=True).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp, init_scale=1024)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr/50)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    path = weights_path(new=True)
    logs = RESULTS / "training" / path.stem
    logs.mkdir(exist_ok=True, parents=True)
    print(f"{device} points={COUNT} AMP={scaler.is_enabled()} train={len(train)} valid={len(valid)} "
          f"init={args.init_weights or 'scratch'} out={path}", flush=True)
    config = dict(vars(args), seed=42, device=device, output=path, landmarks=COUNT)
    (logs / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    best = math.inf
    with (logs / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_nme", "valid_loss", "valid_nme", "lr", "seconds"])
        for epoch in range(1, args.epochs+1):
            start = time.monotonic()
            loss, nme = run_epoch(model, train.batches(args.batch_size, rng), device,
                                  opt, scaler, not args.no_augment)
            val_loss, val_nme = run_epoch(model, valid.batches(args.batch_size), device)
            if val_nme < best:
                tmp = path.with_suffix(".pt.tmp")
                torch.save(model.state_dict(), tmp)
                tmp.replace(path)
                best = val_nme
            seconds = time.monotonic() - start
            writer.writerow([epoch, loss, nme, val_loss, val_nme, opt.param_groups[0]["lr"], seconds])
            f.flush()
            schedule.step()
            print(f"{epoch}/{args.epochs} {seconds:.1f}s train NME={nme:.2f}% "
                  f"valid NME={val_nme:.2f}% best={best:.2f}%", flush=True)


if __name__ == "__main__":
    main()
