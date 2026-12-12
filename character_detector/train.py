import argparse
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .prepare_dataset import ROOT, DATA_ROOT, GRID_SIZE, build_loader, create_face_detector

WEIGHTS_DIR = ROOT / "pt" / "character_detector"


def weights_path(new=False):
    versions = [int(p.stem.split("_v")[-1]) for p in WEIGHTS_DIR.glob("character_detector_v*.pt")
                if p.stem.split("_v")[-1].isdigit()]
    version = max(versions, default=0) + int(new)
    if version == 0:
        raise FileNotFoundError("먼저 python -m character_detector.train 을 실행하세요.")
    return WEIGHTS_DIR / f"character_detector_v{version}.pt"


def device_for_model():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def detection_loss(pred, target):
    # 배경이 훨씬 많은 격자이므로 focal loss를 사용한다.
    logits, mask = pred[:, 0], target[:, 0]
    ce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    focal = ce * (logits.sigmoid() - mask).square()
    # 격자 단위 중심 차이와 정규화된 너비/높이로 IoU 계산
    error = (pred[:, 1:3] - target[:, 1:3]).abs()
    size = pred[:, 3:5].clamp_min(1e-6)
    truth = target[:, 3:5].clamp_min(1e-6)
    overlap = torch.minimum(torch.minimum(size, truth), (size+truth)/2 - error/GRID_SIZE)
    inter = overlap.clamp_min(0).prod(dim=1)
    iou = inter / (size.prod(dim=1) + truth.prod(dim=1) - inter).clamp_min(1e-7)
    regression = 2*(1-iou) + error.sum(dim=1) + (size.log()-truth.log()).abs().sum(dim=1)
    return (focal.sum() + (regression*mask).sum()) / mask.sum().clamp_min(1)


def run_epoch(model, loader, device, scaler, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total = 0.0
    with torch.set_grad_enabled(train):
        for step, (images, labels) in enumerate(loader, 1):
            x = images.to(device, non_blocking=True).float().div_(255)
            labels = labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
                gain = torch.rand((len(x), 1, 1, 1), device=device)*0.4 + 0.8
                x = (x * gain).clamp_(0, 1)
            with torch.autocast("cuda", enabled=train and scaler.is_enabled()):
                pred = model(x)
            loss = detection_loss(pred.float(), labels)
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError("비정상 손실값입니다. --no-amp로 확인하세요.")
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if step == 1 or step % 50 == 0:
                    print(f"  train {step}/{len(loader)} loss={value:.4f}", flush=True)
            total += value * len(x)
    return total / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="캐릭터 얼굴 검출 학습")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--init-weights", type=Path, help="추가 학습할 기존 가중치")
    parser.add_argument("--scale-augment", action="store_true", help="학습 이미지 크기와 위치를 무작위로 조정")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.num_workers < 0:
        parser.error("epochs, batch-size, lr은 양수이고 num-workers는 0 이상이어야 합니다.")
    device = device_for_model()
    if device.type == "cpu" and not args.allow_cpu:
        parser.error("CUDA/MPS가 없습니다. CPU 학습은 --allow-cpu를 지정하세요.")
    cuda = device.type == "cuda"
    train = build_loader(args.data_root, "train", args.batch_size, args.num_workers, cuda, args.scale_augment)
    valid = build_loader(args.data_root, "valid", args.batch_size, 0, cuda)
    out = args.out or weights_path(new=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = create_face_detector(dropout=0.1)
    if args.init_weights:
        if args.init_weights.resolve() == out.resolve():
            parser.error("기존 가중치와 새 저장 경로를 구분하세요.")
        model.load_state_dict(torch.load(args.init_weights, map_location="cpu", weights_only=True))
    model.to(device)
    if cuda:
        model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and not args.no_amp, init_scale=1024)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr/20)
    print(f"{device} AMP={scaler.is_enabled()} train={len(train.dataset)} valid={len(valid.dataset)} {out}")
    best = math.inf
    for epoch in range(1, args.epochs+1):
        start = time.monotonic()
        loss = run_epoch(model, train, device, scaler, opt)
        val = run_epoch(model, valid, device, scaler)
        scheduler.step()
        if val < best:
            tmp = out.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(out)
            best = val
        print(f"Epoch {epoch}/{args.epochs} {time.monotonic()-start:.1f}s train={loss:.4f} val={val:.4f} best={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
