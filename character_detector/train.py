import argparse
import csv
import json
import math
import random
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .prepare_dataset import ROOT, DATA_ROOT, build_loader, create_face_detector
from .pyramid import PyramidDetector, is_pyramid_state

WEIGHTS_DIR = ROOT / "pt" / "character_detector"


def weights_path(new=False):
    prefix = "character_detector_v"
    versions = {int(p.stem[len(prefix):]): p for p in WEIGHTS_DIR.glob(f"{prefix}*.pt")
                if p.stem[len(prefix):].isdecimal() and p.is_file()}
    if new:
        return WEIGHTS_DIR / f"{prefix}{max(versions, default=0) + 1}.pt"
    if not versions:
        raise FileNotFoundError("먼저 python -m character_detector.train 을 실행하세요.")
    return versions[max(versions)]


def device_for_model():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def level_loss(pred, target):
    # 배경이 훨씬 많은 격자이므로 focal loss를 사용한다.
    logits, mask = pred[:, 0], target[:, 0]
    ce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    focal = ce * (logits.sigmoid() - mask).square()
    # 격자 단위 중심 차이와 정규화된 너비/높이로 IoU 계산
    error = (pred[:, 1:3] - target[:, 1:3]).abs()
    size = pred[:, 3:5].clamp_min(1e-6)
    truth = target[:, 3:5].clamp_min(1e-6)
    overlap = torch.minimum(torch.minimum(size, truth), (size+truth)/2 - error/pred.shape[-1])
    inter = overlap.clamp_min(0).prod(dim=1)
    iou = inter / (size.prod(dim=1) + truth.prod(dim=1) - inter).clamp_min(1e-7)
    regression = 2*(1-iou) + error.sum(dim=1) + (size.log()-truth.log()).abs().sum(dim=1)
    return focal.sum() + (regression*mask).sum(), mask.sum()


def detection_loss(pred, target):
    if isinstance(pred, (list, tuple)):
        losses, counts = zip(*(level_loss(p.float(), t) for p, t in zip(pred, target, strict=True)))
        return sum(losses) / sum(counts).clamp_min(1)
    loss, count = level_loss(pred.float(), target)
    return loss / count.clamp_min(1)


def run_epoch(model, loader, device, scaler, optimizer=None):
    train = optimizer is not None
    model.train(train)
    if isinstance(model, PyramidDetector) and not next(model.base.s1.parameters()).requires_grad:
        model.base.s1.eval()
        model.base.s2.eval()
    total = 0.0
    with torch.set_grad_enabled(train):
        for step, (images, labels) in enumerate(loader, 1):
            x = images.to(device, non_blocking=True).float().div_(255)
            if isinstance(labels, (tuple, list)):
                labels = [level.to(device, non_blocking=True) for level in labels]
            else:
                labels = labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            if train and loader.dataset.augment:
                gain = torch.rand((len(x), 1, 1, 1), device=device)*0.4 + 0.8
                x = (x * gain).clamp_(0, 1)
            with torch.autocast("cuda", enabled=train and scaler.is_enabled()):
                pred = model(x)
            loss = detection_loss(pred, labels)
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


def save_weights(model, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def initialize_model(init_weights=None, *, scratch=False, pyramid=False):
    if init_weights is None and not scratch:
        try:
            init_weights = weights_path()
        except FileNotFoundError:
            print("저장된 캐릭터 가중치가 없어 처음부터 학습합니다.")

    model = create_face_detector(dropout=0.1)
    if init_weights is not None:
        state = torch.load(init_weights, map_location="cpu", weights_only=True)
        if is_pyramid_state(state):
            model = PyramidDetector(model)
        model.load_state_dict(state)
    if pyramid and not isinstance(model, PyramidDetector):
        model = PyramidDetector(model)
    if isinstance(model, PyramidDetector) and init_weights is not None:
        model.base.s1.requires_grad_(False)
        model.base.s2.requires_grad_(False)
    return model, init_weights


def build_parser():
    parser = argparse.ArgumentParser(description="캐릭터 얼굴 검출 학습")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--run-dir", type=Path, help="설정, 에폭별 손실 및 마지막 가중치를 저장할 새 폴더")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init-weights", type=Path, help="추가 학습할 가중치 경로 (기본값: 최신 버전)")
    source.add_argument("--scratch", action="store_true", help="저장된 가중치를 불러오지 않고 처음부터 학습")
    parser.add_argument("--no-augment", dest="augment", action="store_false",
                        help="좌우 반전과 밝기 변경을 포함한 모든 학습 증강 끄기 (개별 옵션보다 우선)")
    parser.add_argument("--scale-augment", action=argparse.BooleanOptionalAction, default=True,
                        help="학습 이미지 크기와 위치를 무작위로 조정 (기본 켜짐)")
    parser.add_argument("--style-augment", action=argparse.BooleanOptionalAction, default=True,
                        help="흑백, 선화, 대비, 블러 및 노이즈 증강 (기본 켜짐)")
    parser.add_argument("--pyramid", action="store_true", help="384px 입력과 3개 검출 헤드 사용")
    parser.add_argument("--mosaic", type=float, default=0.2, help="4장 합성 확률 (기본 0.2, 0이면 끔)")
    return parser


def parse_args(parser, argv=None):
    args = parser.parse_args(argv)
    if not 0 <= args.mosaic <= 1:
        parser.error("--mosaic은 0~1 범위여야 합니다.")
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.num_workers < 0:
        parser.error("epochs, batch-size, lr은 양수이고 num-workers는 0 이상이어야 합니다.")
    if not args.augment:
        args.scale_augment = args.style_augment = False
        args.mosaic = 0.0
    return args


def main():
    parser = build_parser()
    args = parse_args(parser)
    device = device_for_model()
    if device.type == "cpu" and not args.allow_cpu:
        parser.error("CUDA/MPS가 없습니다. CPU 학습은 --allow-cpu를 지정하세요.")
    cuda = device.type == "cuda"
    torch.manual_seed(42)
    random.seed(42)
    model, args.init_weights = initialize_model(
        args.init_weights, scratch=args.scratch, pyramid=args.pyramid)
    args.pyramid = isinstance(model, PyramidDetector)
    out = args.out or weights_path(new=True)
    if args.init_weights and args.init_weights.resolve() == out.resolve():
        parser.error("기존 가중치와 새 저장 경로를 구분하세요.")
    print(f"초기 가중치: {args.init_weights or '무작위 초기화'} | pyramid={args.pyramid}", flush=True)
    print(f"학습 증강: style={args.style_augment} scale={args.scale_augment} "
          f"mosaic={args.mosaic:.1%} flip/brightness={args.augment}", flush=True)
    train = build_loader(args.data_root, "train", args.batch_size, args.num_workers, cuda,
                         args.scale_augment, args.pyramid, args.mosaic, args.style_augment,
                         augment=args.augment)
    valid = build_loader(args.data_root, "valid", args.batch_size, 0, cuda, pyramid=args.pyramid)
    if args.run_dir:
        last = args.run_dir / "last.pt"
        if last.resolve() == out.resolve():
            parser.error("--out에는 마지막 가중치와 다른 경로를 지정하세요.")
        args.run_dir.mkdir(parents=True, exist_ok=False)
        config = {**vars(args), "out": out, "device": device, "seed": 42}
        (args.run_dir / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
        history = args.run_dir / "history.csv"
        with history.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "best_epoch", "lr", "seconds"])
    out.parent.mkdir(parents=True, exist_ok=True)
    model.to(device)
    if cuda:
        model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and not args.no_amp, init_scale=1024)
    params = model.parameters()
    if args.pyramid and args.init_weights:
        params = [dict(params=model.base.parameters(), lr=args.lr/4),
                  dict(params=[p for n, p in model.named_parameters() if not n.startswith("base.")])]
    opt = torch.optim.AdamW(params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr/20)
    print(f"{device} AMP={scaler.is_enabled()} train={len(train.dataset)} valid={len(valid.dataset)} {out}")
    best = math.inf
    best_epoch = 0
    for epoch in range(1, args.epochs+1):
        start = time.monotonic()
        lr = opt.param_groups[-1]["lr"]
        loss = run_epoch(model, train, device, scaler, opt)
        val = run_epoch(model, valid, device, scaler)
        scheduler.step()
        if val < best:
            save_weights(model, out)
            best = val
            best_epoch = epoch
        if args.run_dir:
            save_weights(model, last)
            with history.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, loss, val, best_epoch, lr, time.monotonic()-start])
        print(f"Epoch {epoch}/{args.epochs} {time.monotonic()-start:.1f}s train={loss:.4f} val={val:.4f} best={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
