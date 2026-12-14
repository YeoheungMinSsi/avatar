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

from . import CLASSES, DATA, RESULTS, WEIGHTS, weights_path
from .model import ARCHITECTURES, Segmenter, device_for_model, inputs, load_model, predict_logits, scores
from .prepare_dataset import dataset


def batches(data, size, device, rng=None, extra=None, eye_data=None):
    arrays = [a for a in (data, extra, eye_data) if a is not None]
    count = sum(map(len, arrays))
    order = np.arange(count) if rng is None else rng.permutation(count)
    for start in range(0, len(order), size):
        indices = order[start:start+size]
        if len(arrays) == 1:
            batch = data[indices]
        else:
            # Windows에서 파일 전체를 복사하지 않고 배치만 합친다.
            batch = np.empty((len(indices), *data.shape[1:]), dtype=data.dtype)
            offset = 0
            for array in arrays:
                selected = (indices >= offset) & (indices < offset + len(array))
                batch[selected] = array[indices[selected] - offset]
                offset += len(array)
        x = inputs(batch[..., :3], device)
        y = torch.from_numpy(batch[..., 3]).to(device).long()
        if rng is not None:
            if rng.random() < .5:
                x, y = x.flip(3), y.flip(2)
            gain, bias, gray = torch.rand(3, len(x), 1, 1, 1, device=device)
            x = torch.where(gray < .15, x.mean(1, keepdim=True), x)
            x = (x * (.8 + .4*gain) + .3*bias - .15).clamp_(-1, 1)
        yield x, y


def eye_boundary(truth):
    """눈썹·눈·홍채의 3×3 이웃에서 클래스가 바뀌는 양쪽을 표시한다."""
    parts = truth[:, 2:5]
    return (F.max_pool2d(parts, 3, 1, 1) + F.max_pool2d(-parts, 3, 1, 1)).amax(1)


def loss_fn(logits, labels, weights, *, eye_loss=False, boundary=None):
    logits = logits.float()
    prob = logits.softmax(1)
    truth = torch.zeros_like(prob).scatter_(1, labels.unsqueeze(1), 1.)
    axes = (0, 2, 3)
    dice = (2*(prob * truth).sum(axes)+1) / (prob.sum(axes) + truth.sum(axes)+1)
    if eye_loss:
        # 홍채 안쪽과 눈 전체의 외곽선을 분리해 학습한다.
        edge = eye_boundary(truth)
        attention = 1 + edge
        ce = F.cross_entropy(logits, labels, weight=weights, reduction="none")
        outer = prob[:, 3] + prob[:, 4]
        target = truth[:, 3] + truth[:, 4]
        whole = (2*(outer*target).sum()+1) / (outer.sum()+target.sum()+1)
        loss = ((ce * attention).mean() + .6*(1-dice[1:].mean())
                + .24*(1-dice[2:5].mean()) + .12*(1-whole))
        if boundary is not None:
            loss += .1*F.binary_cross_entropy_with_logits(boundary.float(), edge, weight=1+4*edge)
        return loss
    return F.cross_entropy(logits, labels, weight=weights) + .6*(1-dice[1:].mean())


def eye_overlap(prediction, target):
    """부위별 면적과 1픽셀 안쪽 경계의 교집합·합집합을 배치별로 집계한다."""
    def masks(labels):
        eyes, iris = labels == 3, labels == 4
        region = torch.stack((labels == 2, eyes, iris, eyes | iris), dim=1)
        # 패치 바깥은 배경으로 간주한다.
        outside = F.pad((~region).float(), (1, 1, 1, 1), value=1.)
        border = region & (F.max_pool2d(outside, 3, 1) > 0)
        return torch.stack((region, border))

    pred, ref = masks(prediction), masks(target)
    return torch.stack((pred & ref, pred | ref)).sum((2, 4, 5)).cpu()


@torch.inference_mode()
def evaluate(model, data, size, device, *, ensemble=False, per_image=None, eye_metrics=False):
    model.eval()
    n = len(CLASSES[model.task])
    matrix = torch.zeros(n, n, dtype=torch.int64)
    if eye_metrics:
        overlaps = torch.zeros(2, 2, 4, dtype=torch.int64)
    for x, y in batches(data, size, device):
        prediction = predict_logits(model, x, ensemble).argmax(1)
        if eye_metrics:
            overlaps += eye_overlap(prediction, y)
        pairs = (n*y + prediction).cpu()
        if per_image is not None:
            offsets = torch.arange(len(y)).view(-1, 1, 1) * (n*n)
            counts = torch.bincount((pairs + offsets).flatten(), minlength=len(y)*n*n)
            counts = counts.reshape(len(y), n, n)
            per_image.append(counts.numpy())
            matrix += counts.sum(0)
        else:
            matrix += torch.bincount(pairs.flatten(), minlength=n*n).reshape(n, n)
    report = scores(matrix, model.task)
    if eye_metrics:
        area, border = overlaps[0] / overlaps[1].clamp_min(1)
        names = ("brows", "eyes", "iris", "whole_eye")
        report["whole_eye_iou"] = float(area[-1])
        report["boundary_iou_1px"] = dict(zip(names, border.tolist()))
    return report


def train(task, args):
    device = device_for_model()
    if device.type == "cpu" and not args.allow_cpu:
        raise SystemExit("GPU를 찾지 못했습니다. CPU는 --allow-cpu를 지정하세요.")
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    train_data, valid = dataset(task, "train"), dataset(task, "valid")
    def additional(folder, flags=""):
        path = DATA/folder/f"{task}.bin"
        if not path.is_file():
            raise FileNotFoundError(f"python -m character_segmentation.extra_faces{flags} 를 먼저 실행하세요.")
        return np.memmap(path, mode="r", dtype=np.uint8).reshape(-1, *train_data.shape[1:])

    extra = additional("extra") if args.extra_train else None
    eye_data = additional("extra_eyes", " --eyes") if args.eye_data else None
    train_size = sum(len(a) for a in (train_data, extra, eye_data) if a is not None)
    source = args.init_weights
    if not args.scratch and source is None:
        try:
            source = weights_path(task)
        except FileNotFoundError:
            pass
    model = (load_model(task, source, device, architecture=args.architecture) if source
             else Segmenter(task, args.architecture or "base").to(device))
    supervise_boundary = args.eye_loss and model.eye_fusion is not None
    if args.flip_weight is not None:
        model.flip_weight = args.flip_weight
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp, init_scale=1024)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr or (.0002 if source else .002))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00002)
    values = args.class_weights or {"face": [.45, 1, 4, 2, 2, 5], "mouth": [.35, 1, 1, 2, 2, 2.5],
                                   "head": [.7, 1., 1., 1.4]}[task]
    weights = torch.tensor(values, device=device, dtype=torch.float32)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    path = args.run_dir/"best.pt" if args.run_dir else weights_path(task, new=True)
    logs = args.run_dir or RESULTS / "training" / path.stem
    logs.mkdir(parents=True, exist_ok=args.run_dir is None)
    config = dict(vars(args), task=task, init_weights=source, lr=opt.param_groups[0]["lr"], device=device, seed=42)
    config.update(architecture=model.architecture, class_weights=values, amp=scaler.is_enabled(),
                  flip_weight=model.flip_weight,
                  train_size=train_size, valid_size=len(valid))
    (logs/"config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    print(f"{device} AMP={scaler.is_enabled()} train={train_size} valid={len(valid)} {path}", flush=True)
    best = reference = -1.
    stale = 0
    with (logs/"history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "miou", "seconds", *CLASSES[task]])
        for epoch in range(1, args.epochs+1):
            start = time.monotonic()
            model.train()
            total = torch.zeros((), device=device)
            for x, y in batches(train_data, args.batch_size, device, rng, extra, eye_data):
                opt.zero_grad(set_to_none=True)
                boundary = None
                with torch.autocast("cuda", enabled=scaler.is_enabled()):
                    if supervise_boundary:
                        logits, boundary = model(x, return_boundary=True)
                    else:
                        logits = model(x)
                loss = loss_fn(logits, y, weights, eye_loss=args.eye_loss, boundary=boundary)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.detach()*len(x)
            schedule.step()
            avg = float(total)/train_size
            if not math.isfinite(avg):
                raise RuntimeError("학습 손실이 유효하지 않습니다. --no-amp로 확인하세요.")
            metrics = evaluate(model, valid, args.batch_size, device)
            miou = metrics["miou"]
            if miou > best:
                best = miou
                tmp = path.with_suffix(".pt.tmp")
                torch.save(dict(task=task, classes=CLASSES[task], architecture=model.architecture, flip_weight=model.flip_weight,
                                state=model.state_dict(), epoch=epoch), tmp)
                tmp.replace(path)
            elapsed = time.monotonic()-start
            writer.writerow([epoch, avg, miou, elapsed, *metrics["iou"].values()])
            f.flush()
            print(f"{task} {epoch}/{args.epochs} {elapsed:.1f}s loss={avg:.4f} valid mIoU={miou:.3f} best={best:.3f}", flush=True)
            if miou > reference + args.min_delta:
                reference, stale = miou, 0
            else:
                stale += 1
            if args.patience and stale >= args.patience:
                print(f"검증 mIoU 개선 정체로 {epoch}에포크에서 종료", flush=True)
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("face", "mouth", "head", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--architecture", choices=ARCHITECTURES, help="기본값은 초기 가중치의 구조, 새 학습은 base")
    parser.add_argument("--run-dir", type=Path, help="자동 선택 대상에서 제외할 후보의 새 저장 폴더")
    parser.add_argument("--extra-train", action="store_true", help="얼굴 또는 머리 학습에 일반 등급 패치 추가")
    parser.add_argument("--eye-loss", action="store_true", help="얼굴의 눈썹·눈·홍채 경계와 눈 전체를 함께 학습")
    parser.add_argument("--eye-data", action="store_true", help="얼굴 학습에 06~11 묶음 추가")
    parser.add_argument("--flip-weight", type=float, help="추론용 좌우 반전 비중을 저장. 학습과 단일 검증에는 미적용")
    parser.add_argument("--class-weights", type=float, nargs="+", help="배경부터 순서대로 지정할 클래스별 손실 가중치")
    parser.add_argument("--patience", type=int, default=0, help="개선 없는 에포크 수에 도달하면 종료. 0이면 끔")
    parser.add_argument("--min-delta", type=float, default=0., help="조기 종료 대기 시간을 초기화할 mIoU 개선량")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--scratch", action="store_true")
    start.add_argument("--init-weights", type=Path)
    args = parser.parse_args()
    if args.flip_weight is not None and not 0 <= args.flip_weight <= 1:
        parser.error("--flip-weight는 0 이상 1 이하여야 합니다.")
    if args.epochs < 1 or args.batch_size < 1 or (args.lr is not None and not 0 < args.lr < math.inf):
        parser.error("epochs, batch-size, lr은 양수여야 합니다.")
    if args.task == "both" and (args.init_weights or args.run_dir or args.extra_train or args.class_weights):
        parser.error("가중치, 추가 데이터, 후보 경로는 작업 하나를 지정해야 합니다.")
    if args.task == "mouth" and args.extra_train:
        parser.error("추가 패치는 얼굴과 머리 학습용입니다.")
    if (args.eye_loss or args.eye_data or args.architecture == "eye_fusion") and args.task != "face":
        parser.error("eye_fusion과 눈 학습 옵션은 --task face 전용입니다.")
    if args.patience < 0 or not 0 <= args.min_delta < 1:
        parser.error("patience는 0 이상, min-delta는 0 이상 1 미만이어야 합니다.")
    if args.class_weights and (len(args.class_weights) != len(CLASSES[args.task])
                               or not all(0 < v < math.inf for v in args.class_weights)):
        parser.error("클래스마다 양수 가중치를 하나씩 입력하세요.")
    for task in ("face", "mouth") if args.task == "both" else [args.task]:
        train(task, args)
