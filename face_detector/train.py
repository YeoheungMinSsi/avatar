import argparse
from pathlib import Path
import re
import time

import torch

from .model import create_face_detector, decode_grid_predictions, face_detection_loss
from .prepare_dataset import DATA_ROOT, build_dataloader

MODEL_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = MODEL_DIR.parent / "pt" / MODEL_DIR.name
WEIGHTS_PATH = WEIGHTS_DIR / "face_detector.pt"
_VERSION_PATTERN = re.compile(r"^face_detector_v(\d+)\.pt$")


def _existing_versions(weights_dir=WEIGHTS_DIR):
    versions = []
    for path in Path(weights_dir).glob("face_detector_v*.pt"):
        match = _VERSION_PATTERN.match(path.name)
        if match:
            versions.append(int(match.group(1)))
    return versions


def next_weights_path(weights_dir=WEIGHTS_DIR):
    versions = _existing_versions(weights_dir)
    next_ver = max(versions, default=0) + 1
    return Path(weights_dir) / f"face_detector_v{next_ver}.pt"


def latest_weights_path(weights_dir=WEIGHTS_DIR):
    weights_dir = Path(weights_dir)
    # 새 저장 위치가 비어 있으면 이전 버전의 모델 폴더도 확인한다.
    folders = (weights_dir, MODEL_DIR) if weights_dir == WEIGHTS_DIR else (weights_dir,)
    for folder in folders:
        versions = _existing_versions(folder)
        if versions:
            return folder / f"face_detector_v{max(versions)}.pt"
        if (folder / "face_detector.pt").is_file():
            return folder / "face_detector.pt"
    return weights_dir / "face_detector.pt"


def get_device(allow_cpu=False):
    if torch.cuda.is_available():
        print(f"CUDA GPU 사용: {torch.cuda.get_device_name()}")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        print("Mac GPU(MPS) 가속 활성화됨: mps")
        return torch.device("mps")

    if not allow_cpu:
        raise RuntimeError(
            "CUDA 또는 MPS를 사용할 수 없습니다. "
            "CPU로 학습하려면 `--allow-cpu` 옵션을 붙여 실행하세요."
        )
    print("CPU 모드로 학습을 계속 진행합니다.")
    return torch.device("cpu")


@torch.no_grad()
def bbox_iou(y_pred, y_true):
    """얼굴이 있는 샘플에 대한 평균 IoU(정답 박스와 예측 박스의 겹침 비율)."""
    mask = y_true[:, 0]

    p_cx, p_cy, p_w, p_h = y_pred[:, 1], y_pred[:, 2], y_pred[:, 3], y_pred[:, 4]
    t_cx, t_cy, t_w, t_h = y_true[:, 1], y_true[:, 2], y_true[:, 3], y_true[:, 4]

    p_x1, p_y1 = p_cx - p_w * 0.5, p_cy - p_h * 0.5
    p_x2, p_y2 = p_cx + p_w * 0.5, p_cy + p_h * 0.5
    t_x1, t_y1 = t_cx - t_w * 0.5, t_cy - t_h * 0.5
    t_x2, t_y2 = t_cx + t_w * 0.5, t_cy + t_h * 0.5

    inter_w = (torch.minimum(p_x2, t_x2) - torch.maximum(p_x1, t_x1)).clamp(min=0.0)
    inter_h = (torch.minimum(p_y2, t_y2) - torch.maximum(p_y1, t_y1)).clamp(min=0.0)
    inter = inter_w * inter_h

    union = (p_w * p_h) + (t_w * t_h) - inter + 1e-7
    iou = inter / union
    return (iou * mask).sum() / mask.sum().clamp(min=1.0)


def run_epoch(model, loader, device, box_weight=5.0, optimizer=None, scaler=None):
    is_train = optimizer is not None
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=False)
    amp = is_train and scaler.is_enabled()
    cuda = device.type == "cuda"
    model.train(is_train)

    total_loss = 0.0
    total_iou_sum = 0.0
    total_pos = 0.0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=cuda)
            targets = targets.to(device, non_blocking=cuda)
            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", enabled=amp):
                preds = model(images)
            # 좌표 기반 손실과 평가 지표는 FP32로 계산한다.
            preds = preds.float()
            loss = face_detection_loss(preds, targets, box_weight=box_weight)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch_size = images.size(0)
            pos_count = targets[:, 0].sum().item()
            decoded = decode_grid_predictions(preds)
            total_loss += loss.item() * batch_size
            total_iou_sum += bbox_iou(decoded, targets).item() * pos_count
            total_pos += pos_count
            total_samples += batch_size

    return total_loss / max(total_samples, 1), total_iou_sum / max(total_pos, 1.0)


def main(
    epochs=60,
    batch_size=32,
    learning_rate=1e-3,
    weight_decay=1e-4,
    dropout=0.2,
    box_weight=5.0,
    patience=15,
    weights_path=None,
    allow_cpu=False,
    data_root=DATA_ROOT,
    num_workers=1,
    amp=True,
    cache_side=0,
):
    if num_workers < 0:
        raise ValueError("--num-workers는 0 이상이어야 합니다.")
    device = get_device(allow_cpu=allow_cpu)
    weights_path = Path(weights_path) if weights_path is not None else next_weights_path()
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"가중치 저장 예정 경로: {weights_path}")

    cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and amp, init_scale=1024)
    print(f"AMP={scaler.is_enabled()} | workers={num_workers}", flush=True)
    options = dict(batch_size=batch_size, data_root=data_root, pin_memory=cuda)
    train_loader, train_count = build_dataloader("train", num_workers=num_workers, **options)
    val_loader, val_count = build_dataloader("val", num_workers=0, **options)
    if cache_side:
        if cache_side < 256 or train_loader.num_workers:
            raise ValueError("캐시는 256 이상, 프로세스 방식은 --num-workers 0으로 실행하세요.")
        train_loader.dataset.cache_images(cache_side, num_workers)
        val_loader.dataset.cache_images(cache_side, num_workers)
    print(f"학습 샘플: {train_count}장 / 검증 샘플: {val_count}장")
    print(
        f"하이퍼파라미터: epochs={epochs}, batch_size={batch_size}, lr={learning_rate}, "
        f"weight_decay={weight_decay}, dropout={dropout}, box_weight={box_weight}, "
        f"patience={patience}"
    )

    model = create_face_detector(dropout=dropout).to(device)
    if cuda:
        model.to(memory_format=torch.channels_last)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"모델 파라미터 수: {param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_iou = -1.0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_iou = run_epoch(
            model, train_loader, device, box_weight=box_weight, optimizer=optimizer, scaler=scaler
        )
        val_loss, val_iou = run_epoch(
            model, val_loader, device, box_weight=box_weight, optimizer=None
        )
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{epochs} ({elapsed:.1f}s) | "
            f"lr={lr:.1e} | "
            f"train_loss={train_loss:.4f} train_iou={train_iou:.4f} | "
            f"val_loss={val_loss:.4f} val_iou={val_iou:.4f}"
        )

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            no_improve = 0
            torch.save(model.state_dict(), weights_path)
            print(f"  -> 최고 가중치 저장 (val_iou={best_val_iou:.4f}): {weights_path}\n\n")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"검증 IoU가 {patience} 에폭 동안 개선되지 않아 학습을 조기 종료합니다.")
                break

    print(f"학습 완료. 최고 val_iou={best_val_iou:.4f}, 저장 위치: {weights_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-side", type=int, default=0, help="학습용 임시 파일 캐시의 긴 변(px), 0은 사용 안 함")
    parser.add_argument("--epochs", type=int, default=60, help="최대 에폭 수 (기본: 60)")
    parser.add_argument("--batch-size", type=int, default=32, help="배치 크기 (기본: 32)")
    parser.add_argument("--lr", type=float, default=1e-3, help="초기 학습률 (기본: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 가중치 감쇠 (기본: 1e-4)")
    parser.add_argument("--dropout", type=float, default=0.2, help="드롭아웃 비율 (기본: 0.2)")
    parser.add_argument("--box-weight", type=float, default=5.0, help="박스 손실 가중치 (기본: 5.0)")
    parser.add_argument("--patience", type=int, default=15, help="조기 종료 patience (기본: 15)")
    parser.add_argument("--out", type=Path, default=None, help="가중치 파일 경로 (기본: pt/face_detector/에 버전별 저장)")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="데이터셋 경로 (기본: %(default)s)")
    parser.add_argument("--allow-cpu", action="store_true", help="GPU를 사용할 수 없을 때 CPU 학습 허용")
    parser.add_argument("--num-workers", type=int, default=1, help="학습 로딩 작업자 수 (Windows는 스레드, 0이면 동기 로딩)")
    parser.add_argument("--no-amp", action="store_true", help="CUDA 혼합 정밀도 학습 끄기")
    args = parser.parse_args()
    main(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        box_weight=args.box_weight,
        patience=args.patience,
        weights_path=args.out,
        allow_cpu=args.allow_cpu,
        data_root=args.data_root,
        num_workers=args.num_workers,
        amp=not args.no_amp,
        cache_side=args.cache_side,
    )
