import argparse
from pathlib import Path
import re
import time

import torch

from .model import compute_nme, create_landmark_model, wing_loss
from .prepare_dataset import DATA_ROOT, build_dataloader

MODEL_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = MODEL_DIR.parent / "pt" / MODEL_DIR.name
_VERSION_PATTERN = re.compile(r"^face_landmark_v(\d+)\.pt$")


def _existing_versions(weights_dir=WEIGHTS_DIR):
    versions = []
    for path in Path(weights_dir).glob("face_landmark_v*.pt"):
        match = _VERSION_PATTERN.match(path.name)
        if match:
            versions.append(int(match.group(1)))
    return versions


def next_weights_path(weights_dir=WEIGHTS_DIR):
    versions = _existing_versions(weights_dir)
    return Path(weights_dir) / f"face_landmark_v{max(versions, default=0) + 1}.pt"


def latest_weights_path(weights_dir=WEIGHTS_DIR):
    weights_dir = Path(weights_dir)
    # 새 저장 위치가 비어 있으면 이전 버전의 모델 폴더도 확인한다.
    folders = (weights_dir, MODEL_DIR) if weights_dir == WEIGHTS_DIR else (weights_dir,)
    for folder in folders:
        versions = _existing_versions(folder)
        if versions:
            return folder / f"face_landmark_v{max(versions)}.pt"
    return weights_dir / "face_landmark_v1.pt"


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


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    is_train = optimizer is not None
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=False)
    amp = is_train and scaler.is_enabled()
    cuda = device.type == "cuda"
    model.train(is_train)

    total_loss = 0.0
    total_nme = 0.0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, landmarks in loader:
            images = images.to(device, non_blocking=cuda)
            landmarks = landmarks.to(device, non_blocking=cuda)
            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", enabled=amp):
                preds = model(images)
            # 좌표 기반 손실과 평가 지표는 FP32로 계산한다.
            preds = preds.float()
            loss = wing_loss(preds, landmarks)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_nme += compute_nme(preds, landmarks).item() * batch_size
            total_samples += batch_size

    return total_loss / max(total_samples, 1), total_nme / max(total_samples, 1)


def main(
    epochs=40,
    batch_size=64,
    learning_rate=1e-3,
    weight_decay=1e-4,
    dropout=0.15,
    patience=10,
    weights_path=None,
    allow_cpu=False,
    data_root=DATA_ROOT,
    num_workers=2,
    amp=True,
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
    print(f"학습 샘플: {train_count}장 / 검증 샘플: {val_count}장")
    print(
        f"하이퍼파라미터: epochs={epochs}, batch_size={batch_size}, lr={learning_rate}, "
        f"weight_decay={weight_decay}, dropout={dropout}, patience={patience}"
    )

    model = create_landmark_model(dropout=dropout).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"모델 파라미터 수: {param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_nme = float("inf")
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_nme = run_epoch(model, train_loader, device, optimizer=optimizer, scaler=scaler)
        val_loss, val_nme = run_epoch(model, val_loader, device, optimizer=None)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{epochs} ({elapsed:.1f}s) | "
            f"lr={lr:.1e} | "
            f"train_loss={train_loss:.4f} train_nme={train_nme:.2f}% | "
            f"val_loss={val_loss:.4f} val_nme={val_nme:.2f}%"
        )

        if val_nme < best_val_nme:
            best_val_nme = val_nme
            no_improve = 0
            torch.save(model.state_dict(), weights_path)
            print(f"  -> 최고 가중치 저장 (val_nme={best_val_nme:.2f}%): {weights_path}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"검증 NME가 {patience} 에폭 동안 개선되지 않아 학습을 조기 종료합니다.")
                break

    print(f"학습 완료. 최고 val_nme={best_val_nme:.2f}%, 저장 위치: {weights_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40, help="최대 에폭 수 (기본: 40)")
    parser.add_argument("--batch-size", type=int, default=64, help="배치 크기 (기본: 64)")
    parser.add_argument("--lr", type=float, default=1e-3, help="초기 학습률 (기본: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 가중치 감쇠 (기본: 1e-4)")
    parser.add_argument("--dropout", type=float, default=0.15, help="드롭아웃 비율 (기본: 0.15)")
    parser.add_argument("--patience", type=int, default=10, help="조기 종료 patience (기본: 10)")
    parser.add_argument("--out", type=Path, default=None, help="가중치 파일 경로 (기본: pt/face_landmark/에 버전별 저장)")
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
        patience=args.patience,
        weights_path=args.out,
        allow_cpu=args.allow_cpu,
        data_root=args.data_root,
        num_workers=args.num_workers,
        amp=not args.no_amp,
    )
