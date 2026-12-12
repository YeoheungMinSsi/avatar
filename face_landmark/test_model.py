"""WFLW 검증 이미지에서 98점 랜드마크 가중치를 평가한다."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import INPUT_SIZE, compute_nme, create_landmark_model, wing_loss
from .prepare_dataset import DATA_ROOT, build_dataloader
from .train import MODEL_DIR, get_device, latest_weights_path


@torch.inference_mode()
def evaluate(model, loader, device, max_samples=0):
    model.eval()
    previews = []
    count = 0
    total_loss = total_nme = 0.0
    for images, targets in loader:
        preds = model(images.to(device)).cpu()
        size = len(images)
        total_loss += wing_loss(preds, targets).item() * size
        total_nme += compute_nme(preds, targets).item() * size
        count += size
        # 미리보기 개수와 관계없이 검증셋 전체를 평가한다.
        for i in range(min(size, max_samples - len(previews))):
            previews.append((images[i], targets[i], preds[i]))

    if not count:
        raise ValueError("검증 이미지가 없습니다.")
    return dict(samples=count, val_loss=total_loss / count, val_nme=total_nme / count), previews


def render_preview(sample, index, total):
    image, target, pred = sample
    side = INPUT_SIZE * 4
    rgb = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    face = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (side, side))
    canvas = np.full((side + 72, side * 2, 3), 28, dtype=np.uint8)
    nme = compute_nme(pred.unsqueeze(0), target.unsqueeze(0)).item()
    panels = (("Ground truth", target, (80, 255, 100)), ("Prediction", pred, (65, 80, 255)))
    for j, (label, points, color) in enumerate(panels):
        x0 = j * side
        panel = canvas[36:36 + side, x0:x0 + side]
        panel[:] = face
        cv2.putText(canvas, label, (x0 + 12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        for x, y in np.clip(np.rint(points.numpy() * side), 0, side - 1).astype(int):
            center = (int(x), int(y))
            cv2.circle(panel, center, 3, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(panel, center, 2, color, -1, cv2.LINE_AA)
    info = f"[{index + 1}/{total}]   NME {nme:.2f}%      A: previous    D: next    Q: quit"
    cv2.putText(canvas, info, (12, side + 61), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def visualize_predictions(previews):
    title = "Face Landmark Validation"
    index = 0
    print("왼쪽 초록: 정답 | 오른쪽 빨강: 예측 | a: 이전 | d: 다음 | q: 종료")
    try:
        while True:
            cv2.imshow(title, render_preview(previews[index], index, len(previews)))
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27, 255):
                break
            if key == ord("d"):
                index = min(index + 1, len(previews) - 1)
            elif key == ord("a"):
                index = max(index - 1, 0)
    finally:
        cv2.destroyAllWindows()


def main(weights_path=None, batch_size=64, no_gui=False, max_samples=50, data_root=None):
    weights = Path(weights_path) if weights_path else latest_weights_path()
    if not weights.is_file():
        raise FileNotFoundError(f"가중치 파일을 찾을 수 없습니다: {weights} (--weights로 지정)")
    if data_root is None:
        local = MODEL_DIR.parent / "Data" / "Landmark"
        data_root = local if (local / "test_data" / "labels.csv").is_file() else DATA_ROOT

    device = get_device(allow_cpu=True)
    print(f"평가 장치: {device} | 가중치: {weights} | 데이터: {data_root}")
    model = create_landmark_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    loader, _ = build_dataloader("val", batch_size=batch_size, data_root=data_root)
    metrics, previews = evaluate(model.to(device), loader, device, 0 if no_gui else max_samples)
    print(f"[WFLW {metrics['samples']}장 평가 결과]\n"
          f"  val_loss (Wing Loss): {metrics['val_loss']:.6f}\n"
          f"  val_nme: {metrics['val_nme']:.4f}%")
    if previews:
        visualize_predictions(previews)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", dest="weights_path", type=Path, help="가중치 파일 (기본: 최신 버전)")
    parser.add_argument("--data-root", type=Path, help="test_data 폴더가 있는 WFLW 경로")
    parser.add_argument("--batch-size", type=int, default=64, help="평가 배치 크기")
    parser.add_argument("--max-samples", type=int, default=50, help="미리보기 최대 이미지 수")
    parser.add_argument("--no-gui", action="store_true", help="수치 평가만 실행")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_samples < 0:
        parser.error("--batch-size는 1 이상, --max-samples는 0 이상이어야 합니다.")
    main(**vars(args))
