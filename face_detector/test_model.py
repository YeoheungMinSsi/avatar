import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import INPUT_SIZE, create_face_detector, decode_grid_predictions, face_detection_loss
from .prepare_dataset import build_dataloader
from .train import bbox_iou, latest_weights_path


def get_eval_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def box_to_pixels(cx, cy, bw, bh, width, height):
    x1 = int(max(0, min(width - 1, (cx - bw * 0.5) * width)))
    y1 = int(max(0, min(height - 1, (cy - bh * 0.5) * height)))
    x2 = int(max(0, min(width - 1, (cx + bw * 0.5) * width)))
    y2 = int(max(0, min(height - 1, (cy + bh * 0.5) * height)))
    return x1, y1, x2, y2


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    ious = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        preds = model(images)
        loss = face_detection_loss(preds, targets)
        decoded = decode_grid_predictions(preds)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        # 샘플별 IoU 계산 (얼굴이 있는 샘플 기준)
        for i in range(batch_size):
            if targets[i, 0].item() > 0.5:
                sample_iou = bbox_iou(decoded[i : i + 1], targets[i : i + 1]).item()
                ious.append(sample_iou)

    mean_loss = total_loss / max(total_samples, 1)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    iou_50 = float(np.mean([v >= 0.5 for v in ious])) if ious else 0.0
    iou_70 = float(np.mean([v >= 0.7 for v in ious])) if ious else 0.0
    return {
        "samples": total_samples,
        "val_loss": mean_loss,
        "val_iou": mean_iou,
        "iou_50": iou_50,
        "iou_70": iou_70,
    }


@torch.no_grad()
def visualize_predictions(model, loader, device, max_samples=50):
    model.eval()
    vis_items = []

    for images, targets in loader:
        preds = decode_grid_predictions(model(images.to(device))).cpu()
        for i in range(images.size(0)):
            vis_items.append((images[i], targets[i], preds[i]))
            if len(vis_items) >= max_samples:
                break
        if len(vis_items) >= max_samples:
            break

    print("초록: 정답(GT) | 빨강: 예측(Pred) | d: 다음 | a: 이전 | q: 종료")
    index = 0
    total = len(vis_items)

    try:
        while True:
            img_t, tgt, pred = vis_items[index]
            img = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            # 보기 편하게 2배(512x512)로 확대 표시
            img = cv2.resize(img, (INPUT_SIZE * 2, INPUT_SIZE * 2), interpolation=cv2.INTER_LINEAR)
            h, w = img.shape[:2]

            t_has, t_cx, t_cy, t_bw, t_bh = tgt.tolist()
            p_has, p_cx, p_cy, p_bw, p_bh = pred.tolist()

            if t_has > 0.5:
                gx1, gy1, gx2, gy2 = box_to_pixels(t_cx, t_cy, t_bw, t_bh, w, h)
                cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)

            px1, py1, px2, py2 = box_to_pixels(p_cx, p_cy, p_bw, p_bh, w, h)
            cv2.rectangle(img, (px1, py1), (px2, py2), (0, 0, 255), 2)

            sample_iou = bbox_iou(pred.unsqueeze(0), tgt.unsqueeze(0)).item()
            info = f"[{index + 1}/{total}] IoU={sample_iou:.3f} | score={p_has:.2f}"
            cv2.putText(img, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(img, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)

            cv2.imshow("Face Detector Validation Test", img)
            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d") and index < total - 1:
                index += 1
            elif key == ord("a") and index > 0:
                index -= 1
    finally:
        cv2.destroyAllWindows()


def main(weights_path=None, batch_size=32, no_gui=False, max_samples=50):
    weights_path = Path(weights_path) if weights_path is not None else latest_weights_path()
    if not weights_path.exists():
        raise FileNotFoundError(f"가중치 파일을 찾을 수 없습니다: {weights_path}")

    device = get_eval_device()
    print(f"평가 장치: {device} | 가중치: {weights_path}")

    val_loader, val_count = build_dataloader("val", batch_size=batch_size)
    model = create_face_detector().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))

    metrics = evaluate(model, val_loader, device)
    print(
        f"[WIDER_val {metrics['samples']}장 평가 결과]\n"
        f"  val_loss : {metrics['val_loss']:.4f}\n"
        f"  val_iou  : {metrics['val_iou']:.4f}\n"
        f"  IoU>=0.5 : {metrics['iou_50'] * 100:.1f}%\n"
        f"  IoU>=0.7 : {metrics['iou_70'] * 100:.1f}%"
    )

    if not no_gui:
        visualize_predictions(model, val_loader, device, max_samples=max_samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=None, help="평가할 가중치 경로 (미지정 시 최신 버전 자동 선택)")
    parser.add_argument("--batch-size", type=int, default=32, help="평가 배치 크기")
    parser.add_argument("--no-gui", action="store_true", help="창을 띄우지 않고 수치 평가만 실행")
    parser.add_argument("--max-samples", type=int, default=50, help="시각화할 최대 검증 이미지 수")
    args = parser.parse_args()
    main(
        weights_path=args.weights,
        batch_size=args.batch_size,
        no_gui=args.no_gui,
        max_samples=args.max_samples,
    )
