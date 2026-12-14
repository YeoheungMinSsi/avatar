import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .model import INPUT_SIZE, create_face_detector
from .train import latest_weights_path

PAD_COLOR = 114


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess_frame(frame_bgr, input_size=INPUT_SIZE):
    """웹캠 BGR 프레임을 종횡비 유지 Letterbox로 전처리하고 역변환 메타정보를 반환한다."""
    orig_h, orig_w = frame_bgr.shape[:2]
    scale = input_size / float(max(orig_w, orig_h))
    new_w = max(1, min(input_size, int(round(orig_w * scale))))
    new_h = max(1, min(input_size, int(round(orig_h * scale))))

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2
    canvas = np.full((input_size, input_size, 3), PAD_COLOR, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    tensor = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    meta = (new_w / float(orig_w), new_h / float(orig_h), pad_x, pad_y, orig_w, orig_h)
    return tensor, meta


@torch.no_grad()
def decode_weighted_box(grid_pred):
    """최고 점수 칸 주변 3x3의 점수 가중 평균으로 (score, cx, cy, bw, bh)를 안정적으로 복원한다."""
    _, _, grid_h, grid_w = grid_pred.shape
    probs = torch.sigmoid(grid_pred[0, 0])  # (G, G)

    flat_idx = int(probs.flatten().argmax().item())
    gy, gx = flat_idx // grid_w, flat_idx % grid_w
    peak_score = float(probs[gy, gx].item())

    y0, y1 = max(0, gy - 1), min(grid_h, gy + 2)
    x0, x1 = max(0, gx - 1), min(grid_w, gx + 2)

    patch_p = probs[y0:y1, x0:x1]
    weights = torch.where(patch_p >= peak_score * 0.5, patch_p, torch.zeros_like(patch_p))
    w_sum = weights.sum().clamp(min=1e-6)

    ys = torch.arange(y0, y1, device=grid_pred.device, dtype=grid_pred.dtype).unsqueeze(1)
    xs = torch.arange(x0, x1, device=grid_pred.device, dtype=grid_pred.dtype).unsqueeze(0)

    patch_cx = ((xs + grid_pred[0, 1, y0:y1, x0:x1]) / float(grid_w)).clamp(0.0, 1.0)
    patch_cy = ((ys + grid_pred[0, 2, y0:y1, x0:x1]) / float(grid_h)).clamp(0.0, 1.0)
    patch_bw = grid_pred[0, 3, y0:y1, x0:x1]
    patch_bh = grid_pred[0, 4, y0:y1, x0:x1]

    cx = float((patch_cx * weights).sum().item() / w_sum.item())
    cy = float((patch_cy * weights).sum().item() / w_sum.item())
    bw = float((patch_bw * weights).sum().item() / w_sum.item())
    bh = float((patch_bh * weights).sum().item() / w_sum.item())
    return peak_score, np.array([cx, cy, bw, bh], dtype=np.float32)


def box_to_frame_pixels(box, meta, input_size=INPUT_SIZE):
    """정규화 [cx, cy, bw, bh]를 Letterbox 역변환해 원본 프레임 픽셀 좌표 (x1, y1, x2, y2)로 바꾼다."""
    cx, cy, bw, bh = box
    sx, sy, pad_x, pad_y, orig_w, orig_h = meta

    x1 = ((cx - bw * 0.5) * input_size - pad_x) / sx
    y1 = ((cy - bh * 0.5) * input_size - pad_y) / sy
    x2 = ((cx + bw * 0.5) * input_size - pad_x) / sx
    y2 = ((cy + bh * 0.5) * input_size - pad_y) / sy

    x1 = int(max(0, min(orig_w - 1, round(x1))))
    y1 = int(max(0, min(orig_h - 1, round(y1))))
    x2 = int(max(0, min(orig_w - 1, round(x2))))
    y2 = int(max(0, min(orig_h - 1, round(y2))))
    return x1, y1, x2, y2


def main(weights_path=None, camera_index=0, threshold=0.45, smooth=0.6, flip=True):
    weights_path = Path(weights_path) if weights_path is not None else latest_weights_path()
    if not weights_path.exists():
        raise FileNotFoundError(f"가중치 파일을 찾을 수 없습니다: {weights_path}")

    device = get_device()
    print(f"추론 장치: {device} | 가중치: {weights_path}")
    print("조작 -> + / - : 임계값 조절 | q : 종료")

    model = create_face_detector().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("카메라를 열 수 없습니다. 연결과 운영체제의 카메라 권한을 확인하세요.")

    smooth_box = None
    prev_t = time.time()
    fps = 0.0

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("카메라 프레임을 읽지 못했습니다.")
                break

            if flip:
                frame = cv2.flip(frame, 1)

            tensor, meta = preprocess_frame(frame)
            with torch.no_grad():
                grid_pred = model(tensor.to(device))
            score, box = decode_weighted_box(grid_pred)

            if score >= threshold:
                if smooth_box is None or smooth <= 0.0:
                    smooth_box = box
                else:
                    smooth_box = smooth * box + (1.0 - smooth) * smooth_box

                x1, y1, x2, y2 = box_to_frame_pixels(smooth_box, meta)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"face {score:.2f}",
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
            else:
                smooth_box = None

            now = time.time()
            dt = now - prev_t
            prev_t = now
            fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6))

            hud = f"score: {score:.2f} | thr: {threshold:.2f} (+/-) | {fps:.1f} fps | {device}"
            cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
            cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            cv2.imshow("Face Detection (Webcam)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("+"), ord("=")):
                threshold = min(0.95, round(threshold + 0.05, 2))
            elif key == ord("-"):
                threshold = max(0.05, round(threshold - 0.05, 2))
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=None, help="가중치 경로 (미지정 시 최신 버전 자동 선택)")
    parser.add_argument("--camera", type=int, default=0, help="카메라 인덱스 (기본: 0)")
    parser.add_argument("--threshold", type=float, default=0.45, help="얼굴 표시 최소 점수 (기본: 0.45)")
    parser.add_argument("--smooth", type=float, default=0.6, help="EMA 스무딩 계수 0~1 (클수록 빠른 반응, 0=끔)")
    parser.add_argument("--no-flip", action="store_true", help="거울 좌우 반전 끄기")
    args = parser.parse_args()
    main(
        weights_path=args.weights,
        camera_index=args.camera,
        threshold=args.threshold,
        smooth=args.smooth,
        flip=not args.no_flip,
    )
