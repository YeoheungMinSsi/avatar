# 2026-12-10: FaceDetector 공간 위치 보존 헤드 및 L1 + GIoU 손실 적용

- **상태**: 코드 적용 완료 (재학습 대기)

## 1. 왜 바꾸는가 (Why)

기존 [face_detector.pt](file:///Users/jihong/Desktop/Project/cv/face_detector/face_detector.pt)를 `WIDER_val` 1,079장에 평가한 결과:
- `val_loss`: `0.0350`
- `val_iou`: `0.1760`
- `IoU >= 0.5`: `12.3%`
- `IoU >= 0.7`: `3.0%`

시각화(`test_model.py`)에서도 예측 박스가 정답 얼굴 위치에서 크게 벗어나 중앙 부근에 치우치는 현상이 확인되었다. 근본 원인은 두 가지다.

1. **공간 위치 정보 손실**: 백본 출력(`8×8`)을 `AdaptiveAvgPool2d(1)`로 `1×1` 평균 하나로 뭉개면서, 얼굴이 화면의 어느 `(x, y)` 위치에 있는지에 대한 공간 정보가 사라진다.
2. **좌표 회귀 기울기 약화 및 IoU 미반영**: `smooth_l1_loss(beta=1.0)`는 `0~1` 정규화 좌표 구간에서 `0.5 × error²`로 동작해 오차가 작아질수록 기울기가 급격히 약해지며, 두 박스의 실제 겹침 비율(IoU)을 직접 최적화하지 못한다.

## 2. 어디에 바꾸는가 (Where)

1. `face_detector/model/network.py` — `FaceDetector.head`
2. `face_detector/model/losses.py` — `face_detection_loss` (및 GIoU 계산 헬퍼)

## 3. 무엇을 바꾸는가 (What)

### 3-1. `face_detector/model/network.py` (`FaceDetector.head`)
- **변경 전**:
  - `AdaptiveAvgPool2d(1)` → `Flatten()` (`256`) → `Linear(256, 128)` → `ReLU` → `Dropout` → `Linear(128, 5)` → `Sigmoid`
- **변경 후**:
  - `Conv2d(256, 32, kernel_size=1, bias=False)` → `BatchNorm2d(32)` → `ReLU` → `Flatten()` (`32 × 8 × 8 = 2048`) → `Linear(2048, 128)` → `ReLU` → `Dropout` → `Linear(128, 5)` → `Sigmoid`
- **효과**: `8×8` 공간 격자를 유지한 채 `Linear` 층으로 넘겨 각 위치 `(x, y)`별 가중치를 학습할 수 있게 한다.

### 3-2. `face_detector/model/losses.py` (`face_detection_loss`)
- **변경 전**:
  - `cls_loss (BCE) + box_weight * smooth_l1_loss(pred_box, true_box)`
- **변경 후**:
  - `cls_loss (BCE) + box_weight * (L1_loss(pred_box, true_box) + (1 - GIoU(pred_box, true_box)))`
  - (얼굴이 있는 샘플 `true_has_face == 1`에만 박스 손실 적용)
- **효과**:
  - `L1_loss`: 작은 오차 구간에서도 일정한 기울기로 정답 좌표까지 수렴 유도
  - `1 - GIoU`: 박스가 전혀 겹치지 않아도 가까워지게 당기고, 겹친 뒤에는 IoU 자체를 직접 최대화

## 4. 영향 및 리스크

- `FaceDetector.head`의 입력 차원이 `256 → 2048`로 바뀌므로 기존 `face_detector/face_detector.pt`는 로드할 수 없으며 **새로 학습해야 한다**.
- `Flatten` 기반 헤드는 입력 해상도 `256×256` (`backbone` 출력 `8×8`)에 고정되므로, 추후 입력 크기를 바꾸려면 헤드 입력 차원도 함께 맞춰야 한다.
