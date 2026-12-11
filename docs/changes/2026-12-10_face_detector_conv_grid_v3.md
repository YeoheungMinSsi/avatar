# 2026-12-10: FaceDetector Conv 격자 검출기(v3) 전환 및 Letterbox·랜덤 증강 보강

- **상태**: 코드 적용 및 MPS 검증 완료 (재학습 대기)

## 1. 왜 바꾸는가 (Why)

v2([face_detector_v2.pt](file:///Users/jihong/Desktop/Project/cv/face_detector/face_detector_v2.pt))를 `WIDER_val` 1,079장에 평가한 결과:
- `val_loss`: `3.1679`
- `val_iou`: `0.4723`
- `IoU >= 0.5`: `54.0%`
- `IoU >= 0.7`: `25.7%`

v1(`val_iou: 0.1760`) 대비 크게 개선됐지만 아직 약 46%의 검증 이미지에서 `IoU < 0.5`로 얼굴 위치를 크게 놓치는 문제가 남아 있다. 원인은 세 가지다.

1. **`Flatten + Linear` 직접 회귀의 위치 일반화 한계**: `Linear` 층은 화면의 위치마다 서로 다른 가중치를 따로 학습해야 하므로, 학습 데이터에서 드문 위치·크기의 얼굴이 나오면 정확도가 떨어진다.
2. **배경(얼굴 없음) 학습 부족**: WIDER FACE 1인 필터링 데이터에 얼굴 없는 이미지가 4장뿐이어서, 단일 출력 `(5,)` 구조에서는 얼굴이 없는 영역을 구분하는 학습이 거의 이루어지지 않는다.
3. **비율 왜곡 및 위치/크기 증강 부족**: 강제 정사각형 리사이즈로 얼굴 비율이 왜곡되고, 랜덤 크롭·이동·스케일 증강이 없어 다양한 위치/크기에 대한 일반화가 약하다.

## 2. 어디에 바꾸는가 (Where)

1. `face_detector/model/network.py` — `FaceDetector`, `decode_grid_predictions`, `GRID_SIZE`
2. `face_detector/model/losses.py` — `face_detection_loss` (Focal Loss + L1 + GIoU)
3. `face_detector/model/__init__.py` — `GRID_SIZE`, `decode_grid_predictions` export 추가
4. `face_detector/prepare_dataset.py` — `WiderSingleFaceDataset` (Letterbox 리사이즈, 랜덤 크롭·스케일·위치 증강)
5. `face_detector/train.py` — `run_epoch`에서 `decode_grid_predictions`를 통해 `bbox_iou` 계산
6. `face_detector/test_model.py` — `evaluate`, `visualize_predictions`에서 `decode_grid_predictions` 적용

## 3. 무엇을 바꾸는가 (What)

### 3-1. `face_detector/model/network.py` (Fully Convolutional `16×16` 격자 검출기)
- **변경 전**:
  - 단일 Conv 블록 5단계 → `Conv2d(256→32, 1×1)` → `Flatten(2048)` → `Linear(2048→128→5)` → 출력 `(B, 5)`
- **변경 후**:
  - 2-Conv 블록 5단계(`256→128→64→32→16→8`)로 특징 추출력 및 수용 영역(receptive field) 확대
  - `8×8` 전역 특징을 `2배 업샘플링`해 `16×16` 특징과 결합(`FPN-lite`) → `Conv2d(192, 5, kernel_size=1)`로 출력 `(B, 5, 16, 16)`
  - 각 격자 칸 `(gx, gy)`마다 `[obj_logit, dx, dy, w, h]` 예측 (초기 `obj` bias `-4.5` 설정)
  - `decode_grid_predictions(grid_pred)` 헬퍼 추가: 256칸 중 `sigmoid(obj_logit)`이 가장 높은 칸을 골라 `(B, 5)` (`[score, cx, cy, w, h]`)로 복원

### 3-2. `face_detector/model/losses.py` (격자 Focal Loss + 양성 칸 L1/GIoU)
- **변경 전**:
  - 이미지당 단일 `(B, 5)` 출력에 `BCE + box_weight * (L1 + (1 - GIoU))`
- **변경 후**:
  - 정답 `(B, 5)`에서 얼굴 중심이 속한 격자 칸 `(gx, gy)`을 양성(`1`), 나머지 255칸을 배경(`0`)으로 매핑
  - **존재 여부 손실**: 전체 `16×16` 격자에 Binary Focal Loss (`alpha=0.75/0.25, gamma=2.0`) 적용 → 얼굴 없는 255칸을 매 이미지마다 배경으로 자동 학습
  - **박스 손실**: 얼굴 중심 칸에서 복원된 `(cx, cy, w, h)`에 `L1 + (1 - GIoU)` 적용

### 3-3. `face_detector/prepare_dataset.py` (비율 유지 Letterbox + 랜덤 크롭/스케일)
- **변경 전**:
  - 비율 무시 정사각형 리사이즈(`256×256`) + 좌우 반전 + 밝기/대비 증강
- **변경 후**:
  - **Letterbox 리사이즈**: 종횡비를 유지한 채 리사이즈 후 회색(`114`) 패딩으로 `256×256` 맞춤 (검증은 중앙 패딩 고정)
  - **학습 증강 추가**: 얼굴을 포함하는 랜덤 크롭(50% 확률) + 랜덤 축소(0.6~1.0배, 30% 확률) 및 패딩 위치 무작위화 + 좌우 반전 + 색감 증강

### 3-4. `face_detector/train.py`, `face_detector/test_model.py`
- 모델 출력 `(B, 5, 16, 16)`을 손실 함수에 그대로 전달하고, IoU 계산 및 박스 시각화에는 `decode_grid_predictions()` 결과 `(B, 5)`를 사용하도록 연결

## 4. 영향 및 리스크

- 모델 구조와 출력 텐서 모양이 `(B, 5) → (B, 5, 16, 16)`으로 완전히 바뀌므로 기존 `face_detector.pt`, `face_detector_v2.pt` 가중치는 호환되지 않으며 **새로 학습해야 한다**.
- 2-Conv 백본 + FPN-lite 결합으로 파라미터 수와 1 epoch 학습 시간이 v2 대비 다소 증가한다(맥북 에어 MPS 기준 배치 크기 32 유지, 발열 시 `--batch-size 16` 조절 가능).
- 검증(`val`)에도 Letterbox 패딩이 적용되므로, 추후 웹캠 추론 스크립트(`detect_webcam.py`) 작성 시 동일한 Letterbox 전처리 및 좌표 역변환을 사용해야 한다.
