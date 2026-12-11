# 2026-12-11: FaceDetector v5 — 2D 가우시안 히트맵·3×3 박스 학습, Residual 백본·CosineLR, 데이터 확장·증강 적용

- **상태**: 코드 적용 및 MPS 검증 완료 (재학습 대기) — 학습 샘플 `4,468장 → 12,696장`(다인 고립 크롭 `+8,228장`), 파라미터 `3,233,349`개 확인

## 1. 왜 바꾸는가 (Why)

v4([face_detector_v4.pt](file:///Users/jihong/Desktop/Project/cv/face_detector/face_detector_v4.pt))의 `WIDER_val` 1,079장 평가 결과:
- 전체 평균: `val_loss = 1.8327`, `val_iou = 0.6653`, `IoU >= 0.5 = 81.2%`, `IoU >= 0.7 = 60.8%`
- 크기 구간별 분석:
  - 작은 얼굴(`< 0.12`): `iou = 0.548`, `w/h ratio = 1.03 / 1.05`, `c_dist = 0.060`
  - 중간 얼굴(`0.12~0.30`): `iou = 0.708`, `w/h ratio = 0.99 / 1.01`, `c_dist = 0.031`
  - 큰 얼굴(`> 0.30`): `iou = 0.769`, `w/h ratio = 0.97 / 0.98`, `c_dist = 0.033`
- 실패(`IoU < 0.5`, 203장) 분해:
  - 완전히 엉뚱한 격자 칸 선택(`fail_far_center`): **96장**
  - 위치는 맞으나 크기/경계 오차(`fail_size_only`): **107장**

크기 비율은 v3 대비 크게 교정되었으나, `32×32`(1,024칸) 격자에서 **단일 칸 Hard Label + 단일 칸 박스 학습**을 사용해 중심 인접 칸 충돌과 1칸 오차 시 크기 미학습 문제가 발생했고, 학습 데이터(4,468장)와 학습 스케줄(30 epoch)의 한계도 확인되었다.

## 2. 어디에 바꾸는가 (Where)

1. `face_detector/model/network.py` — `_ResidualStage`, `FaceDetector.forward` (`dx, dy` 범위 `[-1, 2]`), `decode_grid_predictions`
2. `face_detector/model/losses.py` — `face_detection_loss` (2D 가우시안 Penalty-Reduced Focal Loss + 중심 주변 3×3 칸 박스 공동 학습)
3. `face_detector/prepare_dataset.py` — `parse_wider_single_face` (다인 이미지에서 고립된 1인 얼굴 안전 크롭 마이닝), `WiderSingleFaceDataset` (배경 음성 샘플 12% 합성, ±15° 타원 회전 증강)
4. `face_detector/train.py` — `AdamW(weight_decay=1e-4)`, `CosineAnnealingLR`, CLI 기본값 통일(`epochs=60, patience=15`), `val_iou` 기준 최고 가중치 저장

## 3. 무엇을 바꾸는가 (What)

### 3-1. 2D 가우시안 히트맵 + 3×3 박스 공동 학습 (`network.py`, `losses.py`)
- **변경 전**:
  - `32×32` 격자 중 중심 1칸만 `1.0`, 인접 8px 칸은 모두 `0.0` (Hard Binary Focal Loss)
  - 박스 손실도 중심 1칸에만 적용 (`dx, dy = sigmoid ∈ (0, 1)`)
- **변경 후**:
  - 중심 `(gx, gy)` 주변에 얼굴 크기 비례 `sigma ∈ [0.8, 2.5]`의 **2D 가우시안 히트맵** 생성 + CenterNet Penalty-Reduced Focal Loss(`(1 - y)^4`) 적용
  - `dx, dy` 출력을 `3 * sigmoid - 1` (`[-1, 2]`)으로 확장해 **중심 주변 3×3 칸(얼굴 내부)** 모두가 정확한 얼굴 중심·크기를 공동 학습할 수 있도록 변경(가우시안 가중 평균)

### 3-2. Residual 백본 + AdamW + CosineAnnealingLR (`network.py`, `train.py`)
- **변경 전**:
  - 단순 2-Conv 스테이지(`_conv_stage`), `Adam(weight_decay=0.0)`, `ReduceLROnPlateau`, CLI 기본 `epochs=30, patience=8`, `val_loss` 기준 체크포인트 저장
- **변경 후**:
  - 5개 백본 스테이지 모두에 `1×1 Conv` 스킵 연결(`_ResidualStage`) 추가
  - `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=epochs, eta_min=1e-5)`
  - `main()`과 CLI 기본값을 `epochs=60, patience=15`로 통일하고, 실제 목표 지표인 **`val_iou` 최고점** 기준으로 가중치 저장

### 3-3. 학습 데이터 확장 및 웹캠 실전 증강 (`prepare_dataset.py`)
- **변경 전**:
  - `WIDER_train` 중 `num_faces == 1`인 4,468장만 사용, 회전 증강 없음, 얼굴 없는 배경 샘플 4장뿐
- **변경 후** (`train` 전용, `val` 1,079장은 공정 비교를 위해 기존과 동일 유지):
  - **다인 이미지 고립 1인 크롭 마이닝**: `2~6`명 이미지에서 다른 모든 얼굴 박스와 겹치지 않는 안전 영역(`safe_crop`)이 충분한 얼굴을 추가 추출해 학습 데이터 대폭 확장
  - **±15° 랜덤 회전 증강**: 50% 확률로 회전 + 타원 공식 기반 박스 크기 보정(박스 인위적 팽창 방지)
  - **배경 음성 샘플(`has_face=0`) 합성**: 12% 확률로 얼굴과 겹치지 않는 배경 영역을 크롭해 "얼굴 없음" 학습 보강

## 4. 영향 및 리스크

- 백본 스킵 연결 추가 및 `dx, dy` 디코딩 범위 변경(`(0,1) → [-1,2]`)으로 기존 `face_detector_v4.pt` 가중치와 호환되지 않으며 새로 학습(`face_detector_v5.pt` 자동 저장)해야 한다.
- 학습 데이터 증가 + `60 epochs`로 총 학습 시간이 v4 대비 늘어날 수 있다(맥북 에어 발열 시 `--batch-size 16` 또는 `--epochs 45`로 조절 가능).
- 검증셋(`WIDER_val` 1,079장)은 기존과 완전히 동일하므로 v1~v5 성능을 공정하게 비교할 수 있다.
