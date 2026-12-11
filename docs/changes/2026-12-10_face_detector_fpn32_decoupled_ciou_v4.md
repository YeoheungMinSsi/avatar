# 2026-12-10: FaceDetector 32×32 FPN + Decoupled Head + CIoU·sqrt(wh) 손실 적용 (v4)

- **상태**: 코드 적용 및 MPS 검증 완료 (재학습 대기)

## 1. 왜 바꾸는가 (Why)

v3([face_detector_v3.pt](file:///Users/jihong/Desktop/Project/cv/face_detector/face_detector_v3.pt))의 `WIDER_val` 1,079장 평가 결과:
- 전체 평균: `val_iou = 0.6982`, `IoU >= 0.5 = 84.7%`, `IoU >= 0.7 = 65.2%`
- 크기 구간별 분석:
  - 작은 얼굴(`< 0.12`, 378장): **`iou = 0.565`**, 예측 크기/정답 비율 **`1.14배`** (과대 예측)
  - 중간 얼굴(`0.12~0.30`, 465장): `iou = 0.747`, 비율 `1.06 / 1.04배`
  - 큰 얼굴(`> 0.30`, 236장): `iou = 0.815`, 비율 `1.00 / 1.00배`

얼굴 중심 위치(`center_dist = 0.0294`)는 잘 찾지만, **작은~중간 얼굴의 크기(박스 경계)를 실제보다 크게 부풀려 예측**하는 문제가 확인되었다. 원인은 세 가지다.

1. **`16×16` 격자 해상도 한계**: 칸당 `16px`이라 작은 얼굴(`30px` 부근)의 이마·턱 경계 디테일이 뭉개진다.
2. **단일 헤드 결합**: 얼굴 존재 여부(`obj`)와 경계선/크기(`dx, dy, w, h`)를 하나의 `1×1 Conv`에서 동시에 예측해 특징 간 간섭이 생긴다.
3. **선형 크기 오차 편향**: `L1(w, h)`가 큰 얼굴과 작은 얼굴의 절대 오차를 동일하게 취급해 작은 얼굴 크기 오차의 상대적 페널티가 약하고, `GIoU`는 가로·세로 비율 일치도를 직접 반영하지 못한다.

## 2. 어디에 바꾸는가 (Where)

1. `face_detector/model/network.py` — `GRID_SIZE`, `FaceDetector` (`fuse16`, `fuse32`, `cls_head`, `box_head`)
2. `face_detector/model/losses.py` — `_ciou`, `face_detection_loss` (`sqrt(w, h)` L1 + `1 - CIoU`)

## 3. 무엇을 바꾸는가 (What)

### 3-1. `face_detector/model/network.py` (`32×32` FPN + Decoupled Head)
- **변경 전**:
  - `GRID_SIZE = 16`
  - `f5(8×8)` 업샘플 + `f4(16×16)` 결합 → 단일 `fuse` → `Conv2d(192, 5, 1)` 출력 `(B, 5, 16, 16)`
- **변경 후**:
  - `GRID_SIZE = 32` (칸당 `8px`)
  - 2단계 FPN 결합: `f5(8×8) → p16(16×16, f4 결합) → p32(32×32, f3 결합)`으로 작은 얼굴의 고해상도 경계 특징과 전역 문맥을 동시에 보존
  - **Decoupled Head**: `cls_head`(`3×3 Conv + BN + ReLU + Dropout2d + 1×1 Conv → 1ch`, bias `-4.5`)와 `box_head`(`3×3 Conv + BN + ReLU + Dropout2d + 1×1 Conv → 4ch + sigmoid`)로 분리, 출력 `(B, 5, 32, 32)`

### 3-2. `face_detector/model/losses.py` (`CIoU` + `sqrt(w, h)` L1)
- **변경 전**:
  - `l1_loss(pred_boxes, true_boxes) + (1 - _giou(pred_boxes, true_boxes))`
- **변경 후**:
  - 중심 오차: `l1_loss(pred_xy, true_xy)`
  - 크기 오차: `l1_loss(sqrt(pred_wh), sqrt(true_wh))` — 작은 얼굴 크기 오차에 더 강한 기울기 부여
  - 겹침/비율 오차: `1 - _ciou(pred_boxes, true_boxes)` — IoU + 중심 거리 + 가로·세로 종횡비 페널티 동시 최적화

## 4. 영향 및 리스크

- 헤드 구조와 출력 격자(`16×16 → 32×32`)가 변경되므로 기존 `face_detector_v3.pt` 가중치는 호환되지 않으며 새로 학습(`face_detector_v4.pt` 자동 생성)해야 한다.
- `decode_grid_predictions()`, `train.py`, `test_model.py`는 격자 크기를 텐서 shape에서 동적으로 읽으므로 별도 수정 없이 그대로 동작한다.
- 출력 격자가 4배(`256 → 1024`칸) 커지고 Decoupled Head가 추가되어 1 epoch당 학습 시간과 메모리가 v3 대비 약 1.3~1.5배 증가한다.
