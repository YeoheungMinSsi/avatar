# 2026-12-12: 2단계 98점 얼굴 랜드마크 모델(`face_landmark` v1) 신규 구축

- **상태**: 데이터셋 준비·코드 작성 및 MPS 검증 완료 (학습 대기) — `train 74,950장 / val 2,500장`, 파라미터 `1,627,618`개 확인

## 1. 왜 바꾸는가 (Why)

1단계 얼굴 검출기(`face_detector_v5.pt`)가 웹캠 큰 얼굴 기준 `IoU >= 0.5 = 99.2%` 및 실시간 트래킹을 달성했다. 다음 목표인 **2D/3D 아바타 표정·시선 변환**을 위해 검출된 얼굴 영역에서 눈·눈썹·코·입·턱선·눈동자(시선) 총 **98개 점 좌표**를 예측하는 2단계 모델을 처음부터 구축한다.

## 2. 어디에 바꾸는가 (Where)

- `face_avatar/face_landmark/__init__.py` (신규)
- `face_avatar/face_landmark/model/__init__.py` (신규)
- `face_avatar/face_landmark/model/network.py` (신규 — `FaceLandmarkNet`, `INPUT_SIZE=112`, `NUM_LANDMARKS=98`)
- `face_avatar/face_landmark/model/losses.py` (신규 — `wing_loss`, `compute_nme`)
- `face_avatar/face_landmark/prepare_dataset.py` (신규 — WFLW `labels.csv` 파서, `WFLWDataset`, OpenCV 미리보기)
- `face_avatar/face_landmark/train.py` (신규 — MPS 가속 확인, `AdamW` + `CosineAnnealingLR`, 자동 버전 저장 `face_landmark_v1.pt`)

## 3. 무엇을 바꾸는가 (What)

- **데이터셋**: `/Users/jihong/Desktop/Data/Landmark`에 WFLW 98점 데이터셋(`112×112` 크롭 얼굴 + `labels.csv`) 배치
- **모델 구조 (`network.py`)**:
  - `112×112×3` 입력 → 4단계 Residual 백본(`112→56→28→14→7`) → 2단계 FPN(`7→14→28`) → `1×1 Conv`로 **98채널 `28×28` 히트맵** 출력
  - 각 채널 히트맵에 **Spatial Soft-Argmax(DSNT)**를 적용해 `(B, 98, 2)` 정규화 좌표(`0~1`)를 미분 가능하게 산출
- **손실 함수 및 평가 지표 (`losses.py`)**:
  - 손실: **Wing Loss** (`w=0.1, epsilon=0.02`) — 눈꺼풀·입술의 1~2px 미세 오차 집중 학습
  - 평가: **NME(%)** (68/98점 평균 오차 ÷ 양눈 바깥쪽 거리, WFLW 표준 인덱스 `60`↔`72`)
- **학습 (`train.py`)**:
  - MPS 가속 자동 확인, `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR`, `val_nme` 최저점 기준으로 `face_landmark_v1.pt` 자동 저장

## 4. 영향 및 리스크

- 기존 1단계 `face_detector/` 코드는 전혀 건드리지 않아 기존 기능에 영향이 없다.
- WFLW `train_data`는 이미 기하학적 증강이 적용된 확장 세트이므로, 로더에서는 색감 증강(`ColorJitter`)만 추가해 과도한 왜곡이나 98점 대칭 인덱스 오류를 방지한다.

## 5. 사용 개념 설명 (한글)

- **히트맵 + Spatial Soft-Argmax (DSNT)**: `Linear`로 196개 숫자를 한 번에 찍지 않고, 점 1개당 `28×28`짜리 확률 지도(히트맵)를 `Conv`로 98장 만든 뒤 각 지도의 **확률 가중 평균 위치**로 `(x, y)` 좌표를 꺼내는 방식이다. 공간 위치 정보를 유지하면서도 소수점 단위까지 미분 가능하게 학습할 수 있어 정밀도가 높고 웹캠 떨림이 적다.
- **Wing Loss**: 일반 `MSE`는 오차가 작아질수록 기울기가 거의 0이 되어 눈꺼풀·입술 끝이 뭉개지지만, Wing Loss는 작은 오차 구간에서 로그(`ln`) 곡선을 써 기울기를 크게 유지하므로 미세한 표정 변화까지 정확히 맞춘다.
- **NME (Normalized Mean Error, %)**: 98개 점의 평균 픽셀 오차를 **양눈 바깥쪽 사이 거리(Inter-ocular Distance)**로 나눈 백분율이다. 얼굴 크기가 달라도 공정하게 정확도를 비교할 수 있으며, 보통 `5%` 이하를 실전 수준으로 본다.
