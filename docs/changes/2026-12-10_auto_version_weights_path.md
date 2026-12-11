# 2026-12-10: 학습 가중치 파일명 자동 버전 생성 및 최신 가중치 자동 선택

- **상태**: 코드 적용 및 검증 완료

## 1. 왜 바꾸는가 (Why)

기존에는 `train.py` 실행 시 `--out face_detector/face_detector_v3.pt`처럼 매번 파일명을 수동으로 지정해야 했고, 생략하면 고정된 `face_detector.pt`를 덮어써 이전 실험 가중치가 사라지는 불편함이 있었다.

## 2. 어디에 바꾸는가 (Where)

1. `face_detector/train.py` — `next_weights_path()`, `latest_weights_path()`, `main()`, CLI `--out` 기본값
2. `face_detector/test_model.py` — `main()`, CLI `--weights` 기본값

## 3. 무엇을 바꾸는가 (What)

- **`face_detector/train.py`**:
  - `next_weights_path(weights_dir)` 추가: `face_detector_v<N>.pt` 패턴 중 가장 큰 번호를 찾아 `N + 1` 경로를 자동 생성 (예: `v2` 존재 시 `face_detector_v3.pt` 자동 반환)
  - `--out` 기본값을 `None`으로 변경해, 옵션을 생략하면 자동으로 다음 버전 파일명에 저장 (직접 `--out` 지정 시 해당 경로 우선 사용)
- **`face_detector/test_model.py`**:
  - `latest_weights_path(weights_dir)` 연동: `--weights`를 생략하면 가장 최신 버전의 `face_detector_v<N>.pt`를 자동으로 불러와 평가 (직접 `--weights` 지정 시 해당 경로 우선 사용)

## 4. 영향 및 리스크

- `python -m face_detector.train`만 실행해도 기존 가중치를 덮어쓰지 않고 `v3`, `v4`… 순으로 누적 저장된다.
- 주의: 아직 v3를 학습하기 전에 `python -m face_detector.test_model`을 `--weights` 없이 실행하면 기존 `face_detector_v2.pt`가 최신으로 잡혀 v3 모델 구조와 크기 불일치 에러가 발생할 수 있으므로, v3 학습 완료 후 실행해야 한다.
