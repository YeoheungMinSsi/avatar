# 2026-12-14 캐릭터 랜드마크 98점

## 목적과 변경

눈을 감거나 입을 벌릴 때 눈꺼풀과 입술 주변을 세분화하기 위해 캐릭터 모델을 58점에서 98점으로 확장했다. 사람 WFLW 모델과 캐릭터 모델은 점 순서와 가중치를 따로 사용한다.

- `character_landmark/__init__.py`, `dense.py`, `dense98.py`에 기존 28·58점과의 대응, 좌우 반전 순서, 98점 라벨 생성을 정의했다. 턱 25, 눈썹 14, 눈 윤곽 24, 홍채 10, 코 5, 입 20점이다.
- `prepare_dataset.py`는 58점에서 40점을 추가한다. 턱·눈썹·눈·홍채·입 안쪽은 주변 명암 경계를 탐색하고, 코 주변은 기하학적으로 추정한다. 기존 캐시 업그레이드 전후에 분할, 파일명과 기존 좌표가 동일한지 확인했다.
- `model.py`, `train.py`에서 이전 모델의 공통 출력 채널을 복사하고 새 채널은 주변 가중치로 초기화한다. 손실은 98점 Wing Loss 0.65, 공통 58점 Wing Loss 0.35, 히트맵 손실 0.05를 합산한다.
- `detect_image.py`는 각도에 따라 코 5점의 표시를 제어하고 감긴 눈의 홍채와 다문 입 안쪽의 표시를 끈다. 원본에서 입 바깥을 보정하면 안쪽에도 보정량을 반영한다. 치열은 계속 별도 처리한다.
- `test_model.py`는 공통 28·58점과 추가 40점을 구분한다. `test_pipeline.py`에는 좌표 보존, 반전, 이전 가중치 로딩, 비활성 표시와 CPU 학습 검사를 추가했다.

## 재현

가상환경을 활성화하고 `face/avatar`에서 실행한다. 기존 58점 캐시와 v2가 있는 경우다. 처음 설치할 때는 [README](../../README.md)에 따라 데이터를 준비하고 `--upgrade`와 `--init-weights`를 생략한다.

```bash
python -m character_landmark.prepare_dataset --upgrade
python -m character_landmark.train --epochs 15 --init-weights pt/character_landmark/character_landmark_v2.pt
python -m character_landmark.test_model --no-gui --weights pt/character_landmark/character_landmark_v2.pt
python -m character_landmark.test_model --no-gui
python -m unittest character_landmark.test_pipeline
```

재학습 시 다음 버전 번호가 부여된다. 이번 결과는 `pt/character_landmark/character_landmark_v3.pt`, 에포크별 내역은 `results/character_landmark/training/character_landmark_v3/history.csv`에 있다. 두 평가 보고서는 `results/character_landmark/v2_compare98.json`과 `v3_compare98.json`으로 저장했다. 로컬 가중치와 평가 파일은 Git에서 제외한다.

## 결과와 한계

Windows x64, RTX 4070 Ti SUPER, CUDA AMP, 배치 96, 초기 학습률 0.0001, 시드 42로 학습했다. 16,703장을 학습 13,362장, 검증 1,670장, 테스트 1,671장으로 유지했다. 15번째 에포크에서 검증 98점 NME 2.042%로 최저였다.

| 테스트 NME | v2 | v3 |
| --- | ---: | ---: |
| 공통 원본 28점 | 1.961% | 1.946% |
| 공통 58점 | 2.139% | 2.112% |
| 새 40점 | — | 1.941% |
| 전체 98점 | — | 2.042% |

잘린 64×64 얼굴을 사용했고, 오차는 양쪽 눈 바깥점 간 거리로 정규화했다. 원본 28점도 자동 라벨이다. 작은 코와 홍채, 감긴 눈, 입술 안쪽은 사람이 직접 표시한 정답으로 추가 검증할 필요가 있다. macOS/MPS에서는 실행하지 않았다.
