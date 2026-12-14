# 2026-12-14 5단계 · 눈꺼풀과 입술의 이동량 학습

## 목적과 변경

같은 눈 감김이나 발화 값에도 그림마다 달라지는 윤곽을 반영한다. `character_expression/model.py`의 `Contours`는 원래 위아래 선과 기존 방식으로 움직인 위아래 선을 각각 가로 17곳에서 읽는다. 여기에 부위별 제어값 8개와 눈 여부를 더해 입력 77개를 구성한다. 25,666개 파라미터로 두 선의 이동량 34개를 계산한다. `geometry.py`의 눈꺼풀 기준 계산을 `avatar_live/blendshape.py`에서도 공유한다.

`train.py`는 학습과 검증의 디자인이 겹치면 중단한다. 점 좌표는 장치에 두고 마스크는 메모리 매핑으로 배치만 읽는다. 검증 오차가 작은 에포크를 `pt/character_expression/`에 저장한다. 기존 파일 번호를 유지하며 다음 학습은 새 번호를 사용한다.

## 재현과 결과

[4단계](2026-12-14_expression_pairs.md)의 데이터로 `face/avatar`에서 실행한다. GPU가 없으면 학습 명령에 `--allow-cpu`를 붙인다.

```bash
python -m character_expression.train --task mlp
python -m character_expression.test_model --split valid
python -m character_expression.test_model
python -m avatar_live --expression-mode mlp
```

Windows x64, RTX 4070 Ti SUPER, PyTorch 2.11.0+cu128, CUDA AMP, 배치 96, 시드 42로 32에포크 학습했다. `mlp_v1.pt`는 31에포크에서 검증 MAE 0.0521%를 기록했다. `test_model.py`에서 분할을 다시 확인한 뒤 테스트 디자인 20개의 활성 눈 640개와 입 380개를 평가했다. 각 점의 세로 위치 오차를 부위 폭으로 나눈 절댓값의 평균이다.

| 합성 테스트 | 눈 | 입 | 두 부위 평균 |
| --- | ---: | ---: | ---: |
| 기준 곡선 | 1.3439% | 1.5373% | 1.4406% |
| MLP | 0.0686% | 0.0278% | 0.0482% |

## 한계와 후속 작업

기준 입력과 목표는 같은 디자인 변수를 공유하는 합성 데이터다. 실제 랜드마크 추정 오차나 가림은 반영되지 않았다. 실시간 경로는 과한 변형을 줄이려고 이동량을 부위 폭의 6%로 제한하고 양 끝점을 고정한다. 위 표는 제한을 추가하기 전 모델 출력이다. 실시간 웹캠과 macOS는 미확인이다.
