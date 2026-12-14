# 2026-12-14 4단계 · 동일 디자인의 눈·입 표정 쌍

## 목적과 변경

기존 64×64 캐릭터 이미지 캐시에는 동일 인물의 표정을 시간 순서로 추적한 정답이 없다. `character_expression/prepare_dataset.py`로 눈의 종횡비·기울기·홍채·입 곡률·선 굵기·치열이 다른 디자인 200개를 직접 생성했다. 정해진 표정 14가지와 혼합 표정 10가지를 각각 적용한다. 모든 표정에서 디자인은 고정된다. 무채색과 일반 치아, 한쪽·양쪽 덧니, 상어 이빨, 치아 없는 상태를 포함한다.

`geometry.py`가 좌표와 제어값을 공통 형식으로 변환한다. `__init__.py`에 경로와 버전 규칙을 두고 `.gitignore`에 결과 폴더를 추가했다. 각 분할의 `neutral.npy`에는 디자인별 원화, `target.npy`에는 목표 표정, `ink.npy`에는 획이 있다. 모두 64×64 크기에 왼쪽 눈·오른쪽 눈·입 순서다. `pairs.npz`에 표정 쌍별 ID·이름·27개 제어값과 부위별 입력·정답 윤곽·획 두께·폭 비율을 기록한다. `styles.json`에 디자인을 기록한다. 실제 학습 대상은 좌표와 획 마스크다.

## 재현과 검수

`face/avatar`에서 실행한다. 데이터가 이미 있으면 첫 명령을 건너뛴다. 기본 경로는 `Data/CharacterExpression/pairs_v1`이며 기본 시드는 42다.

```bash
python -m character_expression.prepare_dataset
python -m character_expression.review
python -m unittest character_expression.test_pipeline
```

Windows x64와 Python 3.12.16에서 학습 160개 디자인 3,840쌍, 검증 20개 480쌍, 테스트 20개 480쌍을 생성했다. 총 4,800쌍에는 무표정 복귀용 원본 쌍도 포함된다. `review.py`로 분할 간 중복, 무표정 일치, 곡선 순서와 획 경계를 확인했다. 검수표는 `results/character_expression/pairs.png`다.

초안에서는 눈·입을 그리는 범위가 너무 넓어 14,400개 중 47개 패치의 획이 경계에 닿았다. 초안은 `Data/CharacterExpression/draft_clipped`에 보관했다. 수정본에서 기준 폭을 39픽셀로 줄이고 입 너비를 복원할 비율을 추가했다. 경계 접촉과 빈 마스크 모두 0건이다.

## 한계와 후속 작업

목표 윤곽은 직접 정한 별도 수식이며 실제 작가가 그린 연속 표정 데이터는 없다. 얼굴 전체 회전이나 머리카락 가림도 이 데이터에 포함되지 않는다. 다음 검수는 사용 허가를 받은 같은 캐릭터의 다양한 표정과 대조한다. macOS는 미실행이다.
