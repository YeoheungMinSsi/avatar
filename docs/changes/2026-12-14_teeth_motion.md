# 2026-12-14 9단계 · 치아 분류와 입술에 따른 노출

## 목적과 변경

기존에는 상어 이빨 템플릿이 한 줄에 9개로 고정되어 있었다. 입을 조금 벌렸을 때는 치아 전체를 입 높이에 맞춰 축소해 덧니 길이까지 변했다. 이제 캐릭터를 열 때 치열을 결정하고, 발화 시 입술로 가려지는 범위만 바꾼다.

- `character_segmentation/collect_teeth.py`에서 학습용 캐릭터 얼굴 상자와 기존 랜드마크·입 분할 모델로 검수 후보를 추출한다. 원본 학습 데이터와 가중치는 수정하지 않는다.
- `character_segmentation/teeth.py`는 위아래 각 행의 세로 두께에서 돌출된 부분을 찾는다. 좌우에 한두 개만 길게 튀어나온 경우 한쪽·양쪽 덧니로 분류한다. 양쪽에 걸쳐 4개 이상 반복되고 간격과 폭이 일정한 경우에만 상어 이빨로 판정한다. 색상 차가 큰 피부와 잡음은 판정을 보류한다. 고해상도에서 분리된 원본과 밝은 중심부를 비교한다. `tips`에는 화면 좌우, 원본 끝점 좌표, 입 너비에 대한 위치·폭·돌출 높이를 저장한다.
- `detect_image.py`에서 원본 마스크와 RGBA를 보존한다. `auto`는 원본이나 참고 이미지에서 상어 치열로 감지한 줄에만 색을 맞춘 사본을 생성한다. `preserve`는 원본을 유지한다. `--teeth-style shark`는 비어 있는 줄에만 수동으로 상어 치열을 더한다. `--tooth-count`는 한 줄의 개수만 지정한다. `correct.py`에서 원본을 직접 보정해 저장하면 기존 자동 치열보다 수정한 레이어를 우선한다.
- `avatar_live/__main__.py`에서 이미지 교체 시 새로 분석하고, 저장된 레이어를 열 때는 이전 결정을 유지한다. `render.py`는 마스크 아래끝과 위끝으로 실제 깊이를 구한다. 입력 이미지 기준 치아 크기를 유지하고 입술 선 안쪽에서부터 노출한다. 참고 이미지의 한쪽 덧니는 원래 좌우 위치와 폭을 반영한다.
- `avatar_live/sample.py`에 입 모양을 선택하는 테스트 도안을 추가했다. `character_segmentation/test_model.py`의 `--teeth`와 `test_teeth.py`로 분류와 합성을 확인한다.

## 상어 이빨 표본과 평균

`CharacterFace/train`의 COCO 상자 중 가로 80픽셀, 세로 60픽셀 이상인 얼굴 3,124개를 검사했다. 입 너비와 열림 조건을 만족한 859개 중 치아 후보가 6픽셀 이상인 525개를 추렸다. 자동 분할이 놓친 이와 일반 치아 경계가 있어 원본 입 부분을 대조했다. 서로 다른 그림에서 눈으로 셀 수 있는 한 줄씩 고른 4개를 `character_segmentation/teeth_samples.json`에 기록했다. 한 이미지 안의 위아래를 따로 가중하지 않는다.

| COCO 주석 ID | 측정한 줄 | 보이는 개수 | 입 너비 / 얼굴 너비 |
| ---: | --- | ---: | ---: |
| 148 | 윗니 | 7 | 0.35468 |
| 2028 | 윗니 | 4 | 0.18975 |
| 2359 | 윗니 | 4 | 0.29396 |
| 7200 | 아랫니 | 5 | 0.33681 |
| 산술평균 | 한 줄 | 5 | 0.29380 |

공통 58점의 입꼬리 46·52와 턱 양끝 0·16의 유클리드 거리 비율을 사용한다. `평균 개수 × 입력 비율 / 평균 비율`을 반올림하고 3~30개로 제한한다. 웹캠에서 입 너비가 변해도 수량은 고정된다. 원화의 이 개수가 중요하면 `--teeth-style preserve`를 선택한다.

## 입 벌림과 노출

사람 WFLW 98점의 89·90·91과 95·94·93 사이 간격 평균에서 무표정 간격을 빼고 무표정 입 너비로 정규화한 기존 `motion.py`의 `mouth`를 사용한다. 아래 값 사이를 선형 보간한 뒤 입술 움직임과 미소를 더하고 오므림에 따라 최대 52% 줄인다. 실제 표시 면적은 입술 곡선과 획에 의해 더 작아질 수 있다.

| 벌림 | 10% 이하 | 20% | 40% | 60% | 80% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 윗니 기준 깊이 | 0% | 15% | 40% | 65% | 85% | 100% |
| 아랫니 기준 깊이 | 0% | 0% | 10% | 25% | 45% | 65% |

이 비율은 시각적으로 조정한 초기 설정이다. 상어 이빨 개수의 통계와는 별개다. 두 줄이 겹치지 않게 각 위치의 입술 간격 중 위 55%, 아래 44% 안에서만 그린다.

## 재현

`face/avatar`에서 실행한다. 배포된 표본을 사용하면 수집 명령을 생략할 수 있다. 수집은 새 출력 폴더가 필요하다. 수집 후 `index.json`과 후보별 `.npz`의 `rgb`·`labels`를 검수한다. 새 표본은 기존 JSON 사본에 각 주석의 `id`, `.rf.` 앞의 파일명 `image`, `row`, `count`를 입력하고 `--reviewed 파일명`으로 연결한다. `--reviewed`만 쓰면 프로젝트에 포함된 표본을 읽는다.

```bash
python -m character_segmentation.collect_teeth --out Data/CharacterSegmentation/teeth_review
python -m character_segmentation.collect_teeth --out Data/CharacterSegmentation/teeth_review --reviewed
python -m avatar_live.sample --mouth shark
python -m avatar_live --image results/avatar_live/sample_shark.png --demo-expressions --no-gui --teeth-samples Data/CharacterSegmentation/teeth_review/measurements.json --output results/avatar_live/teeth_recheck.mp4
python -m character_segmentation.test_model --task mouth --no-gui --teeth
python -m unittest avatar_live.test_expression avatar_live.test_mesh avatar_live.test_head avatar_live.test_composite avatar_live.test_pipeline character_segmentation.test_pipeline character_landmark.test_pipeline character_detector.test_pipeline character_expression.test_pipeline character_segmentation.test_teeth
```

## 검증과 한계

Windows x64, Python 3.12.16, PyTorch 2.11.0+cu128, RTX 4070 Ti SUPER에서 캐릭터 검출 v7, 랜드마크 v3, 분할 v1, 표정 MLP v1과 경량 모델 v2를 사용했다. 표본을 다시 계산해서 저장한 상대 너비가 모두 일치했다. 모델 재학습은 없었다.

- 입 분할 모델의 좌우 반전 평균 예측을 색상 정리한 뒤 합성 테스트 900장에 적용했다. 각 종류 150장 중 일반 치아 109장, 한쪽 덧니 133장, 양쪽 덧니 134장, 상어 이빨 109장이 해당 종류로 분류됐다. 다른 750장을 상어 이빨로 바꾼 경우는 없었다. 다문 입과 치아가 보이지 않는 입은 모두 치아 없음으로 취급했다. `results/character_segmentation/teeth_v1.json`에 전체 분포를 저장했다.
- 실제 검수 표본 4개 중 148·2359의 윗니에만 자동 재구성이 적용됐다. 7200은 불확실, 2028은 일반 치아로 나와 그대로 유지했다. 이 네 장은 규칙을 조정할 때 확인했으므로 독립 테스트로 사용할 수 없다.
- 직접 제작한 여섯 종류의 도안에서 입을 다문 상태와 치아 없음, 일반 치아, 한쪽·양쪽 덧니, 상어 이빨을 확인했다. 상어 이빨 도안의 입 너비 비율은 0.361로 위아래 각 6개를 적용했다. `results/avatar_live/teeth_live.mp4`는 30fps·360프레임으로 다시 읽었다. `teeth_study.png`는 768픽셀 렌더링에서 메시를 끄고 부위별로 비교한 표다.
- 89개 자동 검사와 원본 유지, 개수 직접 지정, 참고 이미지, 외부 표본의 동작을 확인했다. WFLW 테스트 행 6·10·17의 사진을 각 30프레임, 빈 화면을 30프레임 넣어 얼굴이 있는 90프레임을 추적했고 출력 120프레임을 다시 읽었다.
- 작은 치아, 가려진 입꼬리, 피부와 비슷한 색, 비스듬한 얼굴은 오분류되거나 치열이 빠질 수 있다. 추가 원화 검수로 상대 너비별 표본을 늘려야 한다. 실제 웹캠 발화와 macOS/MPS는 직접 확인하지 않았다.
