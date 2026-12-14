# 2026-12-14 8단계 · 경량화와 웹캠 합성 연결

## 목적과 변경

`character_expression/model.py`와 `train.py`에서 U-Net의 불투명도 예측에 55%, 합성 정답에 45%를 두고 작은 합성곱 모델을 학습했다. 획 모델만 15,013개에서 585개 파라미터로 줄였다. 25,666개 파라미터의 MLP는 두 경로에서 공통으로 사용한다. 새 그림마다 따로 학습하지 않는다.

`runtime.py`, `avatar_live/__main__.py`, `blendshape.py`, `render.py`에서 98점 블렌드셰이프와 연결했다. 움직이는 부위를 한 배치로 처리하고 양 끝점, 감긴 눈과 다문 입을 보호한다. 학습한 획은 기존 선과 최대 45% 비율로 섞는다. 홍채와 치열은 기존 합성을 유지한다. 표정이 없는 부위, 검출되지 않은 부위는 건너뛴다.

`auto`는 각 종류의 최신 번호를 사용한다. MLP와 학습 시점의 MLP 파일명이 같은 `student` → `polish` → `ink`를 순서대로 찾는다. 호환되는 획 가중치가 없으면 MLP만 적용한다. MLP까지 없거나 58점이거나 `--no-blendshapes`이면 자동 적용을 생략한다. `--expression-mode off`로 보정만 끌 수 있다.

## 재현

[7단계](2026-12-14_expression_gan.md)의 `polish` 이후 실행한다. 비교 명령은 `compare.py`에서 합성 사람 98점 좌표 360프레임을 같은 표정 제어값으로 전달한다. 기존 98점 분할 파일을 지정하고 새 출력 폴더를 사용한다.

```bash
python -m character_expression.train --task student
python -m character_expression.test_model
python -m character_expression.test_model --cpu
python -m character_expression.compare --layers results/character_segmentation/images/sample_6/layers.json --out results/character_expression/new_comparison
python -m unittest avatar_live.test_expression avatar_live.test_mesh avatar_live.test_head avatar_live.test_composite avatar_live.test_pipeline character_segmentation.test_pipeline character_landmark.test_pipeline character_detector.test_pipeline character_expression.test_pipeline
```

## 검증 결과

Windows x64, Python 3.12.16, PyTorch 2.11.0+cu128, RTX 4070 Ti SUPER, OMP 스레드 2개를 사용했다. `student_v1.pt`는 12에포크 학습 후 검증 MAE 0.6303%였다. `student_v2.pt`는 시드 42, 배치 96, CUDA AMP, 48에포크 중 47에포크에서 0.5005%를 기록했다.

- 합성 검증 디자인 20개에서 경량 모델의 획 IoU는 눈 83.46%, 입 83.94%였다. 테스트 디자인 20개에서 활성 눈 640개 85.65%, 입 380개 85.54%였다. 같은 테스트에서 교사 모델은 85.32%, 86.80%였다.
- `test_model.py`의 획 모델 단독 시간은 미리 준비한 세 부위를 동시에 처리해 CPU로 가져오는 구간이다. 10회 예열 후 50회 측정한 95백분위는 CUDA에서 교사 0.461ms, 경량 0.169ms, CPU에서 교사 3.213ms, 경량 0.479ms였다.
- `sample_6` 98점 상어 이빨 샘플의 512×512 머리 렌더링은 첫 15프레임 제외 후 중앙값과 95백분위가 보정 전 12.29ms·16.19ms, 보정 후 15.40ms·20.39ms였다. 입력·추적과 영상 저장은 제외했다. 360프레임 중 188프레임에서 픽셀이 달라졌고 첫 프레임과 마지막 프레임은 두 버전이 일치했다. `results/character_expression/stage8/`의 `comparison.mp4`를 30fps, 360프레임, 1024×608로 다시 읽었다. `preview.png`와 `render.json`도 저장했다.
- 이전 58점, 보정 끄기, 각 모델 직접 지정, 블렌드셰이프 끄기, 메시 끄기를 확인했다. 원본 샘플 이미지를 다시 검출·분할해 60프레임을 처리했다. WFLW 테스트 행 6·10·17의 사진을 각 30프레임 반복하고 회색 30프레임을 붙인 영상에서는 얼굴이 있는 90프레임을 추적했고 640×480 출력 120프레임을 다시 읽었다.
- `character_expression/test_pipeline.py` 포함 9개 모듈 83개 테스트가 통과했다. 임시 폴더의 디자인 10개로 CPU에서도 다섯 종류의 짧은 학습과 모델 로딩을 확인했다.

## 한계와 다음 검수

눈 선을 더 둥글게 하고 입꼬리를 조정해도 원본 마스크 밖의 속눈썹 흔적이나 부정확한 분할은 남을 수 있다. macOS/MPS와 실제 웹캠의 입력부터 표시까지 걸리는 시간은 측정하지 않았다. 실제 그림과 발화 영상을 동일한 조건으로 비교해 캐릭터별 무표정, 반쯤 감긴 눈, 비대칭 미소와 치열 위치를 검수한다.
