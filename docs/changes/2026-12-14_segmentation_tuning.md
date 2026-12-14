# 캐릭터 분할 구조 비교와 추가 학습

## 목적과 선택 기준

기존 얼굴 모델에서 눈썹은 검증 패치의 정답 면적보다 약 41% 넓게 예측됐습니다. 피부와 머리카락의 경계, 가느다란 눈썹과 치아를 따로 확인했습니다. 캐릭터를 불러올 때만 실행하는 세 분할 모델을 대상으로 했습니다. [경량 표정 모델](2026-12-14_expression_runtime.md)은 48에포크에 걸쳐 교사와 비슷한 합성 획 IoU를 기록해 이번에는 유지했습니다.

- 배경을 빼고 부위별 IoU를 같은 비중으로 평균합니다. 실험 목표는 기본 반전 평균 추론에서 얼굴 72%, 머리 80%, 입 93%입니다. 완성도나 실사용을 인증하는 기준은 아닙니다.
- 학습 중에는 검증 세트 단일 추론 mIoU의 최고 기록을 보존하고, 후보 간에는 같은 검증 패치에 좌우 반전 평균을 적용해 비교합니다. 최종 선택 뒤에만 테스트 수치를 비교합니다.
- 동일한 기준으로 비교할 수 있도록 기존 검증과 테스트 파일을 유지합니다. 정렬된 128×128 패치에서 측정하므로 검출 실패나 원본으로 되돌릴 때의 오차는 포함하지 않습니다.

## 변경 사항

- [model.py](../../character_segmentation/model.py)에서 기존 U-Net에 두 종류의 잔차 경로를 추가했습니다. `context`는 가장 작은 특징 지도에 팽창률 2와 3인 합성곱을 적용해 넓은 영역의 정보를 공유합니다. `detail`은 첫 인코더와 마지막 디코더의 원본 해상도 특징을 결합해 클래스 점수를 보정합니다. `dual`은 두 경로를 모두 사용합니다. 새 경로의 출력 가중치를 0으로 초기화해 이전 모델과 같은 예측에서 학습을 시작합니다. 구조가 기록되지 않은 초기 파일은 `base`로 읽습니다.
- [train.py](../../character_segmentation/train.py)에서 부위별 손실 가중치, 검증 개선이 멈췄을 때 조기 종료, 후보 분리 저장과 클래스별 로그를 지원합니다. 후보 디렉터리는 새로 생성하며 `best.pt`만 갱신합니다. `--min-delta`는 대기 횟수 초기화에만 적용합니다. [test_model.py](../../character_segmentation/test_model.py)의 `--split valid`로 테스트 파일을 쓰지 않고 반전 평균 성능을 비교할 수 있습니다.
- [extra_faces.py](../../character_segmentation/extra_faces.py)와 [prepare_dataset.py](../../character_segmentation/prepare_dataset.py)에서 원본과 추가 자료의 정렬, 품질 기준, 마스크 변환을 공유합니다. 추가 자료 준비 중 OpenBLAS 메모리 할당 오류가 발생해 스레드 수를 줄여 다시 실행했습니다. 학습은 메모리 매핑한 파일에서 한 배치씩 읽어 합칩니다.
- [test_pipeline.py](../../character_segmentation/test_pipeline.py)에서 이전 가중치 호환, 새 경로의 초기 출력과 역전파, 저장·로드, 필터와 추가 자료의 배치 순서를 확인합니다.

## 데이터

[Danbooru Face Crops 128](https://huggingface.co/datasets/nikhilr01/danbooru-face-crops-128)의 고정 리비전 `9bb6f48b27c43f6e8224484bd54a073e308d8cde`를 사용했습니다. 얼굴과 머리는 제공된 자동 마스크를 변환하며, 홍채는 눈 영역의 밝기와 위치로 근사합니다. 추가 학습 묶음 02~05는 일반 등급 `g`와 단독 등장 태그를 요구합니다. 선정적 태그 등 기존 제외 목록과 상어 치아 태그를 거르고 기본 4개 묶음 및 추가 자료 안의 MD5 중복을 제외했습니다. 추가 6,740장은 자동 필터를 거쳤으며 전수 육안 검수는 하지 않았습니다. 내려받은 원본 묶음은 디스크에 저장하지 않습니다. 파일 해시를 기록하고 다음 실행에서 SHA-256 일치 여부를 확인합니다.

| 작업 | 학습 | 검증 | 테스트 | 라벨 |
| --- | ---: | ---: | ---: | --- |
| 얼굴·머리 각각 | 5,149 + 6,740 | 2,562 | 2,587 | 자동 분할 |
| 입 | 6,000 | 600 | 900 | [도형 생성기](../../character_segmentation/synthetic.py)의 픽셀 라벨 |

정렬 후 각 작업의 RGB 바이트를 대조한 결과 분할 내·분할 간 완전 중복이 0건이었습니다. 원화가 비슷한 다른 컷이나 동일 캐릭터의 다른 그림까지 제거한 것은 아닙니다. 합성 입은 다문 입, 치아가 보이지 않는 입, 일반 치아, 한쪽 덧니, 양쪽 덧니, 상어 치아를 같은 수로 생성했습니다. 학습·검증·테스트 시드는 713·714·715입니다.

## 재현 순서

Windows x64, Python 3.12.16, PyTorch 2.11.0+cu128, RTX 4070 Ti SUPER에서 CUDA AMP로 학습했습니다. 검증·테스트는 FP32입니다. 학습 시드는 42이며 GPU 연산에 따라 결과가 조금 달라질 수 있습니다. macOS MPS 실기는 확인하지 않았습니다.

[README](../../README.md)의 기본 자료와 v1 가중치를 준비하고 `face/avatar` 가상환경에서 실행합니다. PowerShell에서는 `$env:OPENBLAS_NUM_THREADS="1"`과 `$env:OMP_NUM_THREADS="2"`, macOS에서는 `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2`로 스레드를 제한할 수 있습니다. 추가 패치가 있으면 첫 명령은 생략합니다. 이미 실험한 경로를 재사용할 경우 새 경로로 변경하고 다음 명령의 초기 가중치 경로에도 같은 이름을 사용합니다.

```bash
python -m character_segmentation.extra_faces
python -m character_segmentation.train --task face --run-dir results/character_segmentation/tune/face_cal --init-weights pt/character_segmentation/character_segmentation_face_v1.pt --epochs 16 --batch-size 64 --lr 0.0003 --patience 5 --min-delta 0.0006 --class-weights 1 1 1.15 1.3 1.15 1.6
python -m character_segmentation.train --task head --run-dir results/character_segmentation/tune/head_context --init-weights pt/character_segmentation/character_segmentation_head_v1.pt --epochs 20 --batch-size 64 --lr 0.00035 --patience 6 --min-delta 0.0005 --class-weights 1 1 1 1.05 --architecture context
python -m character_segmentation.train --task face --run-dir results/character_segmentation/tune/face_dual --init-weights results/character_segmentation/tune/face_cal/best.pt --epochs 12 --batch-size 64 --lr 0.00045 --patience 5 --min-delta 0.0005 --class-weights 1 1 1.15 1.3 1.15 1.6 --architecture dual --extra-train
python -m character_segmentation.train --task mouth --run-dir results/character_segmentation/tune/mouth_detail --init-weights pt/character_segmentation/character_segmentation_mouth_v1.pt --epochs 17 --batch-size 64 --lr 0.00045 --patience 6 --min-delta 0.0005 --class-weights 1 1.3 1 1.3 1.5 1.5 --architecture detail
python -m character_segmentation.train --task head --run-dir results/character_segmentation/tune/head_dual --init-weights pt/character_segmentation/character_segmentation_head_v1.pt --epochs 12 --batch-size 64 --lr 0.00042 --patience 5 --min-delta 0.0005 --class-weights 1 1 1 1.05 --architecture dual --extra-train
```

후보별로 아래 명령의 작업과 경로를 맞춥니다. 예시는 얼굴입니다.

```bash
python -m character_segmentation.test_model --task face --split valid --weights results/character_segmentation/tune/face_dual/best.pt --no-gui
```

## 학습과 검증 결과

각 후보는 배치 64로 학습했습니다. 얼굴 `dual`의 초기 가중치는 `face_cal`에서 선택한 파일입니다. 나머지는 각 작업의 v1에서 시작했습니다. 손실 가중치, 초기 가중치, 학습 데이터가 함께 바뀐 실험이므로 개선 폭 전부를 한 가지 구조 변경으로 설명할 수는 없습니다.

| 후보 | 구조 | 학습 장수 | 진행 / 최고 에포크 | 검증 단일 | 검증 반전 평균 |
| --- | --- | ---: | ---: | ---: | ---: |
| 얼굴 v1 | base | 5,149 | 15 / 14 | 69.67% | 70.07% |
| face_cal | base | 5,149 | 12 / 7 | 71.13% | 71.30% |
| **face_dual** | dual | 11,889 | 12 / 8 | 72.62% | **72.67%** |
| 머리 v1 | base | 5,149 | 18 / 17 | 78.67% | 79.27% |
| head_context | context | 5,149 | 18 / 12 | 79.31% | 79.88% |
| **head_dual** | dual | 11,889 | 12 / 12 | 80.36% | **80.94%** |
| 입 v1 | base | 6,000 | 12 / 12 | 92.15% | 92.39% |
| **mouth_detail** | detail | 6,000 | 17 / 17 | 94.74% | **95.03%** |

새 후보 5개를 합쳐 71에포크를 실행했습니다. `face_cal`과 `head_context`는 조기 종료했습니다. 세 목표를 모두 달성해 현재 분할에서는 추가 반복을 마쳤습니다. 새 구조의 파라미터 수는 얼굴 458,326개, 머리 458,260개, 입 391,318개입니다. 각 작업에서 선택한 `best.pt`를 아래 이름으로 복사하고 동일성을 확인했습니다. 이전 버전은 보존했습니다.

| 선택한 후보 | `pt/character_segmentation/` 아래 파일 | SHA-256 |
| --- | --- | --- |
| face_dual | `character_segmentation_face_v2.pt` | `5a86f8700e8bc284af2e388fc00a66dc34417de02badfbe30515db782d7653fa` |
| head_dual | `character_segmentation_head_v2.pt` | `3d755ad6755414b80abf305a985aa576f7e1e1e7dc2a006a2c38df990ea3a28e` |
| mouth_detail | `character_segmentation_mouth_v2.pt` | `902694fa6504ab718cfe09c90e7c25dd44f3c295de752d935bb0bee5968d5e2e` |

`python -m avatar_live.app`에서 캐릭터 원본을 다시 열면 작업별 최신 버전을 읽습니다. 기존 `layers.json`은 저장된 마스크를 유지합니다. 모델 가중치와 결과물은 Git에서 제외됩니다. 이번 작업에서 만든 `results/character_segmentation/tune/character_segmentation_v2.zip`에는 세 분할 가중치만 포함했습니다. 다른 컴퓨터에서는 변경된 코드와 기존의 다른 가중치가 설치된 `face/avatar`를 기준으로 압축을 풉니다.

## 치열 분류와 평가 도구

[teeth.py](../../character_segmentation/teeth.py)의 기존 윤곽 판정은 합성 검증 상어 치열 100장 중 기존·새 모델 모두 75장을 찾았습니다. 픽셀 분할이 개선돼도 색상 정리 후 개별 끝점이 뭉개지면 판정이 어렵습니다. 기존 판정과 밝은 중심부 재검사가 끝난 뒤 일반 또는 불명확으로 분류된 줄에서만 반복되는 두께 변화를 확인합니다.

- 입 너비 40픽셀 이상, 해당 줄의 치아가 있는 열 35% 이상, 좌우 범위 65% 이상이어야 합니다. 치아색과 밝기 조건을 그대로 둡니다.
- 부드러운 입술 곡선을 빼고 푸리에 변환을 적용합니다. 너비 전체에서 5~16회 반복되고 한 주기가 4픽셀 이상인 성분 중 가장 강한 성분을 사용합니다. 진폭은 0.85픽셀과 입 너비 0.9% 중 큰 값 이상이고, 2회 이상 반복 성분의 총 에너지 중 절반을 넘어야 합니다.
- 이 방법으로 확인한 치열에는 `evidence=periodicity`를 남깁니다. 치아 끝점은 추가하지 않으며 추정 개수는 기존 [입 너비 계산](2026-12-14_teeth_motion.md)을 유지합니다. [test_teeth.py](../../character_segmentation/test_teeth.py)에서 어두운 치아, 작은 입, 두 군데만 돌출한 경우의 오탐을 검사합니다.
- [test_model.py](../../character_segmentation/test_model.py)의 `--compare`는 두 모델에 같은 테스트 패치를 적용합니다. 패치별 혼동행렬을 구하고 시드 42에서 같은 인덱스를 1,000회 복원 추출합니다. 각 반복에서 전체 픽셀의 부위별 IoU를 다시 계산하고 mIoU 차이의 2.5·97.5 백분위수를 보고합니다. 자동·합성 라벨 자체의 편향과 다른 작화에서의 성능은 이 구간에 반영되지 않습니다.

## 테스트 결과

아래 명령은 최신 버전이 바뀌어도 같은 가중치를 비교하도록 파일을 직접 지정했습니다. `--report`를 쓰는 경우 기존 결과와 겹치지 않는 경로를 지정합니다.

```bash
python -m character_segmentation.test_model --task face --weights pt/character_segmentation/character_segmentation_face_v2.pt --compare pt/character_segmentation/character_segmentation_face_v1.pt --no-gui
python -m character_segmentation.test_model --task head --weights pt/character_segmentation/character_segmentation_head_v2.pt --compare pt/character_segmentation/character_segmentation_head_v1.pt --no-gui
python -m character_segmentation.test_model --task mouth --weights pt/character_segmentation/character_segmentation_mouth_v2.pt --compare pt/character_segmentation/character_segmentation_mouth_v1.pt --no-gui --teeth
python -m unittest discover -s . -p "test*.py"
```

동일한 정렬 패치와 반전 평균을 사용했습니다. `results/character_segmentation/tune/`의 `face_v2_test.json`, `head_v2_test.json`, `mouth_v2_test.json`에 결과를 기록했습니다.

| 작업 | v1 | v2 | 변화 | 변화의 95% 구간 |
| --- | ---: | ---: | ---: | ---: |
| 얼굴 | 70.60% | 73.10% | +2.50%p | +2.41 ~ +2.59%p |
| 머리 | 79.83% | 81.58% | +1.75%p | +1.62 ~ +1.90%p |
| 입 | 92.89% | 95.33% | +2.44%p | +2.13 ~ +2.76%p |

| 부위 | v1 IoU | v2 IoU |
| --- | ---: | ---: |
| 얼굴 피부 | 85.94% | 87.62% |
| 눈썹 | 54.03% | 59.05% |
| 홍채를 제외한 눈 | 59.05% | 61.19% |
| 홍채 추정 영역 | 82.53% | 83.78% |
| 얼굴 안의 입 | 71.43% | 73.84% |
| 머리 안의 얼굴 | 90.78% | 91.41% |
| 머리카락 | 85.31% | 86.74% |
| 기타 피부 | 63.40% | 66.59% |
| 입 주변 선 | 91.97% | 95.12% |
| 입안 | 96.15% | 97.35% |
| 혀 | 95.98% | 97.12% |
| 윗니 | 90.63% | 93.75% |
| 아랫니 | 89.73% | 93.31% |

치열 판정은 픽셀 정답과 별개로 집계했습니다. 새 보조 판정으로 합성 검증에서 75/100 → 86/100, 합성 테스트에서 109/150 → 127/150으로 올랐습니다. 상어 이빨이 아닌 검증 500장과 테스트 750장에서 상어 이빨 오탐은 없었습니다. 새 판정에 v1 분할을 써도 127/150입니다. 합성 상어 치열 150장 자체의 분할 mIoU는 v1 89.45%, v2 93.31%입니다. v2와 새 판정으로도 상어 치열 23장을 놓쳤으며 17장은 불명확, 5장은 치아 없음, 1장은 일반으로 판정했습니다.

## 앱 연결 확인과 남은 한계

- Windows에서 단위 테스트 115개가 통과했습니다. 자체 제작한 640×640 [여섯 가지 입 모양](../../avatar_live/sample.py)으로 얼굴 검출부터 치열 판정까지 실행했습니다. v1 직접 지정과 v2 자동 선택 모두 여섯 경우가 기대한 대로 분류됐고, 상어 이빨에서만 자동 템플릿이 두 줄 생성됐습니다.
- 실물 웹캠 대신 WFLW 테스트 사진 한 장을 640×480 화면에 배치하고 수평으로 이동시켜 `LiveSession`에 넣었습니다. 240프레임 모두 합성 결과가 유지됐습니다. 이 컴퓨터의 처리 시간은 중앙값 31.4ms, 95백분위 41.9ms였습니다. 얼굴이 없는 입력에서 일시 유지 후 흐림 전환과 추적 복귀, 잘못된 캐릭터 입력에서 이전 캐릭터 유지, 카메라 해제도 확인했습니다. 이 테스트는 실제 표정이나 자연스러움을 평가하지 않습니다.
- 눈썹과 눈의 얇은 경계는 여전히 취약합니다. 상어 치열은 합성 데이터의 규칙적인 모양에 유리하며 반복되는 일반 치아가 실제 그림에서 오탐될 수 있습니다. [육안 검수한 작은 입 42개](2026-12-14_shark_collection.md)는 너비 18~31픽셀의 양성 자료로, 새 반복 판정에 필요한 40픽셀에 미치지 않습니다. 실제 원화의 치열과 눈썹에 수동 정답을 추가하고 가려짐·흑백·작은 얼굴·비정형 치아별로 비교하는 것이 다음 단계입니다. Windows와 macOS 실물 웹캠 확인은 [후속 작업 목록](../README.md)에 남아 있습니다.
