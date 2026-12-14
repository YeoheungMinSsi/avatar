# 눈썹·눈·홍채 분할 개선

## 문제와 연구 근거

v2의 검증 세트 2,562장에서 눈썹은 전체 픽셀의 약 0.72%, 이미지당 중앙값 116픽셀이었습니다. 눈썹 정답 중 예측에서 놓친 부분은 대부분 배경과 피부로 나뉘었습니다. 홍채를 제외한 눈과 홍채 사이의 혼동도 양방향으로 각각 5만 픽셀을 넘었습니다. 눈썹을 무조건 굵게 만들면 피부를 많이 포함할 수 있어 전체 윤곽과 안쪽 경계를 함께 측정했습니다.

- Liu 등의 [BASS, AAAI 2020](https://cdn.aaai.org/ojs/6832/6832-13-10061-1-10-20200524.pdf)은 부위 분할과 경계 분할을 함께 학습하고 경계 근처의 분할 손실을 강조합니다. 이 프로젝트에서는 눈썹·눈·홍채의 윤곽 양옆에 가중치를 주고 경계 예측을 보조 과제로 추가했습니다.
- Wang 등의 [HRNet](https://arxiv.org/abs/1908.07919)은 높은 해상도를 유지하며 여러 해상도의 특징을 교환합니다. 여기서는 기존 U-Net의 첫 단계와 마지막 단계 특징을 64×64 특징과 결합했습니다. 두 연구에서 아이디어를 가져와 128×128 캐릭터 입력에 적용했습니다. 논문의 네트워크 전체나 사전 학습 가중치를 사용하지 않았습니다.
- Cheng 등의 [Boundary IoU, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf)처럼 정답과 예측 모두에서 안쪽 경계 영역을 분리해 겹침을 측정합니다. 여기서는 폭을 한 픽셀로 고정하고 부위별로 전체 픽셀을 합산합니다. 모든 픽셀이 경계가 되는 얇은 선에서는 일반 IoU와 가까워질 수 있습니다.

## 구현과 학습 자료

- [train.py](../../character_segmentation/train.py)의 `--eye-loss`는 3×3 이웃에서 눈썹·눈·홍채 중 하나라도 소속이 바뀌는 위치의 교차 엔트로피 기여도를 2배로 둡니다. 기존 전경 Dice 손실에 세 부위의 Dice 손실과 눈·홍채를 하나로 합친 Dice 손실을 각각 0.24와 0.12만큼 더했습니다. 경계 보조 출력이 있으면 양성 가중치 5인 이진 교차 엔트로피를 0.1만큼 더합니다.
- [model.py](../../character_segmentation/model.py)의 `eye_fusion`은 `dual`을 유지하고 절반 해상도 인코더와 디코더에서 얻은 특징을 16채널로 줄여 128×128로 키웁니다. 같은 크기의 초기 특징과 마지막 디코더 특징을 합쳐 3×3 합성곱 2회로 보정값을 만듭니다. 기존 모델을 확장할 때 새 출력의 가중치는 0으로 초기화합니다. 경계 예측은 `--eye-loss` 학습 중에만 계산합니다.
- [extra_faces.py](../../character_segmentation/extra_faces.py)는 이전과 같은 [Danbooru Face Crops 128](https://huggingface.co/datasets/nikhilr01/danbooru-face-crops-128)의 고정 리비전에서 train 06~11 묶음을 읽고 SHA-256을 확인합니다. 일반 등급과 단독 등장 조건을 적용하고 선정적인 태그와 상어 치아 태그 등을 제외했습니다. 추가 10,281장은 자동 필터를 적용했으며 전수 육안 검수는 하지 않았습니다. 기존과 새 학습 자료, 검증, 테스트에서 정렬된 RGB 바이트가 완전히 같은 표본은 없었습니다. 유사한 원화는 남을 수 있습니다.
- [test_model.py](../../character_segmentation/test_model.py)의 `--eye-metrics`는 눈 전체의 IoU와 한 픽셀 두께의 안쪽 경계 IoU를 측정합니다. 패치 밖은 배경입니다. `--compare`는 부위별 IoU 차이의 95% 구간도 출력합니다. 시드 42로 같은 패치 인덱스를 복원 추출해 1,000회 집계했습니다.
- [test_pipeline.py](../../character_segmentation/test_pipeline.py)에서 경계 검출, 보조 손실의 역전파, 부위별 신뢰구간, 세 묶음의 배치 조합, 이전 가중치 확장과 저장 후 재로딩을 확인합니다.

## 재현

[설치와 기본 자료 준비](../../README.md), [분할 v2 추가 자료와 가중치](2026-12-14_segmentation_tuning.md)가 필요합니다. `face/avatar`에서 가상환경을 활성화합니다. 기존 후보 디렉터리와 추가 자료는 덮어쓰지 않습니다. `extra_eyes`가 준비됐다면 첫 명령을 생략하고 후보 폴더가 이미 있다면 새 이름을 사용합니다.

```bash
python -m character_segmentation.extra_faces --eyes
python -m character_segmentation.train --task face --run-dir results/character_segmentation/tune/face_edges --init-weights pt/character_segmentation/character_segmentation_face_v2.pt --extra-train --eye-loss --epochs 8 --batch-size 64 --lr 0.00027 --class-weights 1 1 1.15 1.15 1.15 1.6 --patience 4 --min-delta 0.0003
python -m character_segmentation.train --task face --run-dir results/character_segmentation/tune/face_eye_fusion32 --init-weights pt/character_segmentation/character_segmentation_face_v2.pt --extra-train --eye-loss --epochs 8 --batch-size 32 --lr 0.00025 --class-weights 1 1 1.15 1.15 1.15 1.6 --patience 5 --min-delta 0.0003 --eye-data --architecture eye_fusion
python -m character_segmentation.test_model --task face --split valid --weights results/character_segmentation/tune/face_edges/best.pt --compare pt/character_segmentation/character_segmentation_face_v2.pt --eye-metrics --no-gui
python -m character_segmentation.test_model --task face --split valid --weights results/character_segmentation/tune/face_eye_fusion32/best.pt --compare pt/character_segmentation/character_segmentation_face_v2.pt --eye-metrics --no-gui
```

Windows x64, RTX 4070 Ti SUPER, Python 3.12.16, PyTorch 2.11.0+cu128에서 학습 시 CUDA AMP와 시드 42를 사용했습니다. 두 후보 모두 v2에서 시작합니다. 두 번째 후보는 배치 64에서 메모리 할당 오류가 발생해 첫 검증을 끝내지 못했습니다. 실패한 실행은 `face_eye_fusion`에 분리하고 배치 32와 학습률 0.00025로 다시 시작했습니다. 모델 구조, 학습 장수와 배치 크기가 함께 달라져 개별 기법의 기여도를 따로 산출할 수 없습니다.

## 검증으로 선택한 설정

검증과 테스트는 128×128 정렬 패치, FP32, 배치 48로 측정했습니다. 학습할 때는 단일 추론 검증 mIoU가 가장 높은 에포크를 저장했습니다. 이후 같은 검증 데이터에서 구조와 반전 비중을 비교했습니다.

| 후보 | 학습 장수 | 진행 / 선택 에포크 | 반전 비중 | 눈썹 | 홍채 제외 눈 | 홍채 추정 영역 | 얼굴 mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 | 11,889 | 12 / 8 | 50% | 58.17% | 61.11% | 83.51% | 72.67% |
| face_edges | 11,889 | 8 / 7 | 50% | 58.93% | 61.70% | 83.69% | 73.04% |
| face_eye_fusion32 | 22,170 | 8 / 5 | 50% | 59.42% | 62.25% | 83.92% | 73.37% |
| 같은 모델 단일 추론 | 22,170 | 8 / 5 | 0% | 59.83% | 63.25% | 84.15% | 73.68% |
| **최종 v3** | 22,170 | 8 / 5 | 20% | **60.07%** | **63.42%** | **84.30%** | **73.87%** |

[Zhang의 이동 민감도 연구](https://proceedings.mlr.press/v97/zhang19a.html)를 참고해 입력을 대각선 방향으로 한 픽셀씩 이동한 다음 예측을 원래 위치로 되돌려 합산하는 별도 실험도 했습니다. 반전 50% 기준으로 원본과 두 위치를 합치면 73.49%, 네 위치를 더하면 73.47%였습니다. 실행 횟수가 늘어나는 데 비해 개선이 작아 적용하지 않았습니다.

반전된 이미지만 사용한 경우 얼굴 검증 mIoU가 70.81%로 단일 원본보다 낮았습니다. 원본과 반전 로짓을 합친 뒤 반전 비중을 50%, 35%, 20%로 비교한 결과 각각 73.37%, 73.75%, 73.87%였습니다. 검증으로 선택한 20%를 `face_eye_fusion32/best.pt`의 네트워크 파라미터와 함께 `pt/character_segmentation/character_segmentation_face_v3.pt`에 저장했습니다. 총 468,775개 파라미터이고 파일의 SHA-256은 `b87c59f8edeac3bce0a87f3c18f5d583abe816a1a7a6775a1b41ad057c48255e`입니다. 원본과 파라미터가 같은지 검사했습니다. 같은 후보를 다시 학습해 추론 비중까지 저장할 때는 두 번째 학습 명령 끝에 `--flip-weight 0.2`를 붙입니다.

## 테스트 결과

기존 테스트 2,587장을 유지했습니다. 테스트는 후보와 설정을 확정한 뒤 비교했습니다. 아래 부위별 수치와 변화는 반올림 전 값에서 계산했습니다. 얼굴 평균에서는 배경과 별도 집계인 눈 전체를 제외합니다.

| 부위 | v2 기본 | v3 반전 50% | v3 기본 | 기본 설정 변화 | 변화의 95% 구간 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 눈썹 | 59.05% | 60.44% | 60.90% | +1.85%p | +1.66 ~ +2.03%p |
| 홍채 제외 눈 | 61.19% | 62.29% | 63.50% | +2.31%p | +2.18 ~ +2.45%p |
| 홍채 추정 영역 | 83.78% | 84.17% | 84.50% | +0.72%p | +0.63 ~ +0.81%p |
| 홍채 포함 눈 전체 | 85.36% | 85.85% | 86.35% | +0.99%p | 별도 계산하지 않음 |
| 얼굴 mIoU | 73.10% | 73.79% | 74.25% | +1.15%p | +1.08 ~ +1.22%p |

| 1픽셀 안쪽 경계 IoU | v2 기본 | v3 기본 |
| --- | ---: | ---: |
| 눈썹 | 44.52% | 46.96% |
| 홍채 제외 눈 | 40.07% | 42.61% |
| 홍채 추정 영역 | 39.18% | 41.39% |
| 홍채 포함 눈 전체 | 38.43% | 41.75% |

```bash
python -m character_segmentation.test_model --task face --weights pt/character_segmentation/character_segmentation_face_v3.pt --compare pt/character_segmentation/character_segmentation_face_v2.pt --eye-metrics --no-gui
python -m character_segmentation.test_model --task face --weights pt/character_segmentation/character_segmentation_face_v3.pt --compare pt/character_segmentation/character_segmentation_face_v2.pt --eye-metrics --flip-weight 0.5 --no-gui
python -m unittest discover -s . -p "test*.py"
```

원본 결과를 `results/character_segmentation/tune/face_v3_test_eye.json`과 `face_fixed_test_eye.json`에 보관했습니다. 같은 폴더의 `eyes_v2_v3.html`은 테스트 요약과 검증 예시 7장을 담은 로컬 비교 화면입니다. 눈썹·눈·홍채 라벨이 각각 30픽셀 이상인 검증 패치 2,372장에서 세 IoU의 이미지별 평균이 오른 비율은 77.7%였습니다. 변화량의 10·25·40·50·60·75·90백분위에서 한 장씩 선택해 나빠진 사례도 포함했습니다. 자료와 결과, 가중치는 Git에 올리지 않습니다.

## 앱과 한계

- `python -m avatar_live.app`에서 원본을 다시 열면 얼굴 v3, 머리와 입 v2가 선택됩니다. 이미 저장된 `layers.json`은 새로 추출해야 바뀝니다. `--no-ensemble`은 단일 원본만 예측합니다. 이전 가중치와 비교할 때는 `--face-weights pt/character_segmentation/character_segmentation_face_v2.pt`로 고정할 수 있습니다.
- Windows에서 단위 테스트 118개가 통과했습니다. 자체 제작 도안 여섯 개에서 가중치 자동 선택과 입 모양을 확인했습니다. WFLW 테스트 사진 한 장을 이동시킨 모의 웹캠에서 240프레임 모두 합성 출력이 유지됐고, 추적 복귀와 카메라 해제도 확인했습니다. 실제 웹캠과 macOS MPS는 확인하지 않았습니다.
- 부위 마스크는 자동 라벨이고 홍채는 [face_labels](../../character_segmentation/prepare_dataset.py)에서 눈의 밝기와 위치로 만든 타원 근사입니다. 실물 원화의 시선, 홍채 무늬, 가림 경계의 정확도까지 보장할 수 없습니다. 실제 그림에서 눈썹과 앞머리가 교차하는 부분, 감긴 눈과 흰색 홍채 등은 수동 라벨을 추가해 평가하는 것이 좋습니다.
