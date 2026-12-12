# face_avatar

웹캠에서 사람의 얼굴을 검출하고 98점 랜드마크를 추출해 2D/3D 아바타로 변환하기 위한 프로젝트입니다. 사전학습 모델 없이 PyTorch로 처음부터 직접 구현·학습합니다.

## 개발 환경 (기준 버전)

| 항목 | 버전 / 사양 |
| :--- | :--- |
| **OS** | Windows x64 / macOS 14 이상 (Apple Silicon) |
| **Python** | `3.12.16` (`face_avatar/.venv`) |
| **PyTorch (`torch`)** | Windows `2.11.0+cu128` / Mac `2.15.0` |
| **torchvision** | Windows `0.26.0+cu128` / Mac `0.29.2` |
| **OpenCV (`opencv-python`)** | `5.1.0` |
| **Pillow** | `13.0.0` |
| **NumPy** | `2.5.5` |
| **학습 장치** | CUDA → MPS 순으로 확인하며 GPU가 없으면 `--allow-cpu`를 지정한 경우에만 CPU 사용 |

## 프로젝트 구조

```text
face_avatar/
├── face_detector/      # 1단계: 1인 얼굴 검출기 (Residual FPN + 32x32 가우시안 히트맵, v5)
├── face_landmark/      # 2단계: 98점 얼굴 랜드마크 모델 (WFLW, 히트맵 + Soft-Argmax + Wing Loss)
├── character_detector/ # 캐릭터 얼굴 검출, 평가 및 이미지별 얼굴 추출
├── scripts/
│   └── download_data.py  # WFLW / WIDER FACE / Anime Face Detection 다운로드
├── docs/changes/       # 수정 전 변경 이력 및 개념 정리 문서
└── requirements.txt
```

## 설치 방법

```bash
python -m venv .venv

# 활성화 (macOS / Linux)
source .venv/bin/activate
# 활성화 (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 가상환경 활성화 후 모든 운영체제에서 동일하게 설치
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, 'CUDA', torch.cuda.is_available(), 'MPS', torch.backends.mps.is_available())"
```

Windows x64에서는 NVIDIA GPU가 없는 PC에도 CUDA 12.8 지원 패키지를 설치합니다.
CUDA 학습에는 호환되는 NVIDIA GPU와 드라이버가 필요합니다.
CUDA와 MPS가 모두 비활성 상태라면 학습 명령 끝에 `--allow-cpu`를 추가해 CPU로 실행할 수 있습니다.

## 데이터 다운로드 및 실행

```bash
# 데이터셋 다운로드 (./Data/Landmark, ./Data/Face)
python scripts/download_data.py --landmark
python scripts/download_data.py --face

# 1단계: 얼굴 검출 학습 / 검증 / 웹캠
python -m face_detector.train --data-root ./Data/Face
python -m face_detector.test_model
python -m face_detector.detect_webcam

# 2단계: 98점 얼굴 랜드마크 미리보기 / 학습
python -m face_landmark.prepare_dataset
python -m face_landmark.train --epochs 20 --data-root ./Data/Landmark

# 최신 랜드마크 가중치로 전체 검증셋 평가 후 50장 비교
python -m face_landmark.test_model
# 특정 가중치로 수치만 확인
python -m face_landmark.test_model --weights ./pt/face_landmark/face_landmark_v4.pt --no-gui
```

랜드마크 검증 창은 왼쪽에 정답(초록), 오른쪽에 예측(빨강) 98점을 표시합니다.
`a`와 `d`로 이전·다음 이미지를 보고 `q`로 종료합니다. `--max-samples`는 미리보기 수만 제한합니다.
NME는 각 얼굴의 평균 좌표 오차를 정답 양쪽 눈 바깥점 사이 거리로 나눈 백분율이며 낮을수록 좋습니다.
검증 데이터가 다른 위치에 있으면 `--data-root`로 `test_data`의 상위 폴더를 지정하세요.

## 캐릭터 얼굴 검출

`avatar`에서 가상환경을 활성화하고 실행합니다. 얼굴 위치를 찾으며 캐릭터 이름을 분류하거나 랜드마크를 추정하지 않습니다.

### 이미지 한 장에서 얼굴 찾기

학습된 가중치가 있으면 데이터셋을 받지 않고 바로 실행할 수 있습니다.

```bash
python -m character_detector.detect_image --image "character.png" --show
```

기본 가중치는 `pt/character_detector/`에서 버전 번호가 가장 큰 파일입니다.
특정 모델을 사용하려면 `--weights ./pt/character_detector/character_detector_v1.pt`를 추가하세요.
결과는 `results/character_detector/<이미지 이름>/`에 저장됩니다. 같은 이름으로 다시 실행하면 새 폴더를 만듭니다.

- `detected.png`에 검출한 얼굴 위치와 점수를 표시합니다.
- `face_01.png`, `face_02.png` 등에 점수순으로 얼굴을 저장합니다. 얼굴이 없으면 이 파일은 생성되지 않습니다.
- `faces.json`의 `box`는 EXIF 방향을 반영한 원본 이미지 기준 픽셀 좌표 `[left, top, right, bottom]`입니다. 오른쪽과 아래쪽 경계는 포함하지 않습니다.
- 기본 추론은 한 이미지를 160, 256, 384, 640픽셀로 각각 처리합니다. 해상도별 중복 후보를 제거한 후 겹치는 박스의 좌표를 점수에 따라 가중 평균합니다. `--threshold`의 기본값은 0.625입니다.
- `--fast`는 256픽셀 한 번만 추론하며 기본 기준은 0.55입니다. 두 모드 모두 기준을 낮추면 더 많은 후보를 남깁니다. 검출 점수는 신원 일치 확률을 의미하지 않습니다.

### 데이터 준비와 학습

```bash
python scripts/download_data.py --character-face
python -m character_detector.prepare_dataset
python -m character_detector.prepare_dataset --split valid --unlabeled
python -m character_detector.train --epochs 10
python -m character_detector.test_model
python -m character_detector.test_model --no-gui --split valid --threshold 0.25 0.35 0.45 0.55
python -m character_detector.test_model --no-gui --split test
python -m unittest character_detector.test_pipeline
```

`prepare_dataset`은 원본 이미지에 COCO 정답 박스를 초록색으로 표시합니다. 기본은 학습셋이며 `--split valid` 또는 `--split test`로 바꿀 수 있습니다. `--unlabeled`는 라벨이 없는 이미지만 표시하고 `--no-gui`는 통계만 출력합니다. 창에서 A로 이전, D 또는 Space로 다음, Q 또는 Esc로 종료합니다.

`python -m character_detector.test_model`을 실행하면 테스트 이미지를 한 장씩 추론해 초록색 정답과 빨간색 예측 박스, 검출 점수를 함께 표시합니다. G로 정답을 숨기거나 다시 표시합니다. `--weights`와 `--threshold`로 모델과 검출 기준을 고를 수 있습니다. 창 없이 전체 수치만 평가하려면 `--no-gui`를 추가하세요.

[Anime Face Detection v1.4-raw COCO](https://huggingface.co/datasets/deepghs/anime_face_detection) ZIP의 SHA-256을 확인한 뒤 `Data/CharacterFace/`에 풉니다. 학습 4,266장, 검증 1,217장, 테스트 622장입니다. 압축을 푼 파일이 손상된 경우 `--force`로 다시 받습니다.
배포 페이지는 MIT, ZIP의 `README.dataset.txt`는 CC BY 4.0으로 표기가 다릅니다. 원본 출처는 [Roboflow anime_face_detection](https://universe.roboflow.com/narugo1992-ynxbj/anime_face_detection)입니다. 원본 이미지의 이용 조건은 별도로 확인하세요.

기존 `face_detector`의 네트워크 구조를 사용하고 가중치는 처음부터 학습합니다. 이미지 비율을 유지해 256×256으로 패딩하고 32×32 격자에 여러 얼굴의 중심과 크기를 할당합니다. 겹치는 후보는 NMS로 제거합니다. 검증 손실이 개선될 때 해당 실행의 가중치를 갱신합니다. 평가에서는 점수가 높은 순서로 IoU 0.5 이상인 정답과 일대일 매칭해 정밀도, 재현율, F1을 계산합니다.

학습 기본값은 30에폭, 배치 32, 작업자 2개입니다. 메모리가 부족하면 `--batch-size 8 --num-workers 0`을 사용하세요. 새 가중치는 학습 실행마다 별도 버전으로 저장됩니다.

### 캐릭터 모델 추가 학습과 성능 비교

v2는 원본 데이터로 학습한 v1을 불러와 정리된 학습 이미지 2,014장으로 8에폭 추가 학습했습니다. `--scale-augment`는 이미지와 박스를 함께 확대·축소하고 위치를 바꿉니다. `--init-weights`는 모델 파라미터만 불러오며 학습률 스케줄과 옵티마이저는 새로 시작합니다.

```bash
python -m character_detector.train --init-weights pt/character_detector/character_detector_v1.pt --scale-augment --lr 0.0002 --epochs 8 --batch-size 16 --num-workers 1
python -m character_detector.test_model --no-gui --weights pt/character_detector/character_detector_v1.pt --fast
python -m character_detector.test_model --no-gui --weights pt/character_detector/character_detector_v2.pt
```

검증 560장에서 조합을 선택하고 정리된 테스트 297장(얼굴 952개)에서 비교했습니다. 작은 얼굴은 원본의 긴 변을 256픽셀로 맞췄을 때 박스 면적의 제곱근이 16픽셀 이하인 경우입니다. 시간은 Windows RTX 4070 Ti SUPER, 배치 4에서 모델 로딩을 제외한 전체 평가 1회 기준입니다.

| 모델 | 정밀도 | 재현율 | F1 | 작은 얼굴 검출 | 시간 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 단일 해상도 | 82.40% | 69.85% | 75.61% | 120/296 | 2.69초 |
| v2 단일 해상도 | 87.30% | 69.33% | 77.28% | 105/296 | 2.39초 |
| v2 다중 해상도 | 89.73% | 81.72% | 85.54% | 199/296 | 8.94초 |

## 학습 성능 옵션

CUDA 학습은 기본으로 혼합 정밀도(AMP)를 사용합니다. 손실 계산과 검증은 FP32로 유지합니다.
사람 얼굴 검출과 랜드마크는 작업자 1개, 캐릭터 얼굴 검출은 2개가 기본으로 다음 배치를 준비합니다. 검증은 메인 스레드에서 진행합니다.
Windows는 공유 메모리 할당 오류(1455)를 줄이기 위해 같은 프로세스의 스레드를 사용합니다.
다른 운영체제에서는 PyTorch의 작업자 프로세스를 에폭 사이에도 유지합니다.

- `--num-workers`로 작업자 수를 지정합니다. 동시에 학습할 때는 모델마다 별도로 적용됩니다.
- 메모리가 부족하면 `--num-workers 0`으로 별도 작업자를 끄세요.
- `--no-amp`를 추가하면 CUDA에서도 FP32로 학습합니다. CPU와 MPS에서는 AMP를 사용하지 않습니다.

## 가중치 저장

학습을 시작하면 프로젝트의 `pt/` 아래에 해당 모델의 폴더를 만들거나 기존 폴더를 사용합니다.

| 모델 | 첫 학습의 기본 저장 경로 |
| --- | --- |
| 얼굴 검출 | `pt/face_detector/face_detector_v1.pt` |
| 랜드마크 | `pt/face_landmark/face_landmark_v1.pt` |
| 캐릭터 얼굴 검출 | `pt/character_detector/character_detector_v1.pt` |

새 학습은 해당 폴더의 가장 높은 버전 번호에 1을 더합니다. 한 번의 학습에서는 검증 성능이 개선될 때 같은 파일을 갱신합니다.
`--out`으로 파일 경로를 직접 지정할 수도 있습니다. 얼굴 검증과 웹캠은 새 폴더에 가중치가 없으면 기존 `face_detector/` 폴더를 확인합니다.
