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
├── scripts/
│   └── download_data.py  # WFLW / WIDER FACE 자동 다운로드 스크립트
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

## 학습 성능 옵션

CUDA 학습은 기본으로 혼합 정밀도(AMP)를 사용합니다. 손실 계산과 검증은 FP32로 유지합니다.
학습 중 작업자 1개가 기본으로 다음 배치를 준비합니다. 검증은 메인 스레드에서 진행합니다.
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

새 학습은 해당 폴더의 가장 높은 버전 번호에 1을 더합니다. 한 번의 학습에서는 검증 성능이 개선될 때 같은 파일을 갱신합니다.
`--out`으로 파일 경로를 직접 지정할 수도 있습니다. 얼굴 검증과 웹캠은 새 폴더에 가중치가 없으면 기존 `face_detector/` 폴더를 확인합니다.
