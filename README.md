# face_avatar

웹캠에서 사람의 얼굴을 검출하고 98점 랜드마크를 추출해 2D/3D 아바타로 변환하기 위한 프로젝트입니다. 사전학습 모델 없이 PyTorch로 처음부터 직접 구현·학습합니다.

## 개발 환경 (기준 버전)

| 항목 | 버전 / 사양 |
| :--- | :--- |
| **OS** | macOS (`Darwin arm64`, Apple Silicon) |
| **Python** | `3.12.16` (`face_avatar/.venv`) |
| **PyTorch (`torch`)** | `2.15.0` |
| **torchvision** | `0.29.2` |
| **OpenCV (`opencv-python`)** | `5.1.0` |
| **Pillow** | `13.0.0` |
| **NumPy** | `2.5.5` |
| **가속 장치** | `CUDA` → `MPS (Apple Silicon)` → `CPU` 자동 선택 |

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

# Mac / 일반 환경
pip install -r requirements.txt

# Windows NVIDIA GPU (CUDA 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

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
```
