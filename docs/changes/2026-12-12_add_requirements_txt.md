# 2026-12-12: 패키지 일괄 설치용 `requirements.txt` 추가

- **상태**: 적용 완료

## 1. 왜 바꾸는가 (Why)

다른 PC(Windows/Linux/Mac)에서 가상환경(`.venv`)을 새로 만들 때 필요한 패키지 5개를 매번 수동으로 입력하지 않고 `pip install -r requirements.txt` 한 줄로 설치할 수 있도록 한다.

## 2. 어디에 바꾸는가 (Where)

- `face_avatar/requirements.txt` (신규 파일)

## 3. 무엇을 바꾸는가 (What)

- `face_detector` 및 `face_landmark` 실행에 필요한 최소 패키지(`torch`, `torchvision`, `pillow`, `opencv-python`, `numpy`) 명시
- 상단 주석에 Mac(기본) 및 Windows NVIDIA GPU(CUDA) 설치 명령 안내 포함

## 4. 영향 및 리스크

- 기존 코드 동작에는 영향이 없다.
- Windows CUDA 환경에서 `--extra-index-url`로 설치했을 때 간혹 PyPI의 CPU용 `torch`가 먼저 잡히는 경우가 있으므로, 설치 후 `torch.cuda.is_available()` 확인이 필요하다.

## 5. 사용 개념 설명 (한글)

- **`requirements.txt`**: 파이썬 프로젝트가 의존하는 외부 라이브러리 목록을 적어두는 표준 텍스트 파일이다. `.venv` 폴더 자체는 OS마다 달라 Git에 올리지 않고, 대신 `requirements.txt`만 올려 다른 컴퓨터에서 동일한 환경을 재현한다.
