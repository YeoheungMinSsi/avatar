# face_avatar

사용자가 선택한 캐릭터 한 장에 웹캠 속 사람의 표정과 머리 움직임을 연결하는 프로젝트입니다. 캐릭터의 눈·입·머리 영역은 이미지를 열 때 추출하고, 매 프레임 사람 얼굴에서 구한 표정과 자세로 캐릭터를 움직여 합성합니다. 각 검출·추정·분할 모델은 PyTorch로 직접 학습합니다.

[설치 방법](#설치-방법) · [웹캠 실행](#웹캠에서-내-얼굴을-캐릭터로-바꾸기) · [눈·입 학습](#눈과-입-표정-보정-모델) · [작업별 기록](docs/README.md) · [개발 규칙](AGENTS.md)

실행 위치는 `face/avatar`입니다. Windows에서는 [RunAvatar.cmd](RunAvatar.cmd)를 더블클릭하고, macOS에서는 `bash RunAvatar.command`를 실행하면 됩니다. 두 실행 파일은 프로젝트의 `.venv`를 사용합니다. 이미 가상환경을 활성화했다면 `python -m avatar_live.app`으로 같은 창을 열 수 있습니다. Git에는 모델과 학습 데이터가 포함되지 않으므로 처음 설치할 때는 아래 모델별 절에 따라 학습하거나 기존 `pt/` 폴더를 가져오세요.

[avatar 저장소](https://github.com/YeoheungMinSsi/avatar)는 단독으로 사용할 수 있습니다. 상위 `cv` 프로젝트에서는 `face/avatar`가 별도 Git 저장소입니다. [하위 저장소 복제와 버전 관리](docs/changes/2026-12-14_avatar_submodule.md)를 참고하세요.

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
├── character_landmark/ # 캐릭터 얼굴 98점 학습, 평가, 덧니 후보 추출 (28·58점 호환)
├── character_segmentation/ # 캐릭터 얼굴·입·머리 분할, 부위별 원본 RGBA와 가변 길이 윤곽 추출
├── character_expression/ # 합성 표정 쌍, 눈·입 윤곽과 획 학습, 비교 영상
├── avatar_live/        # 선택한 캐릭터 얼굴을 웹캠·영상 속 얼굴에 합성하고 표정 연결
├── RunAvatar.cmd        # Windows 실행
├── RunAvatar.command    # macOS 실행
├── scripts/
│   └── download_data.py  # WFLW / WIDER FACE / Anime Face Detection 다운로드
├── docs/changes/       # 작업별 변경 내용, 재현 명령과 검증 결과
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

## 웹캠에서 내 얼굴을 캐릭터로 바꾸기

### 데스크톱 앱으로 시작하기

| 환경 | 실행 방법 |
| --- | --- |
| Windows | [RunAvatar.cmd](RunAvatar.cmd)를 더블클릭하거나 PowerShell에서 `.\RunAvatar.cmd` 실행 |
| macOS | 터미널에서 `bash RunAvatar.command` 실행 |
| 가상환경 활성화 후 공통 | `python -m avatar_live.app` 실행 |

1. **이미지 선택**에서 캐릭터 사진을 고릅니다. 준비된 그림이 없으면 **예제 캐릭터 사용**을 누르세요. 기본값으로 검출 점수가 가장 높은 한 명을 선택합니다. 다인 이미지이거나 자동 검출이 어려우면 **이미지에서 얼굴 직접 지정**을 체크한 뒤 파일을 다시 선택하고 이마부터 턱까지 드래그해 적용하세요.
2. **웹캠 시작**을 누릅니다. 0번 카메라가 열리지 않으면 웹캠 번호를 바꿔 보세요. 눈을 뜨고 입을 다문 정면 표정으로 15프레임 동안 기준을 잡습니다. **정면 다시 맞추기**로 다시 측정할 수 있습니다.
3. **얼굴 탐지** 화면에는 원본과 사람 얼굴의 98점이 표시됩니다. **캐릭터 합성**은 웹캠 배경 위에 선택한 캐릭터를 입히고 **캐릭터만**은 캐릭터만 표시합니다. 합성 크기는 85~145% 사이에서 조절할 수 있습니다. 기본값은 106%입니다.
4. **웹캠 중지**를 누르면 캐릭터 이미지 분석 중에도 카메라를 해제할 수 있습니다. 중지 후 분석이 끝나면 새 캐릭터만 준비되고 웹캠은 꺼진 상태로 유지됩니다. 추적 모델을 불러오다가 창을 닫으면 카메라를 열지 않습니다. 웹캠 영상은 녹화하지 않으며 캐릭터 분석용 임시 파일은 처리 후 정리합니다.

**캐릭터 이미지 형식**　JPG·JPEG·JFIF, PNG·APNG, WebP, GIF, BMP, TIFF, HEIC·HEIF, AVIF, JPEG 2000, ICO, TGA를 선택할 수 있습니다. 움짤과 여러 페이지 파일은 처음 열리는 화면 한 장만 사용합니다. 회전 정보는 자동 반영하고 투명한 영역은 얼굴 분석과 직접 지정 화면에서 회색으로 표시합니다. 파일이 목록에 없으면 **모든 파일**로 바꿔 보세요. 실제로 열 수 있는지는 파일 내용과 설치된 디코더에 따라 달라집니다.

기존 가상환경에 새 이미지 지원을 추가하려면 `python -m pip install "pillow>=11.3" "pillow-heif>=1.0"`을 실행하고 앱을 다시 여세요. 새로 설치할 때는 `requirements.txt`에 포함돼 있습니다. [지원 확장자와 검증 결과](docs/changes/2026-12-14_character_image_formats.md)

웹캠을 먼저 시작하면 원본 얼굴 탐지부터 진행합니다. 이미지가 준비되는 즉시 합성으로 전환합니다. 실행 중 캐릭터를 바꿀 수 있고 취소하거나 실패해도 기존 캐릭터가 유지됩니다. 준비 중에는 프레임 갱신이 잠시 멈춥니다. 머리카락이나 다른 사람의 얼굴이 노출될 수 있으므로 화면을 공유하기 전에 확인하세요.

합성 화면에서 추적이 잠시 끊기면 이전 합성 화면을 실제로 표시할 때만 유지 안내가 나옵니다. 화면 전환 직후처럼 이전 합성 화면이 없거나 해상도가 바뀌면 바로 흐리게 표시하고 **화면 흐림**이라고 안내합니다. 캐릭터만 보는 화면에서는 직전 표정의 유지 여부를 안내합니다.

앱은 Python의 Tkinter와 Pillow를 사용합니다. `python -c "import tkinter; from PIL import ImageTk"`로 확인할 수 있습니다. Tkinter가 없으면 사용 중인 Python에 맞는 Tk 지원을 설치하거나 아래의 `--image` 방식으로 실행하세요. 가중치와 장치 선택은 [필요한 파일과 옵션](#필요한-파일과-옵션)을 따릅니다. 추가 설정, 녹화, 배경 지정은 기존 명령줄 실행을 사용하세요.

웹캠과 모델 가중치 없이 `python -m unittest avatar_live.test_app avatar_live.test_session`으로 시작·중지, 이미지 교체와 화면 안내를 검사합니다. [14단계 앱 구현](docs/changes/2026-12-14_desktop_app.md) · [15단계 카메라 제어 및 화면 안내](docs/changes/2026-12-14_app_lifecycle.md) · [후속 작업 메모](docs/README.md#후속-작업-메모)

### 기존 명령줄로 바로 실행하기

`face/avatar`에서 가상환경을 활성화한 뒤 실행합니다. Windows PowerShell과 macOS 터미널에서 같은 명령을 사용합니다.

```bash
python -m avatar_live
```

1. 파일 선택창에서 눈과 입이 선명한 정면 캐릭터 이미지 한 장을 선택합니다. 선택을 취소하면 카메라를 열지 않고 종료합니다.
2. 캐릭터 얼굴 검출과 분할이 끝나면 웹캠이 열립니다. 처음 15개의 유효한 프레임 동안 정면을 보고 눈을 뜬 채 입을 편하게 다뭅니다.
3. 기본 화면에서는 **캐릭터의 머리카락과 귀 주변, 턱선을 포함한 머리 전체**가 움직입니다. 캐릭터 원래의 눈 크기와 얼굴 비율을 유지하면서 위치·크기·기울기와 눈·입·눈썹 움직임을 따라갑니다. 정수리와 양쪽 귀, 턱까지 화면 안에 들어온 캐릭터 이미지가 적합합니다.

기본으로 검출 점수가 가장 높은 캐릭터 한 명을 사용합니다. 자동 검출이 실패하면 그림에서 얼굴을 드래그하고 Enter로 확정하거나 C로 취소합니다. 여러 명이 그려진 그림에서는 `python -m avatar_live --pick-face`로 처음부터 직접 지정할 수 있습니다. 파일 선택창은 Python의 Tkinter를 사용합니다. 해당 모듈이 없는 환경에서는 `python -m avatar_live --image "character.png"`로 경로를 지정하세요.

| 키 | 동작 |
| --- | --- |
| I | 실행 중 이미지 변경. 새 그림을 선택하는 동안 처리가 일시 정지되며 취소하거나 불러오지 못하면 기존 캐릭터 유지 |
| B | 고정 웹캠에서 사람이 화면 밖으로 나간 뒤 빈 배경을 기억하거나 해제. 머리 전체 합성에서만 사용 |
| + / - | 얼굴 크기를 0.03씩 조절. 시작값은 `--face-scale 1.06`, 범위는 0.85~1.45 |
| C | 현재 무표정 기준 다시 측정 |
| H | 아바타 단독 화면과 합성 화면 전환 |
| D | 사람 얼굴 98점과 아바타를 나란히 보는 비교 화면과 합성 화면 전환. 비교 화면에는 원본 얼굴이 보임 |
| Q / Esc | 종료하고 카메라 해제 |

한 사람의 얼굴을 대상으로 합니다. 합성 모드에서 추적을 잠시 놓치면 직전 합성 화면을 유지하고, 기본 120ms가 지나면 전체 화면을 흐립니다. 얼굴이 다시 잡히면 합성을 재개합니다. 손으로 얼굴을 가리거나 옆으로 크게 돌리면 경계가 어긋날 수 있고, 여러 사람이 있으면 다른 얼굴로 전환될 수 있습니다. 신원 가림을 보장하지 않습니다.

실제 머리카락이 밖으로 보이면 먼저 +로 크기를 조절합니다. 배경과 카메라가 고정되어 있다면 화면에서 벗어나 B를 눌러 빈 프레임을 기억시킵니다. 합성할 때 머리 주변만 이 배경으로 채웁니다. 배경은 실행 중 메모리에만 남고 B를 다시 누르거나 종료하면 해제됩니다. 긴 머리 전체를 제거할 수는 없으며 카메라나 주변 물체가 움직이면 경계가 어긋날 수 있습니다. 이때 B로 해제한 뒤 다시 지정합니다.

| 실행 목적 | 명령 |
| --- | --- |
| 카메라 없이 6초 동안 동작 점검 | `python -m avatar_live --image "character.png" --demo` |
| 카메라 없이 표정 추출부터 회전까지 12초 점검 | `python -m avatar_live --image "character.png" --demo-expressions` |
| 98점 눈·입 곡선을 끄고 기존 렌더러로 비교 | `python -m avatar_live --no-blendshapes` |
| 앞머리·귀 등의 깊이 분리 끄기 | `python -m avatar_live --no-depth-layers` |
| 이전의 얼굴 안쪽만 바꾸는 방식 사용 | `python -m avatar_live --face-only` |
| 머리카락에 추가한 관성 움직임 끄기 | `python -m avatar_live --no-hair-motion` |
| 같은 98점으로 메시 변형만 끄기 | `python -m avatar_live --no-mesh` |
| 이전 58점 모델로 실행 | `python -m avatar_live --landmark-weights pt/character_landmark/character_landmark_v2.pt` |
| 첫 캐릭터의 메시 그림과 좌표 저장 | `python -m avatar_live --mesh-out results/avatar_live/mesh_check` |
| 원본에 없는 치열에 상어 이빨 사용 | `python -m avatar_live --image "character.png" --teeth-style shark --tooth-count 9` |
| 입을 벌린 같은 캐릭터 이미지 참고 | `python -m avatar_live --image "closed.png" --reference "open.png"` |
| 캐릭터 검출이 실패했을 때 얼굴 경계 지정 | `python -m avatar_live --image "character.png" --box 100 80 360 330` |
| 기존 분할 결과 사용 | `python -m avatar_live --layers "results/character_segmentation/images/character/layers.json"` |
| 웹캠 배경과 몸을 포함한 합성 영상을 저장 | `python -m avatar_live --image "character.png" --composite-output "swap.mp4"` |
| 사람 동영상을 배경 그대로 얼굴만 교체 | `python -m avatar_live --image "character.png" --video "person.mp4" --no-gui --composite-output "swap.mp4"` |
| 사람 동영상을 입력하고 아바타만 저장 | `python -m avatar_live --image "character.png" --video "person.mp4" --no-gui --output "avatar.mp4"` |

직접 만든 테스트 도안으로 동작을 확인할 수도 있습니다. 첫 명령은 같은 이름의 기존 파일을 보존합니다.

```bash
python -m avatar_live.sample
python -m avatar_live --image results/avatar_live/sample.png --demo --teeth-style shark
```

### 필요한 파일과 옵션

- 이미지 선택 시 캐릭터 검출·랜드마크 추정·얼굴 분할·입 분할·머리 분할의 최신 가중치 다섯 개를 선택합니다. 캐릭터가 바뀔 때만 실행합니다. 머리 분할 가중치가 없으면 안내 후 기존 얼굴 합성으로 실행합니다. `--head-weights`로 머리 모델을 고정할 수도 있습니다.
- `--layers`는 이미 추출한 마스크를 읽습니다. 머리 영역이 없는 예전 분할 파일에 한해서는 머리 분할 가중치가 있으면 메모리에서 추가로 계산합니다. 원본을 옮겼으면 `--source-image`로 같은 크기의 원본을 지정하고 다인 사진의 경우 `--face 2`처럼 얼굴 번호를 고릅니다. 기본값은 1입니다.
- 웹캠과 영상은 최신 사람 검출·98점 가중치를 추가로 사용합니다. 장치는 CUDA, MPS, CPU 순서로 선택합니다. 기존 `face_detector.detect_webcam`도 Windows에서 CUDA를 건너뛰던 부분을 수정했습니다. `--human-detector`와 `--human-landmark`로 가중치를 고정할 수 있습니다. `--demo`와 `--demo-expressions`는 사람 모델과 카메라를 모두 생략합니다.
- `--camera 0`이 기본입니다. 웹캠만 좌우 반전하며 `--no-flip`으로 끕니다. 카메라가 열리지 않으면 카메라 번호와 운영체제의 카메라 권한, 다른 앱의 사용 여부를 확인합니다. `--avatar-only`는 아바타 단독 화면, `--debug`는 비교 화면에서 시작합니다.
- `--threshold 0.45`는 사람 얼굴 검출 기준입니다. `--calibration 15`는 정면 기준을 잡는 프레임 수입니다. 처음에 눈을 뜨고 입을 다문 채 정면을 보세요. C 키로 기준과 이전 합성 화면을 초기화할 수 있습니다.
- `--hold-ms 120`은 추적을 놓쳤을 때 직전 합성 화면을 유지할 시간입니다. 120ms에 도달하면 화면을 흐리고 표정은 중립으로 돌아갑니다. `--hold-ms 0`으로 바로 흐리게 할 수 있습니다. 허용 범위는 0~500ms입니다.
- `--smooth 0.55`를 기본으로 정지 중에는 작은 떨림을 더 줄이고, 발음·눈 깜빡임·머리 이동이 빠르면 새 값을 빨리 반영합니다. `--no-adaptive`로 표정에만 기존 고정 비율을 사용합니다. `--smooth 0`은 검출 박스·합성 위치·표정의 시간 보정을 끕니다. 추적 누락과 회전 제한은 별도로 유지됩니다.
- `--pose-limits 35 25 35`는 정면 기준 좌우·상하·기울기 한계입니다. 한 축이라도 한계에 닿으면 마지막으로 안정된 표정과 얼굴 형태를 유지하고 눈 중심 위치만 따라갑니다. 세 축 모두 한계에서 5도 넘게 안쪽으로 들어오면 다시 움직입니다. 축별 6~60도를 지정할 수 있으며 절대 각도에도 별도 상한이 있습니다.
- `--nose auto`는 기준 자세 대비 좌우 또는 상하 회전이 10도에서 코를 약하게 표시하기 시작하고 15도까지 점점 진하게 만듭니다. 작은 코 획을 분리할 수 있으면 원본을 복원하고, 없으면 간단한 코 선을 그립니다. 원본의 큰 코나 그림자는 남을 수 있습니다. `--nose hide`와 `--nose show`로 제어할 수 있습니다.
- 기본적으로 영상은 녹화하지 않습니다. `--composite-output`은 웹캠 배경·몸·주변 사람이 포함된 합성 영상을 입력 크기로 저장합니다. `--output`은 정사각형 아바타만 저장합니다. 두 옵션은 동시에 사용할 수 없으며 새 MP4 경로를 지정해야 합니다. 실행 중 H 또는 D로 표시 화면을 바꿔도 녹화 대상은 유지됩니다. 오디오와 상태 문구는 저장하지 않습니다.
- `--size 512`는 캐릭터 렌더링 해상도와 아바타 단독 출력의 한 변입니다. 128~1536 사이의 짝수를 지정합니다. `--frames`는 최대 처리 프레임 수입니다. `--no-gui`는 `--image` 또는 `--layers`가 필요합니다. 창 없이 웹캠을 실행할 때는 종료할 프레임 수도 지정합니다.

### 얼굴 추적과 표정 안정화 확인

기존 실행 명령에 10·12·13단계가 기본 적용됩니다. 기본값과 비교하려면 같은 영상을 `--video`로 넣고 옵션을 하나씩 바꾸세요.

```bash
python -m avatar_live
python -m avatar_live --no-adaptive --hold-ms 0
python -m avatar_live --pose-limits 30 20 30
python -m avatar_live.check_stability
python -m unittest avatar_live.test_stability
```

마지막 두 명령은 카메라 없이 실행합니다. 30fps에서 가상 98점에 표준편차 0.26픽셀의 잡음을 더했을 때, 고정 비율 대비 입 벌림 값의 프레임 간 평균 절대 변화가 73.6% 줄었습니다. 실제 카메라에서의 감소율은 조명과 얼굴 크기에 따라 달라질 수 있습니다. [추적 유지](docs/changes/2026-12-14_tracking_hold.md) · [표정 측정 조건](docs/changes/2026-12-14_adaptive_motion.md) · [회전 제한](docs/changes/2026-12-14_pose_guard.md)

### 표정 전달 방식과 한계

```mermaid
flowchart LR
    A[캐릭터 이미지] --> B[캐릭터 검출과 98점 추정]
    B --> C[부위 분할과 98점 기준 곡선·메시]
    D[웹캠 또는 영상] --> E[사람 검출과 WFLW 98점 추정]
    E --> F[정면 보정과 표정·시선·자세 27개 값]
    C --> G[블렌드셰이프와 눈·입 학습 보정]
    F --> G
    G --> H[메시 변형과 깊이별 회전과 원본 영상 합성]
```

사람과 캐릭터의 98점 순서는 서로 다릅니다. 사람의 표정 변화량을 기준으로 캐릭터의 눈·입·눈썹과 주변 피부, 턱을 함께 움직입니다. 캐릭터를 선택할 때 삼각형 연결과 보간 계수를 한 번 계산합니다. 눈을 감을 때 눈동자를 가리고 입이 열릴 때 치열을 그리는 처리는 분리해 유지합니다. 메시 변형은 머리 전체와 `--face-only` 두 모드에 적용됩니다.

캐릭터가 98점이면 메시를 기본 사용합니다. 58점 모델 또는 58점 `layers.json`은 기존 눈·입 렌더러를 사용하며 삼각형 메시를 생략합니다. 98점을 쓰려면 v3 가중치를 준비하고 원본을 `--image`로 다시 여세요. `--no-mesh`는 98점을 유지하고 메시 변형만 끕니다. `--mesh-out`은 98점 사용 시 새 폴더에 `mesh.png`와 `mesh.json`을 저장합니다. 정렬된 캔버스 좌표이며 앞 98개는 얼굴, 이후는 고정점입니다. 겹친 점 일부는 삼각형에서 제외됩니다.

기존 방식은 사람의 턱과 눈·입 높이에 맞춰 캐릭터의 좌우 폭과 길이를 바꾸면서 눈과 턱의 비율도 달라졌습니다. 머리 전체 합성은 사람의 98점에서 위치와 회전, 전체 크기를 얻고 캐릭터에는 가로·세로에 같은 배율을 적용합니다. 캐릭터의 머리와 얼굴에 볼록한 깊이 분포를 가정하고 회전에 따라 가까운 면과 먼 면의 원근감을 다르게 표현합니다. 움직임에 따라 옆머리 끝이 살짝 뒤따라오고 정지하면 제자리로 돌아옵니다. 턱 아래에는 접촉 그림자를 넣고 피부색에 가까운 부분에서 목과 그림의 색 차이를 줄입니다.

`--face-only`는 이전처럼 사람의 턱과 눈·입 위치에 맞추고 이마를 타원으로 연결합니다. 머리 윗부분이 잘린 이미지에서 사용할 수 있습니다. 두 방식 모두 원본 PNG의 투명도를 사용합니다. 머리 전체 모드의 단독 화면과 데모에서는 어두운 배경에 분리한 머리를 표시합니다.

**1단계 · 사람 표정 추출** — 무표정 15프레임의 중앙값을 기준으로 27개 제어값을 계산합니다. 눈 감김·크게 뜨기·찡그림, 시선, 눈썹 높이와 기울기, 양쪽 입꼬리, 입 너비·오므림·벌림, 위아래 입술, 턱, 볼과 머리 회전을 반영합니다. 볼 올림은 미소와 찡그림에서 추정합니다. 양눈을 감은 동안 마지막 시선을 유지합니다. 머리 각도는 눈 양쪽 끝과 코 주변 10점으로 추정합니다. 발화에 따라 턱이 움직여도 머리 전체 비율이 바뀌지 않게 합니다.

**2단계 · 캐릭터 블렌드셰이프** — 98점 모델을 사용할 때 기본으로 켜집니다. 눈마다 윤곽 12점과 홍채 5점, 입 바깥 12점과 안쪽 8점의 모양을 기준으로 여러 표정을 연속적으로 섞습니다. 치아는 원본·참고 그림·템플릿을 별도로 유지합니다. `--no-blendshapes`는 눈과 입에 기존 곡선을 사용합니다. 메시와 새 표정 추출은 유지됩니다.

**3단계 · 2.5D 머리 회전** — 머리 마스크에 피부와 머리카락이 있으면 얼굴·앞머리·뒷머리와 귀 주변의 움직임을 다르게 계산하고 먼 쪽 눈의 가로 폭을 줄입니다. 앞머리 위치는 마스크, 색과 눈높이로 추정합니다. 머리카락과 피부색이 비슷하거나 옆얼굴인 경우 경계가 어긋날 수 있습니다. `--no-depth-layers`는 단일 깊이 표면을 사용합니다. `--face-only`에서는 머리 깊이 분리를 사용하지 않습니다.

**비교 방법** — 같은 `layers.json`과 `--demo-expressions`로 실행하고 원하는 옵션만 바꾸세요. 기존 `--demo`는 표정값을 직접 입력합니다. 새 데모는 합성한 사람 좌표 360프레임을 표정 추출기부터 통과시켜 눈 감기, 윙크, 좌우 미소, 입 늘리기·오므리기·벌리기, 좌우 회전을 순서대로 보여 줍니다. 12초 데모의 첫 구간은 기본값 `--calibration 15`에 맞췄습니다. `--output`에는 새 MP4 파일을 지정합니다.

```bash
python -m avatar_live --image results/avatar_live/sample.png --demo-expressions --teeth-style shark --no-gui --output results/avatar_live/expressions_check.mp4
```

1~3단계만 비교하려면 `--expression-mode off`를 추가합니다. [표정과 자세](docs/changes/2026-12-14_motion_controls.md) · [98점 블렌드셰이프](docs/changes/2026-12-14_blendshapes.md) · [2.5D 회전과 비교 검증](docs/changes/2026-12-14_depth_layers.md)

눈·눈썹에는 분리한 원본 픽셀을 사용합니다. 입술 선과 입안·혀는 원본 모양과 색을 참고해 2D로 표현하며 정보가 없으면 기본 색을 사용합니다. 치아는 원본을 기준으로 하고 상어 이빨로 확인한 줄은 아래의 자동 개수 계산을 적용합니다. 기본 설정은 보이지 않는 치아를 생성하지 않습니다. 얼굴 부위별 깊이를 근사해 정면 근처의 회전과 턱 움직임을 표현합니다. 옆얼굴이나 가려진 부분을 3D로 복원하는 기능은 없습니다.

분리가 어려운 눈·눈썹·입은 고정하고 시작할 때 안내합니다. 눈을 다 감은 원화, 옆얼굴, 머리카락에 가린 눈, 작은 얼굴과 복잡한 배경은 경계가 남거나 일그러질 수 있습니다. 이런 경우 아래의 분할 수정 기능으로 잘못 잡힌 부분을 고칩니다.

### 치아 종류와 입 벌림

`python -m avatar_live`에서 캐릭터 이미지를 선택하면 기본값 `--teeth-style auto`가 적용됩니다. 추가 학습은 필요하지 않습니다. 처음 그림을 열 때 윗니와 아랫니를 따로 분석합니다. 일반 치아와 한쪽·양쪽 덧니, 판단하기 어려운 치열에는 분리한 원본을 사용합니다. 기본 설정에서 입을 다물었거나 치아가 보이지 않으면 새 치아를 그리지 않습니다.

치아 끝을 세기 어려워도 충분히 밝고 넓은 치열에서는 열별 두께가 일정한 간격으로 반복되는지 한 번 더 확인합니다. 이 보조 판정은 입 너비가 40픽셀 이상이고 일반 또는 불명확으로 분류된 줄에만 적용합니다. `layers.json`에 `evidence=periodicity`로 표시하고 개별 끝점은 비워 둡니다. 치아를 원본 그대로 쓰려면 `--teeth-style preserve`를 사용하세요.

**상어 이빨로 확인한 줄**은 원본 색을 쓰고 개수를 입 너비에 맞춥니다. 입꼬리 사이 거리를 턱 좌우 끝 사이 거리로 나눠 해상도 영향을 줄입니다. [검수한 표본](character_segmentation/teeth_samples.json) 4장의 평균은 한 줄 5개, 얼굴 대비 입 너비 29.38%입니다. 개수는 `반올림(5 × 캐릭터의 상대 입 너비 ÷ 0.29380143)`으로 계산하고 3~30개로 제한합니다. 예를 들어 입 너비가 얼굴의 36%면 6개입니다. 그림을 불러올 때만 계산하므로 발화 중에는 개수가 바뀌지 않습니다. 표본이 적어 실제 그림의 개수와 차이가 날 수 있습니다.

| 목적 | 실행 명령 |
| --- | --- |
| 자동 분류와 계산 | `python -m avatar_live --image "character.png"` |
| 원본 모양과 개수 유지 | `python -m avatar_live --image "character.png" --teeth-style preserve` |
| 자동으로 감지된 상어 이빨의 개수 지정 | `python -m avatar_live --image "character.png" --tooth-count 8` |
| 입을 다문 원화에 같은 캐릭터의 표정 참고 | `python -m avatar_live --image "closed.png" --reference "open.png"` |
| 별도 검수 표본 사용 | `python -m avatar_live --image "character.png" --teeth-samples "samples.json"` |

웹캠에서는 윗입술과 아랫입술 안쪽의 세 지점씩을 비교해 무표정 대비 벌림을 계산합니다. 10% 이하면 치아를 숨기고 그 위에서는 윗니·아랫니 노출량을 따로 보간합니다. 미소와 윗입술 상승은 윗니에, 아랫입술 하강은 아랫니에 반영하며 입을 오므리면 두 줄 모두 덜 보입니다. `preserve`로도 입술에 의한 가림은 적용됩니다. 기존 `--layers`는 저장된 치열을 사용하므로 새 자동 분류를 적용하려면 원본을 `--image`로 다시 여세요.

카메라 없이 동작을 확인할 수 있습니다. 첫 명령으로 만든 도안에는 상어 이빨이 그려져 있습니다. 두 번째 명령에서는 치아 종류를 지정하지 않습니다. 출력 MP4에는 새 이름을 사용하세요.

```bash
python -m avatar_live.sample --mouth shark
python -m avatar_live --image results/avatar_live/sample_shark.png --demo-expressions --no-gui --output results/avatar_live/teeth_check.mp4
python -m unittest character_segmentation.test_teeth
python -m character_segmentation.test_model --task mouth --teeth --no-gui
```

마지막 명령에는 `Data/CharacterSegmentation/mouth_test.bin`이 필요합니다. v2에 좌우 반전 평균과 반복 무늬 판정을 적용한 합성 테스트 900장에서 상어 이빨 150장 중 127장(84.67%)을 찾았고 나머지 750장에서 상어 이빨 오탐은 0건이었습니다. 기존 v1과 이전 판정은 109장이었습니다. 같은 보조 판정을 적용하면 v1도 127장으로, 이 차이는 판정 방식에서 왔습니다. 실제 그림의 인식률은 따로 확인해야 합니다. [기존 치아 검수](docs/changes/2026-12-14_teeth_motion.md) · [분할 추가 학습과 비교](docs/changes/2026-12-14_segmentation_tuning.md)

### 상어 이빨 검수 자료

11단계에서 [Danbooru Face Crops 128](https://huggingface.co/datasets/nikhilr01/danbooru-face-crops-128)의 일반 등급과 태그를 확인하고 선정적인 태그를 제외했습니다. 입 부분 후보 154개를 확대 검수해 뾰족한 치아가 반복되는 42개를 `Data/CharacterSegmentation/shark_real/`에 저장했습니다. `review/sheet_0.png`로 검수 결과를 볼 수 있습니다. 원본 이미지와 검수 결과물은 Git에서 제외합니다.

다른 컴퓨터에서 [같은 표본을 내려받고 검수 목록으로 내보내는 방법](docs/changes/2026-12-14_shark_collection.md)을 참고하세요. 검수 표본은 치열 유형 확인용입니다. 개별 치아 수와 픽셀별 정답이 없어 위 4장의 평균이나 학습 가중치에는 반영하지 않았습니다.

## 눈과 입 표정 보정 모델

98점 캐릭터는 `python -m avatar_live` 실행 시 `--expression-mode auto`가 기본입니다. 이 PC에서는 `pt/character_expression/mlp_v1.pt`와 `student_v2.pt`를 불러옵니다. 새 그림을 열 때마다 다시 학습할 필요가 없습니다. 눈과 입이 움직일 때만 해당 부위를 묶어 처리하며 눈동자와 치아는 기존 레이어를 사용합니다.

| 선택 | 동작 |
| --- | --- |
| `auto` | 최신 MLP와 함께 `student` → `polish` → `ink` 순서로 각 종류의 최신 버전을 확인합니다. 학습에 사용한 MLP 파일명이 일치해야 합니다. 호환되는 획 모델이 없으면 MLP만 사용합니다. MLP도 없으면 기존 블렌드셰이프를 유지합니다. |
| `off` | 학습 보정만 끄고 1~3단계 결과를 확인합니다. |
| `mlp` | 눈꺼풀과 입술의 위아래 윤곽을 보정합니다. |
| `ink` / `polish` | MLP 위에 기본 U-Net 또는 추가 학습한 U-Net으로 획을 보정합니다. |
| `gan` | 판별기를 사용해 추가 학습한 U-Net을 수동 비교합니다. |
| `student` | MLP와 경량 모델을 직접 선택합니다. |

58점 또는 `--no-blendshapes`에서는 자동 보정을 생략합니다. 특정 모델을 명시하면 필요한 가중치나 98점이 없을 때 오류를 안내합니다. `--no-mesh`로 메시만 끌 수도 있습니다.

```bash
python -m avatar_live
python -m avatar_live --expression-mode off
python -m avatar_live --expression-mode polish
```

### 학습과 비교

이미 데이터가 있으면 준비 명령을 건너뜁니다. 기본 데이터는 `Data/CharacterExpression/pairs_v1/`입니다. 새 데이터는 `--data-root`로 빈 경로를 정해 준비·검수·학습·평가에 동일하게 지정합니다. 아래 순서에서 `gan`은 비교용 선택 단계입니다. 같은 순서로 Windows와 macOS에서 실행합니다. 각 학습 명령에서 `--epochs`, `--batch-size`, `--no-amp`를 사용할 수 있습니다. GPU가 없으면 학습 명령에 `--allow-cpu`를 추가합니다.

```bash
python -m character_expression.prepare_dataset
python -m character_expression.review
python -m character_expression.train --task mlp
python -m character_expression.train --task ink
python -m character_expression.train --task polish
python -m character_expression.train --task gan
python -m character_expression.train --task student
python -m character_expression.test_model --split valid
python -m character_expression.test_model
python -m unittest character_expression.test_pipeline
```

`mlp` 32, `ink` 10, `polish` 4, `gan` 4, `student` 48에포크가 기본입니다. `polish`와 `gan`은 동일한 `ink`에서 시작합니다. `student`는 `polish`를 교사로 사용합니다. 학습할 때 `--mlp`, `--base`, `--teacher`로 해당 초기 파일을 직접 지정할 수 있습니다. MLP 버전을 바꾸면 하위 모델도 그 MLP로 학습하세요. 모델별 로그는 `results/character_expression/training/`, 검수표와 평가 JSON은 `results/character_expression/`에 남습니다.

이미 생성된 98점 `layers.json`을 아래 예시 경로 대신 지정합니다. `--out`은 새 폴더여야 합니다. 기본 비교 대상은 `student`이며 `--mode polish` 등으로 바꿀 수 있습니다. 영상 `comparison.mp4`, 확대 그림 `preview.png`, 렌더링 시간 `render.json`을 만듭니다.

```bash
python -m character_expression.compare --layers results/character_segmentation/images/sample_6/layers.json --out results/character_expression/my_comparison
```

직접 만든 200개 디자인에서 각각 24개 표정 쌍을 만들었습니다. 학습·검증·테스트를 디자인 160·20·20개로 나눴습니다. 테스트 중 움직이는 눈 640개와 입 380개에서 부위 폭 대비 좌표 오차의 두 부위 평균은 기준 곡선 1.441%, MLP 0.048%였습니다. 경량 모델의 획 IoU는 눈 85.65%, 입 85.54%였습니다. 정답은 수식으로 만든 합성 곡선과 획입니다. 웹캠에서의 자연스러움과 실제 그림의 정확도는 별도 검수가 필요합니다.

[4단계 데이터](docs/changes/2026-12-14_expression_pairs.md) · [5단계 윤곽](docs/changes/2026-12-14_expression_mlp.md) · [6단계 획](docs/changes/2026-12-14_expression_ink.md) · [7단계 GAN 비교](docs/changes/2026-12-14_expression_gan.md) · [8단계 경량화와 합성](docs/changes/2026-12-14_expression_runtime.md)

## 데이터 다운로드 및 실행

```bash
# WIDER FACE와 WFLW 주석으로 ./Data/LandmarkRGB를 생성한다.
python scripts/download_data.py --landmark

# 1단계: 얼굴 검출 학습 / 검증 / 웹캠
python -m face_detector.train --data-root ./Data/Face
python -m face_detector.test_model
python -m face_detector.detect_webcam

# 2단계: 98점 얼굴 랜드마크 미리보기 / 학습
python -m face_landmark.prepare_dataset
python -m face_landmark.train --epochs 45 --augment --heatmap-weight 0.05 --data-root ./Data/LandmarkRGB

# 최신 랜드마크 가중치로 전체 검증셋 평가 후 50장 비교
python -m face_landmark.test_model
# 특정 가중치로 수치만 확인
python -m face_landmark.test_model --weights ./pt/face_landmark/face_landmark_v6.pt --no-gui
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
- 기본 추론은 해상도와 검출 헤드별로 중복 후보를 제거하고, 겹치는 박스의 좌표를 점수에 따라 가중 평균합니다. `--fast`는 학습 크기로 한 번만 추론합니다.
- 가중치 구조에 따라 입력 크기와 검출 기준을 자동 선택합니다. v3 이후 피라미드 모델은 192·384·896픽셀에서 기준 0.55, 빠른 모드는 384픽셀에서 0.475입니다. v1·v2는 160·256·384·640픽셀에서 기준 0.625, 빠른 모드는 256픽셀에서 0.55입니다.
- `test_model`과 `detect_image`는 기본 검출 결과가 0개인 이미지에만 고해상도(피라미드 1152픽셀, 단일 헤드 896픽셀), 흑백 자동 대비 보정 순으로 재시도합니다. 둘 다 실패하면 전체 후보 중 0.4 이상인 최고점 한 건만 반환합니다. `--threshold`를 지정하면 그 값 아래로 완화하지 않습니다. `--no-retry` 또는 `--fast`로 재시도를 끌 수 있습니다.
- `--threshold`를 낮추면 더 많은 후보를 남깁니다. 검출 점수는 신원 일치 확률을 의미하지 않습니다.

### 데이터 준비와 학습

캐릭터 학습은 기본적으로 `pt/character_detector/`에서 버전 번호가 가장 큰 가중치를 불러옵니다. 피라미드 모델이면 입력 크기와 검출 헤드를 자동으로 맞춥니다. 가중치가 없거나 `--scratch`를 지정하면 무작위로 초기화합니다. 처음부터 피라미드 모델을 학습할 때는 `--scratch --pyramid`를 사용하세요.

특정 파일을 선택하려면 `--init-weights 경로`를 사용하세요. `--scratch`와 동시에 사용할 수 없습니다. 옵티마이저와 학습률 스케줄은 매번 새로 시작합니다. 기본 저장 경로는 다음 버전이므로 기존 가중치가 유지됩니다.

캐릭터 학습에서는 스타일 변환, 크기·위치 변경, 모자이크(20%), 좌우 반전, 밝기 변경이 기본으로 켜집니다. 검증과 테스트에는 학습 증강을 적용하지 않습니다.

| 옵션 | 효과 |
| --- | --- |
| `--no-augment` | 모든 증강을 끕니다. 개별 옵션보다 우선하며 학습 순서는 계속 섞습니다. |
| `--no-style-augment` | 흑백, 선화, 대비, 블러, 노이즈 변환을 끕니다. |
| `--no-scale-augment` | 무작위 확대·축소와 위치 변경을 끕니다. |
| `--mosaic 0` | 네 장 합성을 끕니다. 0~1 사이의 값으로 확률을 조절합니다. |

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

단일 헤드 모델은 `face_detector`의 네트워크 구조를 사용합니다. 이미지 비율을 유지해 256×256으로 패딩하고 32×32 격자에 여러 얼굴의 중심과 크기를 할당합니다. 피라미드 모델은 384×384 입력과 세 가지 격자 크기를 사용합니다. 겹치는 후보는 NMS로 제거합니다. 검증 손실이 개선될 때 해당 실행의 가중치를 갱신합니다. 평가에서는 점수가 높은 순서로 IoU 0.5 이상인 정답과 일대일 매칭해 정밀도, 재현율, F1을 계산합니다.

학습 기본값은 30에폭, 배치 32, 작업자 2개입니다. 새 가중치는 학습 실행마다 별도 버전으로 저장됩니다.

### 캐릭터 학습 중 NumPy 메모리 오류

`augment_style`에서 `Unable to allocate 3.38 MiB`가 발생하면 시스템 메모리 할당에 실패한 것입니다. Windows에서는 작업 관리자 → 성능 → 메모리의 **커밋됨** 수치가 한도에 가까운지 확인하세요. 물리 RAM이나 GPU 메모리에 여유가 있어도 발생할 수 있습니다.

이미지 캐시는 프로세스당 최대 64장으로 제한합니다. 384×384 RGB 픽셀 기준 약 27MiB입니다. 노이즈 증강은 `float32` 버퍼를 32행씩 재사용합니다. Windows x64에서 384×384 RGB 한 장을 대상으로 `tracemalloc`으로 측정한 노이즈 연산의 최대 할당량은 7.88MiB에서 0.55MiB로 줄었습니다. 이 수치는 학습 전체의 메모리 사용량을 포함하지 않습니다.

메모리가 부족하면 배치 크기와 작업자 수를 줄여 실행하세요. 아래 명령은 기본 증강을 유지하며 최신 가중치에서 새 학습을 시작합니다.

```bash
python -m character_detector.train --epochs 100 --lr 0.0001 --batch-size 12 --num-workers 1
```

오류가 반복되면 `--batch-size 8 --num-workers 0`으로 낮추세요. Windows에서 수정 후 학습 2,014장과 검증 560장을 배치 32로 모두 읽었고, CPU에서 학습 2단계를 확인했습니다. CUDA 장시간 학습과 macOS 실행은 이 수정의 검증 범위에 포함되지 않았습니다.

### 캐릭터 모델 추가 학습과 성능 비교

v2는 원본 데이터로 학습한 v1을 불러와 정리된 학습 이미지 2,014장으로 8에폭 추가 학습했습니다. `--scale-augment`는 이미지와 박스를 함께 확대·축소하고 위치를 바꿉니다. `--init-weights`는 모델 파라미터만 불러오며 학습률 스케줄과 옵티마이저는 새로 시작합니다.

```bash
python -m character_detector.train --init-weights pt/character_detector/character_detector_v1.pt --no-style-augment --mosaic 0 --lr 0.0002 --epochs 8 --batch-size 16 --num-workers 1
python -m character_detector.test_model --no-gui --weights pt/character_detector/character_detector_v1.pt --fast
python -m character_detector.test_model --no-gui --weights pt/character_detector/character_detector_v2.pt
```

검증 560장에서 조합을 선택하고 정리된 테스트 297장(얼굴 952개)에서 비교했습니다. 작은 얼굴은 원본의 긴 변을 256픽셀로 맞췄을 때 박스 면적의 제곱근이 16픽셀 이하인 경우입니다. 시간은 Windows RTX 4070 Ti SUPER, 배치 4에서 모델 로딩을 제외한 전체 평가 1회 기준입니다.

| 모델 | 정밀도 | 재현율 | F1 | 작은 얼굴 검출 | 시간 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 단일 해상도 | 82.40% | 69.85% | 75.61% | 120/296 | 2.69초 |
| v2 단일 해상도 | 87.30% | 69.33% | 77.28% | 105/296 | 2.39초 |
| v2 다중 해상도 | 89.73% | 81.72% | 85.54% | 199/296 | 8.94초 |

### v3 작은 얼굴과 다인 이미지 학습

`--pyramid`는 384픽셀 입력으로 96×96, 48×48, 24×24 격자에서 동시에 검출합니다. 얼굴 박스 면적의 제곱근을 기준으로 32픽셀 이하, 12~100픽셀, 48픽셀 이상 구간을 겹쳐 학습합니다. v2에서 시작하면 초기 두 합성곱 단계를 고정하고 새 헤드보다 기존 계층의 학습률을 낮춥니다. `--mosaic 0.2`는 학습 샘플의 20% 확률로 네 이미지를 합성합니다.

```bash
python -m character_detector.train --pyramid --init-weights pt/character_detector/character_detector_v2.pt --no-style-augment --batch-size 12 --num-workers 1 --epochs 10 --lr 0.0006
python -m character_detector.test_model
python -m character_detector.test_model --no-gui --split test --report results/character_detector/v3-test.json
```

검증 이미지 560장에서 해상도 조합과 기준을 선택했습니다. 아래 수치는 같은 테스트 이미지 297장, 얼굴 952개에서 IoU 0.5로 비교한 결과입니다. 다인 전체 검출은 정답을 모두 찾은 이미지 수이며, 다인 완전 일치는 추가 오검출도 없는 이미지 수입니다. 시간은 Windows RTX 4070 Ti SUPER에서 배치 4로 다시 측정했습니다.

| 모델 | 작은 얼굴 | 다인 전체 검출 | 다인 완전 일치 | 오검출 | F1 | 시간 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 | 199/296 | 141/213 | 127/213 | 89 | 85.54% | 6.61초 |
| v3 | 224/296 | 151/213 | 129/213 | 100 | 87.49% | 8.76초 |
| v3 빠른 모드 | 176/296 | 139/213 | 127/213 | 68 | 85.20% | 2.33초 |

### 무채색 그림 추가 학습과 평가

기본 스타일 증강은 각 이미지에 흑백 30%, 선화 10% 중 하나를 적용하거나 색상을 유지합니다. 별도로 대비 변경 30%, 약한 블러 10%, 노이즈 10%를 적용합니다. 검증 데이터와 원본 파일은 변경하지 않습니다.

```bash
python -m character_detector.train --pyramid --init-weights pt/character_detector/character_detector_v4.pt --style-augment --scale-augment --mosaic 0.2 --batch-size 12 --num-workers 1 --epochs 10 --lr 0.0001
python -m character_detector.test_model
python -m character_detector.test_model --no-gui --style gray
python -m character_detector.test_model --no-gui --style sketch --no-retry
```

검증 손실이 가장 낮은 모델은 `pt/character_detector/`의 다음 버전에 저장합니다. `--run-dir`로 새 폴더를 지정하면 학습 설정, 손실 기록과 마지막 에포크 가중치도 별도 보관합니다. `gray`와 `sketch`는 평가 이미지를 각각 흑백과 합성 선화로 변환합니다. 실제 흑백 만화나 스케치에서의 성능과 차이가 있을 수 있습니다. `missed_images`는 정답 얼굴이 있지만 하나도 맞히지 못한 이미지 수입니다.

## 캐릭터 얼굴 랜드마크

### 이미지 한 장에서 점 추출

`face/avatar`에서 가상환경을 활성화한 뒤 실행합니다. 기본값은 가장 높은 버전의 캐릭터 검출 가중치와 랜드마크 가중치입니다. 두 모델이 있으면 데이터셋 없이도 실행할 수 있습니다.

```bash
python -m character_landmark.detect_image --image "character.png"
python -m character_landmark.detect_image --image "group.png" --all-faces --no-gui
python -m character_landmark.detect_image --image "character.png" --yaw -15
```

- 기본적으로 점수가 가장 높은 얼굴 하나를 처리합니다. `--all-faces`는 모든 검출 후보에 적용하므로 오탐이 포함될 수 있습니다. `--threshold`는 얼굴 검출의 점수 기준입니다.
- 검출이 실패하거나 다른 얼굴을 선택하려면 `--box 100 80 360 330`처럼 EXIF 방향 보정 후의 왼쪽·위·오른쪽·아래 픽셀 경계를 지정합니다. 이 경우 검출기를 실행하지 않습니다.
- `--detector-weights`와 `--weights`로 각각 얼굴 검출 모델과 랜드마크 모델을 지정합니다. `--no-gui`는 미리보기를 열지 않습니다.
- 결과는 `results/character_landmark/images/<이름>/landmarks.png`와 `landmarks.json`에 저장합니다. 같은 이름으로 다시 실행하면 새 폴더를 만듭니다. 검출 결과가 없으면 `faces`는 빈 배열입니다.

검출 박스의 긴 변을 1.35배로 늘린 정사각형을 사용하고, 화면 밖은 회색으로 채웁니다. JSON의 `faces[i].points`는 EXIF 보정 후 원본 픽셀 좌표 `[x, y]`입니다. `active`가 참인 점만 표시합니다. 좌우는 화면 기준입니다. `landmark_count`와 `groups_end_exclusive`에서 모델별 점 개수와 부위별 범위(끝 인덱스 제외)를 확인할 수 있습니다.

### 98점 모델 (v3)

| 인덱스(양 끝 포함) | 부위 |
| --- | --- |
| 0–24 | 턱선 25점, 12번은 턱끝 |
| 25–31 / 32–38 | 눈썹 각 7점 |
| 39–50 / 51–62 | 눈 윤곽 각 12점 |
| 63–67 / 68–72 | 홍채 각 5점, 중심·위·오른쪽·아래·왼쪽 |
| 73–77 | 코끝·콧대·왼쪽과 오른쪽 콧방울·아래 |
| 78–89 / 90–97 | 입 바깥 12점과 안쪽 8점 |

기존 58점에 윤곽선 20점, 홍채 경계 8점, 코 4점, 입 안쪽 8점을 추가했습니다. 윤곽선과 홍채·입 안쪽은 보간 후 가까운 명암 경계를 찾습니다. 코의 추가 4점은 주변 좌표로 추정합니다. 코와 감긴 눈의 홍채, 닫힌 입 안쪽은 표시 조건을 적용합니다. 보이지 않는 부위의 좌표는 기하학적 기준으로만 해석하세요. 덧니와 상어 이빨은 분할·참고 이미지·템플릿으로 처리합니다.

### 58점 모델 (v2)

| 인덱스(양 끝 포함) | 부위 |
| --- | --- |
| 0–16 | 턱선 17점, 8번은 턱끝 |
| 17–21 / 22–26 | 왼쪽 / 오른쪽 눈썹 각 5점 |
| 27–34 / 35–42 | 왼쪽 / 오른쪽 눈 윤곽 각 8점 |
| 43–44 | 왼쪽 / 오른쪽 눈동자 중심 후보 |
| 45 | 코 위치 후보 |
| 46–57 | 입 윤곽 12점. 왼쪽 46, 위 49, 오른쪽 52, 아래 55 |

각 얼굴의 기존 28점을 유지하고 추가 30개 학습 라벨을 만듭니다. 턱·눈썹·입은 곡선으로 연결하고 눈은 위아래 윤곽을 연결한 뒤, 추가된 윤곽점을 가까운 명암 경계에 맞춥니다. 눈동자는 눈 안의 어두운 영역으로 중심을 추정하며 대비가 약하면 기하 중심을 사용합니다. 감긴 눈으로 추정되면 해당 눈동자를 비활성화합니다. 시선 방향을 직접 측정하지는 않습니다.

입 너비가 32픽셀 이상이고 벌어진 경우, 원본에서 입 중심을 둘러싼 경계가 뚜렷하면 입 윤곽 12점을 다시 맞춥니다. 보정 전 좌표는 `faces[i].mouth_before_refinement`에 남깁니다. 별도로 밝고 아래로 뾰족한 윗니 끝을 찾습니다. 노란 삼각형과 `faces[i].fang_candidates`는 58점과 별도인 좌우 최대 두 개의 후보입니다. `side`는 화면 기준 방향, `tip`은 원본 좌표입니다. 일반 치아나 반사광, 입에 겹친 물체를 덧니로 판단할 수 있고 작은 이나 어두운 이는 놓칠 수 있습니다. 빈 배열은 검출된 후보가 없다는 의미입니다.

### 28점 모델 (v1)

기존 가중치로 추론하거나 평가하려면 `--weights pt/character_landmark/character_landmark_v1.pt`를 지정합니다. v1은 기존 순서로 28개 좌표를 반환합니다.

| 인덱스(양 끝 포함) | 부위 |
| --- | --- |
| 0–4 | 턱선, 2번은 턱끝 |
| 5–7 / 8–10 | 왼쪽 / 오른쪽 눈썹 |
| 11–16 / 17–22 | 왼쪽 / 오른쪽 눈 윤곽 |
| 23 | 코 위치 후보 |
| 24–27 | 입 왼쪽, 위, 오른쪽, 아래 |

`--nose auto`에서는 `--yaw`(좌우) 또는 `--pitch`(상하)의 절댓값이 **10도 이상**이면 코 위치를 표시합니다. 두 각도의 기본값은 0도입니다. `--nose show`와 `--nose hide`로 고정할 수 있습니다. 원본 범위 밖의 점은 항상 비활성화합니다. 이 규칙은 점 표시와 후속 매핑용이며 사진에서 자세나 가림을 자동으로 추정하지 않습니다. 원본 캐릭터의 코를 지우거나 그려 넣지 않습니다.

### 데이터 준비, 학습 및 평가

처음에는 아래 순서대로 실행합니다. 원본 파일을 이미 받았다면 다운로드를 생략합니다. 기존 58점 캐시가 있으면 일반 준비 명령 대신 `python -m character_landmark.prepare_dataset --upgrade`로 분할과 기존 라벨을 유지한 채 `index.npz`에 98점을 추가할 수 있습니다. 학습 시 28·58점 가중치의 기존 출력 채널을 복사하고 새 채널은 주변 채널로 초기화합니다. 학습한 모델은 98개 좌표를 직접 예측합니다.

```bash
python scripts/download_data.py --character-landmark
python -m character_landmark.prepare_dataset
python -m character_landmark.train --epochs 15
python -m character_landmark.test_model
python -m character_landmark.test_model --no-gui --report results/character_landmark/test.json
python -m unittest character_landmark.test_pipeline
```

[huggan/anime-faces](https://huggingface.co/datasets/huggan/anime-faces)의 64×64 얼굴 이미지와 [nikhilr01/anime-faces-landmarks](https://huggingface.co/datasets/nikhilr01/anime-faces-landmarks)의 28점 자동 라벨을 사용합니다. 라벨은 [hysts/anime-face-detector](https://github.com/hysts/anime-face-detector)로 생성됐습니다. 캐릭터 모델에 해당 외부 모델의 가중치를 불러오지 않습니다. 이미지의 원작 권리와 사용 조건은 배포 전 확인하세요.

다운로드 시 두 파일의 SHA-256을 검증합니다. `Data/CharacterLandmark/`에서 파일명 순서로 좌표를 연결하고, 신뢰도 필터 미통과, 범위 밖 좌표, 과도하게 가까운 양쪽 눈, 동일한 RGB 이미지를 제외합니다. 21,551장 중 16,703장을 시드 42로 학습 13,362장, 검증 1,670장, 테스트 1,671장으로 분할했습니다. 파일을 메모리 매핑해 한 배치씩 읽습니다.

기존 사람 얼굴 히트맵 네트워크의 출력 채널을 98개로 설정합니다. 사람용 98점 가중치는 사용하지 않습니다. 좌우 반전 시 캐릭터 전용 인덱스를 교환합니다. 학습 기본값은 15에포크, 배치 96, 초기 학습률 0.001입니다. 기존 캐릭터 랜드마크 가중치가 있으면 최신 버전에서 학습률 0.0001로 추가 학습합니다. `--scratch`는 처음부터, `--init-weights 경로`는 지정한 모델에서 시작합니다. 옵티마이저와 스케줄은 새로 시작합니다. `--no-augment`로 학습 증강을 끕니다.

검증 NME가 가장 낮은 가중치를 저장합니다. 학습 설정과 에포크별 기록은 `results/character_landmark/training/<버전>/`에 남습니다. `test_model`은 이미 잘린 얼굴을 평가하고 왼쪽에 자동 라벨, 오른쪽에 예측을 보여 줍니다. A는 이전, D 또는 Space는 다음, Q 또는 Esc는 종료입니다. 비교 화면에서는 코를 포함한 모든 점을 표시합니다.

NME는 각 이미지의 평균 거리 오차를 라벨의 양쪽 눈 바깥점(v3의 39·55번, v2의 27·37번, v1의 11·19번) 사이 거리로 나눈 백분율입니다. 낮을수록 자동 라벨과 일치합니다. 얼굴 검출 성공률이나 사람이 검수한 정확도를 뜻하지 않습니다. 옆얼굴이나 눈이 가려진 그림에서도 모델은 모든 위치를 예측합니다. 모든 버전은 `original_28_nme_pct`, v2와 v3은 `common_58_nme_pct`로 비교하세요. `added_40_nme_pct`는 추가한 40점의 오차입니다.

### 캐릭터 랜드마크 v3 검증 결과

Windows x64, RTX 4070 Ti SUPER에서 v2를 불러와 CUDA AMP, 배치 96, 초기 학습률 0.0001로 15에포크 학습했습니다. 검증 NME가 가장 낮은 15번째 모델을 `pt/character_landmark/character_landmark_v3.pt`에 저장했습니다. 이 PC에서는 `python -m avatar_live`가 이 버전을 자동 선택합니다.

| 자동 라벨 테스트 1,671장 | v2 | v3 |
| --- | ---: | ---: |
| 원본 28점 NME | 1.961% | 1.946% |
| 공통 58점 NME | 2.139% | 2.112% |
| 추가 40점 NME | — | 1.941% |
| 전체 98점 NME | — | 2.042% |

같은 58점의 평균 오차는 0.027%p 줄었습니다. 학습 횟수와 점 구성이 모두 달라 점 개수만의 효과를 분리할 수 없습니다. 자연스러움과 실측 정확도를 평가하려면 사람이 검수한 좌표와 연속 표정 영상이 필요합니다. [학습 기록](docs/changes/2026-12-14_character_landmark_98.md) · [메시 검증](docs/changes/2026-12-14_avatar_mesh.md)

### 캐릭터 랜드마크 v2 검증 결과

Windows x64와 RTX 4070 Ti SUPER에서 v1을 불러와 CUDA AMP, 배치 96, 초기 학습률 0.00025로 10에포크 학습했습니다. 10번째 가중치의 검증 NME는 2.14%입니다.

| 테스트 1,671장 | 평균 NME |
| --- | ---: |
| v1 공통 28점 | 1.99% |
| v2 공통 28점 | 1.96% |
| v2 추가 30점 | 2.31% |
| v2 전체 58점 | 2.14% |

위 수치는 원본 입 윤곽 보정 전 모델과 자동 라벨의 차이입니다. 추가 30점은 곡선과 픽셀로 만든 추정값이라 실제 눈동자나 턱선의 정확도를 독립적으로 검증할 수 없습니다. 별도로 검출기 v7과 v2를 연결해 원본 297장에서 후보 1,016개를 처리했습니다. 28개 후보의 입 윤곽이 보정됐고 덧니 끝 후보는 총 5개였습니다. 덧니 오탐이 있어 그대로 정답으로 사용하지 않습니다. macOS에서는 실행하지 않았습니다.

### 캐릭터 랜드마크 v1 검증 결과

Windows x64, RTX 4070 Ti SUPER에서 CUDA AMP, 배치 96으로 15에포크를 처음부터 학습했습니다. 에포크 소요 시간의 합은 약 5분 16초였고 검증 NME가 가장 낮았던 15번째 가중치를 저장했습니다.

| 평가 대상 | 결과 |
| --- | ---: |
| 검증 1,670장 평균 NME | 2.00% |
| 테스트 1,671장 평균 NME | 1.99% |
| 테스트 NME 중앙값 / 90백분위 | 1.56% / 2.85% |

별도로 `CharacterFace/test` 원본 297장에 검출기 v7과 랜드마크 v1을 연결해 전체 후보를 처리했습니다. 292장에서 후보 1,016개에 대해 각각 28개 좌표가 유한함을 확인했고, 5장에서는 검출 후보가 없었습니다. 후보에는 오탐도 포함됩니다. 이 데이터는 얼굴 박스만 제공하므로 원본 사진에서의 랜드마크 NME는 측정하지 않았습니다. macOS 실행은 확인하지 않았습니다.

## 캐릭터 얼굴과 입 내부 분할

### 이미지 한 장에서 눈·눈썹·치아 등의 레이어 추출

`face/avatar`에서 가상환경을 활성화하고 실행합니다. 캐릭터 얼굴 검출, 98점 또는 58점 랜드마크, 얼굴·입·머리 분할의 최신 가중치를 선택합니다. 추론에는 학습 데이터와 PyArrow가 필요하지 않습니다.

```bash
python -m character_segmentation.detect_image --image "character.png"
python -m character_segmentation.detect_image --image "group.png" --all-faces --no-gui
python -m character_segmentation.detect_image --image "character.png" --box 100 80 360 330
python -m character_segmentation.detect_image --image "closed.png" --reference "open.png"
python -m character_segmentation.detect_image --image "closed.png" --teeth-style shark --tooth-count 10
```

- 기본적으로 검출 점수가 가장 높은 얼굴을 처리하고 첫 얼굴의 원본·분할·겹쳐 보기 창을 엽니다. `--no-gui`는 저장만 합니다. `--threshold`는 얼굴 검출 기준입니다. `--box`는 방향 보정 후 왼쪽, 위, 오른쪽, 아래 픽셀 경계입니다.
- 가중치를 고정하려면 `--detector-weights`, `--landmark-weights`, `--face-weights`, `--mouth-weights`에 파일 경로를 지정합니다. 28점 가중치는 사용할 수 없습니다.
- `--head-weights`로 머리 분할 가중치를 고정하고 `--face-only`로 머리 분할을 생략할 수 있습니다. 둘은 함께 사용하지 않습니다.
- 얼굴·입·머리 분할은 원본과 좌우 반전 예측을 같은 방향으로 맞춘 뒤 로짓을 가중 평균합니다. 얼굴 v3는 원본 80%, 반전 20%입니다. 별도 비중을 저장하지 않은 기존 모델은 50%씩 사용합니다. `detect_image`, `test_model`, `avatar_live --image`에서 `--no-ensemble`을 붙이면 단일 추론을 사용합니다. 학습 중 검증도 단일 추론입니다.
- 얼굴 모델은 피부·눈썹·눈·홍채 후보·입을, 입 모델은 입 주변 선·입안·혀·윗니·아랫니를 분리합니다. 미리보기에서 윗니는 민트색, 아랫니는 파란색입니다. `layers.json`의 `faces[i].teeth.rows`에서 윗니와 아랫니의 분류를 확인합니다. 덧니 위치와 길이는 `tips`에 기록합니다. `tip_px`는 원본 기준 끝점이고 `x`는 입 왼쪽에서부터의 비율, `width`는 돌출 높이의 절반에서 잰 폭, `height`는 주변 대비 돌출 높이입니다. 폭과 높이는 입 너비로 나눈 값입니다.
- 기본값 `--teeth-style auto`와 `--teeth-style preserve`에서는 보이지 않는 치아를 그리지 않습니다. 입을 다물었을 때는 같은 캐릭터가 입을 벌린 이미지 한 장을 `--reference`로 지정할 수 있습니다. 참고 이미지에서 가장 점수가 높은 얼굴을 사용하므로 `--all-faces`와 함께 쓸 수 없습니다.
- 윗니·아랫니별로 **원본 → 참고 이미지 → 선택한 템플릿** 순서로 사용합니다. `--teeth-style normal|single|double|shark`는 원본과 참고 이미지 모두에서 찾지 못한 치열에 수동 템플릿을 추가합니다. 자동 모드에서 상어 이빨로 분류한 줄의 표시용 파일은 `fallback`의 `source=auto`로 기록합니다. 원본 마스크와 RGBA는 그대로 남깁니다. [개수 설정과 노출 방식](#치아-종류와-입-벌림)을 참고하세요.

기본 출력은 `results/character_segmentation/images/<이미지 이름>/`입니다. 같은 이름으로 다시 실행하면 번호를 붙입니다. `--out`으로 지정하는 폴더는 새 경로여야 합니다.

| 결과 | 용도 |
| --- | --- |
| `layers.json` | 사용한 가중치, 얼굴별 98점 또는 58점과 활성 상태, 부위별 원본 좌표, 참고 자료와 템플릿 출처 |
| `face_01/preview.png` | 얼굴, 입 확대, 머리 전체 순서로 표시. 왼쪽부터 원본·분할·겹쳐 보기 |
| `face_01/head_labels.png` | 머리 분할 마스크. `head_face.png`, `head_hair.png`, `head_other_skin.png` 등은 해당 부위가 있을 때 저장 |
| `face_01/face_labels.png`, `face_01/mouth_labels.png` | 각 영역의 클래스 번호. JSON의 `classes` 순서이며 0이 배경 |
| `face_01/face_iris.png`, `face_01/mouth_upper_teeth.png` 등 | 해당 부위의 원본 색과 투명도를 보존한 PNG. 검출된 부위만 저장 |

`faces[i].regions.face`와 `faces[i].regions.mouth`에는 각 잘라낸 영역의 왼쪽 위 `origin`, 폭과 높이 `size`가 있습니다. PNG를 원본 위에 놓을 때 이 위치를 사용합니다. `parts.<부위>.contours[].xy`는 이미 EXIF 보정 후 **원본 이미지 기준** 좌표이므로 원점을 다시 더하지 않습니다. `parent`는 같은 목록 안의 상위 윤곽 번호이며 바깥 윤곽은 -1입니다. `fallback` 항목은 얼굴별 폴더를 기준으로 참고 파일을 가리킵니다.

### 잘못된 얼굴·입 분할 직접 수정

```bash
python -m character_segmentation.correct --layers "results/character_segmentation/images/character/layers.json" --out "results/character_segmentation/edited"
python -m avatar_live --layers "results/character_segmentation/edited/layers.json" --demo
```

`Tab`으로 얼굴·입·머리 사이를 전환합니다. 얼굴·입은 0~5, 머리는 0~3으로 부위를 고르고 마우스 왼쪽으로 칠합니다. 머리에서 0은 배경, 1은 얼굴, 2는 머리카락, 3은 귀 주변 피부입니다. 오른쪽은 배경으로 지웁니다. 피부 위의 잘못된 눈썹을 지울 때는 1번 피부로 다시 칠합니다. 대괄호 키로 붓 크기를 조절하고 Z로 되돌립니다. V로 원본을 확인하고 S로 저장하거나 Q로 취소합니다.

| 번호 | 얼굴 | 입 |
| --- | --- | --- |
| 0 | 배경 | 바깥 |
| 1 | 피부 | 윤곽선 |
| 2 | 눈썹 | 입안 |
| 3 | 눈 | 혀 |
| 4 | 홍채 | 윗니 |
| 5 | 입 | 아랫니 |

수정한 얼굴 한 개의 라벨과 RGBA, 윤곽 좌표, 미리보기를 새 폴더에 저장합니다. `--out`을 생략하면 기존 폴더 이름 끝에 `_corrected`를 붙입니다. `--face`와 `--source-image`를 사용할 수 있습니다. 수정본은 원본과 분리되며 모델 학습에는 자동 반영되지 않습니다.

### 데이터 준비와 학습

```bash
python -m pip install -r character_segmentation/requirements-data.txt
python -m character_segmentation.download
python -m character_segmentation.prepare_dataset
python -m character_segmentation.train --task both
python -m character_segmentation.test_model --task face
python -m character_segmentation.test_model --task mouth
python -m character_segmentation.prepare_dataset --task head
python -m character_segmentation.train --task head --epochs 18
python -m character_segmentation.test_model --task head --no-gui
```

얼굴은 [danbooru-face-crops-128](https://huggingface.co/datasets/nikhilr01/danbooru-face-crops-128)의 일부를 사용합니다. 다운로드 파일의 SHA-256을 검사하고 `rating=g`인 행만 저장합니다. 준비 단계에서 중복과 품질이 낮은 샘플을 제외하고 자동 생성된 얼굴 부위 마스크를 변환합니다. 홍채는 눈 안의 어두운 영역에서 근사합니다. 눈썹, 감긴 눈, 특이한 눈동자에는 라벨 오차가 있습니다.

입만 학습할 때는 다운로드와 PyArrow 설치를 생략하고 `python -m character_segmentation.prepare_dataset --task mouth`부터 실행합니다. 다문 입, 치아가 보이지 않는 입, 일반 치아, 한쪽·양쪽 덧니, 상어 이빨을 그려 픽셀별 정답과 함께 생성합니다. 학습·검증·테스트마다 다른 난수 시드를 사용합니다. 두 작업 모두 `Data/CharacterSegmentation/`에 128×128 RGB와 라벨을 저장합니다.

- 준비와 학습의 `--task`는 `face`, `mouth`, `head`, `both`(기본)입니다. `both`는 기존대로 얼굴과 입 두 작업을 순차 실행하고 머리 분할은 `--task head`로 따로 지정합니다. 학습 기본값은 15에포크, 배치 48입니다. 메모리가 부족하면 `--batch-size 16` 등으로 줄이세요.
- 처음 학습 시 학습률은 0.002이며 기존 가중치가 있으면 최신 버전으로 초기화하고 0.0002를 사용합니다. `--lr`로 바꿀 수 있습니다. `--scratch`는 처음부터 학습하고, `--init-weights`는 한 작업의 초기 가중치를 지정합니다. 검증 mIoU가 가장 높을 때 해당 버전의 파일을 갱신합니다. 설정과 에폭별 결과는 `results/character_segmentation/training/<가중치 이름>/`에 남습니다.
- `--architecture`를 생략하면 기존 가중치의 구조를 유지합니다. 처음부터 학습할 때는 `base`가 기본입니다. `context`는 넓은 영역, `detail`은 미세한 경계, `dual`은 두 경로를 함께 학습합니다. 기존 경로를 제거하려면 `--scratch` 또는 해당 경로가 없는 초기 가중치를 사용합니다.
- `--task face --architecture eye_fusion --eye-loss`는 얼굴 모델에서 두 해상도의 특징을 결합하고 눈썹·눈·홍채의 경계와 눈 전체를 함께 학습합니다. `--eye-loss`를 생략하면 학습 시 추가 경계 손실과 보조 출력을 쓰지 않습니다. 추론 시 보조 출력은 계산하지 않습니다.
- 추가 학습 자료가 필요하면 `python -m character_segmentation.extra_faces`를 실행한 뒤 `python -m character_segmentation.extra_faces --eyes`로 얼굴 전용 06~11번 묶음을 준비합니다. 준비가 끝난 폴더는 다시 생성하지 않습니다. 학습 시 `--extra-train`은 02~05번 묶음, `--eye-data`는 06~11번 묶음을 추가합니다. 두 옵션을 함께 쓰면 22,170장입니다.
- 후보는 `--run-dir results/character_segmentation/my_trial`처럼 새 폴더를 지정해 `best.pt`, `config.json`, `history.csv`로 분리합니다. 앱은 이 후보를 자동으로 읽지 않습니다. 폴더를 생략하면 기존대로 `pt/character_segmentation/`의 다음 버전에 저장됩니다. `--patience 5 --min-delta 0.0005`는 검증 mIoU가 기준값보다 0.05%p 넘게 오르지 않는 상태가 5에포크 이어지면 학습을 멈춥니다. 더 작은 개선도 최고 기록이면 저장합니다. 기본값은 조기 종료를 끈 `--patience 0`입니다.
- `--class-weights`로 [클래스 순서](character_segmentation/__init__.py)에 따라 배경부터 손실 가중치를 지정합니다. `--extra-train`을 사용할 경우 먼저 `python -m character_segmentation.extra_faces`로 추가 패치를 한 번 준비합니다. 기본 다운로드 파일 4개와 PyArrow가 필요합니다. 추가 패치는 `face` 또는 `head`의 학습에만 쓰입니다. 두 옵션 모두 기본으로 꺼져 있습니다.
- 평가 기본값은 `--task mouth`입니다. `--weights`로 파일을 지정할 수 있고, 기본 창에서 A/D로 이전·다음, Q로 종료합니다. `--no-gui --report results/character_segmentation/eval.json`으로 수치만 새 파일에 저장합니다. 후보 비교에는 `--split valid`를 지정합니다. 기본값은 `--split test`입니다. `--compare pt/character_segmentation/character_segmentation_mouth_v1.pt`처럼 같은 작업의 기준 가중치를 함께 지정하면 mIoU 차이와 패치 단위 부트스트랩 95% 구간을 추가로 출력합니다. 얼굴 모델은 `--eye-metrics`를 지정하면 홍채를 포함한 눈 전체와 1픽셀 안쪽 경계의 IoU도 출력합니다.

### 얼굴 분할 v3와 눈 주변 비교

캐릭터 원본을 새로 열면 `pt/character_segmentation/`에서 작업별로 가장 높은 버전의 가중치를 읽습니다. 현재는 `character_segmentation_face_v3.pt`, `character_segmentation_head_v2.pt`, `character_segmentation_mouth_v2.pt`입니다. 저장된 `layers.json`은 원본을 다시 분석해야 바뀝니다. 다른 PC에는 변경된 코드와 가중치를 같은 상대 경로에 복사합니다.

얼굴 v3는 두 해상도의 특징을 결합하고 눈썹·눈·홍채 경계와 눈 전체를 함께 학습했습니다. Windows x64, RTX 4070 Ti SUPER에서 학습 22,170장, 검증 2,562장, 테스트 2,587장을 사용했습니다. 아래는 정렬된 128×128 테스트 패치에서 모델별 기본 반전 비중으로 FP32 추론한 IoU입니다.

| 영역 | v2 | v3 |
| --- | ---: | ---: |
| 눈썹 | 59.05% | 60.90% |
| 홍채 제외 눈 | 61.19% | 63.50% |
| 홍채 추정 영역 | 83.78% | 84.50% |
| 홍채를 포함한 눈 전체 | 85.36% | 86.35% |
| 배경 제외 얼굴 mIoU | 73.10% | 74.25% |

눈썹과 눈은 자동 마스크이고 홍채는 명암과 위치를 이용한 근사 라벨입니다. 수작업 정답과의 일치도나 실제 표정의 자연스러움은 추가 확인해야 합니다. [논문과 구현, 학습·검증 기록](docs/changes/2026-12-14_eye_segmentation.md)에서 실험별 차이와 한계를 확인할 수 있습니다.

```bash
python -m character_segmentation.test_model --task face --eye-metrics --compare pt/character_segmentation/character_segmentation_face_v2.pt --no-gui
```

`--flip-weight 0.5`를 넣으면 평가 대상의 반전 비중을 50%로 변경합니다. 기준 모델은 파일에 저장된 비중을 유지합니다. 학습에서 같은 옵션은 추론용 비중을 파일에 저장합니다. 생략하면 초기 가중치의 설정을 따르고 새 모델은 50%입니다.

### 분할 v2 학습 결과

아래는 v3 이전의 얼굴·머리·입 v2 학습 결과입니다. v2 가중치는 그대로 유지했습니다.

Windows x64, Python 3.12.16, RTX 4070 Ti SUPER, PyTorch 2.11.0+cu128로 추가 학습했습니다. 검증과 테스트는 128×128 패치에서 FP32, 좌우 반전 평균을 사용했습니다. 아래 수치는 배경을 제외한 mIoU입니다.

| 모델 | 학습 / 검증 / 테스트 | v2 검증 | v1 테스트 | v2 테스트 |
| --- | --- | ---: | ---: | ---: |
| 얼굴 dual, 자동 라벨 | 11,889 / 2,562 / 2,587 | 72.67% | 70.60% | **73.10%** |
| 머리 dual, 자동 라벨 | 11,889 / 2,562 / 2,587 | 80.94% | 79.83% | **81.58%** |
| 입 detail, 합성 라벨 | 6,000 / 600 / 900 | 95.03% | 92.89% | **95.33%** |

테스트에서 눈썹 IoU는 54.03%에서 59.05%, 홍채를 제외한 눈은 59.05%에서 61.19%로 개선됐습니다. 눈썹과 눈의 가느다란 경계는 여전히 오차가 큽니다. 실제 원화와 웹캠 품질은 별도로 확인해야 합니다. [후보 비교와 추가 학습 명령](docs/changes/2026-12-14_segmentation_tuning.md)에 전체 조건과 부위별 결과를 기록했습니다.

### 분할 v1 검증과 윤곽점 수 비교

Windows x64, RTX 4070 Ti SUPER, PyTorch 2.11.0+cu128, 학습 AMP, 배치 48, 시드 42, 처음부터 학습. 검증·테스트는 FP32로 실행했습니다. 아래 mIoU는 배경을 제외한 다섯 부위의 평균입니다. 검출기·랜드마크·원본 해상도 후처리를 적용하기 전, 정렬된 패치에서 측정했습니다.

| 모델 | 학습 / 검증 / 테스트 | 학습 에폭 / 선택 에폭 | 검증 mIoU | 테스트 mIoU |
| --- | --- | --- | --- | --- |
| 얼굴 v1, 자동 라벨 | 5,149 / 2,562 / 2,587 | 15 / 14 | 69.67% | 70.15% |
| 입 v1, 합성 라벨 | 6,000 / 600 / 900 | 12 / 12 | 92.15% | 92.66% |

위 표는 `--no-ensemble` 기준입니다. 같은 가중치와 테스트셋에서 좌우 반전 평균을 사용한 결과는 다음과 같습니다.

| 테스트 대상 | 단일 추론 mIoU | 반전 평균 mIoU |
| --- | --- | --- |
| 자동 라벨 얼굴 2,587장 | 70.15% | 70.60% |
| 합성 입 900장 | 92.66% | 92.89% |
| 합성 상어 이빨 150장 | 89.10% | 89.45% |

반전 평균을 적용한 눈썹 IoU는 54.03%, 홍채를 제외한 눈은 59.05%입니다. 합성 상어 이빨의 윗니 IoU는 89.51%, 아랫니는 88.20%입니다. 실제 그림의 치아에는 수작업 정답이 없어 실제 인식률을 알 수 없습니다.

눈 주변 획 보정을 128×128 얼굴 검증 패치 2,562장에 일괄 적용했을 때 v2 랜드마크와 단일 추론 기준 mIoU가 69.67%에서 65.59%로 감소했습니다. 따라서 원본 분할 파일은 이 보정 없이 저장합니다. 아바타를 준비할 때만 양쪽 눈의 원본 너비가 각각 48픽셀 이상이면 속눈썹과 눈썹 주변의 획을 참고합니다. `--no-refine`으로 끌 수 있으며 직접 수정한 분할에는 적용하지 않습니다.

98점 중 공통 58점은 위치와 표정을 맞추는 기준점으로 유지합니다. 그 외에 각 분할 마스크에서 굴곡에 따라 점을 추가하고 직선 위의 중복 점은 줄입니다(OpenCV `approxPolyDP`, 허용 오차 0.45픽셀). 아래는 **정답 마스크를 윤곽점으로 변환한 후 다시 채운 결과**와 원래 마스크의 평균 IoU입니다. 비교 대상은 윤곽마다 일정 간격으로 최대 12·24·48점을 뽑는 방법입니다. 58점 모델의 위치 오차를 측정한 값은 아닙니다.

| 대상 | 최대 12점 | 최대 24점 | 최대 48점 | 굴곡에 따라 배치 |
| --- | --- | --- | --- | --- |
| 상어 윗니 150장 | 70.21% | 80.71% | 91.10% | 96.99% |
| 입 전체 886장 | 91.13% | 95.97% | 97.52% | 99.25% |
| 눈과 홍채 2,585장 | 90.95% | 94.87% | 98.09% | 98.23% |

실제 그림에서는 합성 학습 패치에 없던 눈과 의상을 치아로 분류하는 경우가 있었습니다. 이를 줄이기 위해 입 랜드마크 12점 주변으로 입력과 출력을 제한하고 원본의 밝기와 주변 색을 비교합니다. 입 너비가 16픽셀 미만이거나 벌어진 높이가 너비의 11.5% 이하면 내부를 추출하지 않습니다. 어두운 치아, 매우 작은 치아, 입 위치 추정 오류는 여전히 누락·오탐의 원인이 됩니다.

Windows에서 검출 v7과 랜드마크 v2로 캐릭터 검출 테스트 이미지 297장을 처리했습니다. 292장에서 나온 후보 1,016개의 분할 영역이 이미지 범위 안에 있는지 확인했습니다. 이 검사는 좌표와 실행 안정성만 확인합니다. macOS/MPS에서는 아직 실행하지 않았습니다.

### 머리 전체 분할 v1

기존 얼굴 학습에서 배경으로 합치던 머리카락과 기타 피부 라벨을 원본 Parquet에서 다시 읽습니다. 턱 좌우와 턱끝으로 넓은 영역을 정렬해 얼굴·머리카락·기타 피부를 학습합니다. 귀 전용 정답은 없어서 합성할 때는 턱 양옆에 이어진 피부를 귀 후보로 남기고 아래쪽 목을 제외합니다. 배경색, 원본 투명도, GrabCut과 연결 성분을 이용해 경계를 정리합니다. 복잡한 배경, 모자, 장식, 아주 긴 머리와 특이한 귀는 누락될 수 있습니다. 필요하면 머리 마스크를 수정하고 저장된 `layers.json`을 사용하세요.

Windows x64, RTX 4070 Ti SUPER, PyTorch 2.11.0+cu128, CUDA AMP, 배치 48, 시드 42에서 5,149장으로 18에포크 학습했습니다. 검증 2,562장에서 17번째 에포크의 단일 추론 mIoU 78.67%가 가장 높았습니다. 해당 가중치로 테스트 2,587장에 좌우 반전 평균을 적용한 결과 얼굴 IoU 90.78%, 머리카락 85.31%, 기타 피부 63.40%, 배경을 제외한 평균 79.83%입니다. 원본 해상도 후처리 전의 128×128 자동 라벨 기준이며 귀만의 성능이나 웹캠 합성 품질을 나타내지는 않습니다.

### 아바타 검증 범위

2026-12-14 Windows x64, RTX 4070 Ti SUPER에서 캐릭터 v3의 98점과 메시를 검증했습니다. 테스트 1,671장의 예측 좌표에 강한 표정을 적용해 삼각형 뒤집힘과 보간 격자 누락이 모두 0건임을 확인했습니다. 58점과 98점으로 동일한 6초 데모를 각각 저장했고, 사람 사진 3장과 빈 화면으로 만든 120프레임 입력에서 얼굴이 있는 90프레임을 추적했습니다. 상세 조건과 한계는 [메시 작업 기록](docs/changes/2026-12-14_avatar_mesh.md)에 정리했습니다.

#### 이전 58점 모델 검증

머리 전체 분할 v1과 기존 분할 파일 불러오기, 가로·세로 동일 배율, 원근 변화, 머리카락 복귀, 목 그림자와 빈 배경 합성을 자동 테스트했습니다. 머리 전체 모드에서 아래의 120프레임 영상 입력 및 6초 동작 데모 저장과 재생 검사를 반복했습니다. 실제 웹캠의 B 키 조작과 macOS/MPS 실행은 미검증 상태입니다.

웹캠 합성 기능을 추가한 뒤 같은 120프레임 입력으로 합성 MP4를 다시 저장하고 640×480 크기의 120프레임을 읽었습니다. 얼굴이 있는 90프레임을 추적했고 얼굴이 없는 구간은 전체 흐림 경로로 처리했습니다. Windows에서 Tk 8.6.15 초기화를 확인했고, 파일 선택 취소·실행 중 교체·단축키와 카메라 해제는 입력을 모의한 테스트로 검증했습니다. 실제 카메라와 파일 선택창을 통한 수동 조작은 아직 확인하지 않았습니다.

큰 얼굴에서 매 픽셀마다 좌표를 계산하던 부분을 긴 변 최대 320픽셀 격자로 줄이고 최종 색은 원래 해상도로 읽도록 변경했습니다. Windows에서 처리하는 1920×1080 고정 프레임과 폭 610픽셀의 모의 얼굴, 기본 512픽셀 아바타로 준비 실행 후 12회 평균을 냈을 때 합성 시간은 약 59ms에서 8ms로 줄었습니다. 카메라 읽기·검출·98점 추론·창 표시·파일 저장을 제외한 값입니다.

Windows x64와 RTX 4070 Ti SUPER에서 검증했습니다. 사람 검출 v1, 랜드마크 v6, 캐릭터 검출 v7, 랜드마크 v2와 얼굴·입 분할 v1을 사용했습니다. 직접 만든 테스트 캐릭터로 512×512, 30fps 데모를 저장하고 다시 읽어 6초 180프레임을 확인했습니다. 카메라 대신 WFLW 테스트셋의 서로 다른 사람 사진 세 장을 각각 30프레임씩 반복하고 빈 화면 30프레임을 붙인 640×480 영상을 입력했습니다. 사람 얼굴 90프레임을 추적하고 빈 화면에서 기본 표정으로 복귀했습니다. 실시간 웹캠 지연이나 자연스러운 연속 동작, 마우스를 사용한 편집 창 조작, macOS/MPS는 직접 검증하지 않았습니다.

```bash
python -m unittest avatar_live.test_expression avatar_live.test_mesh avatar_live.test_head avatar_live.test_composite avatar_live.test_pipeline character_segmentation.test_pipeline character_landmark.test_pipeline character_detector.test_pipeline character_expression.test_pipeline character_segmentation.test_teeth
```

## 학습 성능 옵션

CUDA 학습은 기본으로 혼합 정밀도(AMP)를 사용합니다. 손실 계산과 검증은 FP32로 유지합니다.
사람 얼굴 검출과 랜드마크는 작업자 1개, 캐릭터 얼굴 검출은 2개가 기본으로 다음 배치를 준비합니다. 검증은 메인 스레드에서 진행합니다.
Windows는 공유 메모리 할당 오류(1455)를 줄이기 위해 같은 프로세스의 스레드를 사용합니다.
다른 운영체제에서는 PyTorch의 작업자 프로세스를 에폭 사이에도 유지합니다.

- `--num-workers`를 지원하는 학습에서는 모델마다 작업자 수를 지정할 수 있습니다. 캐릭터 분할은 메모리 매핑으로 직접 배치를 읽어 이 옵션을 사용하지 않습니다.
- 메모리가 부족하면 `--num-workers 0`으로 별도 작업자를 끄세요.
- `--no-amp`를 추가하면 CUDA에서도 FP32로 학습합니다. CPU와 MPS에서는 AMP를 사용하지 않습니다.

## Git에 포함할 파일

이 폴더는 상위 `cv`와 별도 Git 저장소입니다. `Data/`, `pt/`, `results/`, 녹화 영상과 개인 환경 설정은 로컬에 유지합니다. 실행에 필요한 `character_segmentation/teeth_samples.json`은 코드와 함께 관리합니다. 커밋 전에 `git status --short`와 `git diff --cached --name-only`로 파일 목록을 확인하세요.

## 가중치 저장

학습을 시작하면 프로젝트의 `pt/` 아래에 해당 모델의 폴더를 만들거나 기존 폴더를 사용합니다.

| 모델 | 첫 학습의 기본 저장 경로 |
| --- | --- |
| 얼굴 검출 | `pt/face_detector/face_detector_v1.pt` |
| 랜드마크 | `pt/face_landmark/face_landmark_v1.pt` |
| 캐릭터 얼굴 검출 | `pt/character_detector/character_detector_v1.pt` |
| 캐릭터 랜드마크 | `pt/character_landmark/character_landmark_v1.pt` |
| 캐릭터 얼굴 분할 | `pt/character_segmentation/character_segmentation_face_v1.pt` |
| 캐릭터 입 분할 | `pt/character_segmentation/character_segmentation_mouth_v1.pt` |
| 캐릭터 머리 분할 | `pt/character_segmentation/character_segmentation_head_v1.pt` |
| 표정 윤곽 | `pt/character_expression/mlp_v1.pt` |
| 눈·입 획 | `pt/character_expression/`의 `ink_v1.pt`, `polish_v1.pt`, `gan_v1.pt`, `student_v1.pt` |

새 학습은 해당 폴더의 가장 높은 버전 번호에 1을 더합니다. 한 번의 학습에서는 검증 성능이 개선될 때 같은 파일을 갱신합니다.
캐릭터 분할은 얼굴·입·머리의 버전을 독립적으로 관리합니다. 얼굴 검출·사람 랜드마크·캐릭터 검출 학습에서는 `--out`으로 파일 경로를 직접 지정할 수도 있습니다. 얼굴 검증과 웹캠은 새 폴더에 가중치가 없으면 기존 `face_detector/` 폴더를 확인합니다.
