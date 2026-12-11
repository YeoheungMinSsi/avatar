# 2026-12-12: `cv/` 하위 2개 독립 Git 저장소 분리 (`object_detection`, `face_avatar`) 및 `DATA_ROOT` 경로 보정

- **상태**: 적용 및 검증 완료

## 1. 왜 바꾸는가 (Why)

기존 `/Users/jihong/Desktop/Project/cv` 루트에 단일 `.git` 저장소(`object-detection-test.git`)가 있어 객체 탐지 프로젝트와 얼굴·아바타 프로젝트를 별도 GitHub 레포지토리로 분리 관리할 수 없었다.

## 2. 어디에 바꾸는가 (Where)

1. 디렉토리 구조: `/Users/jihong/Desktop/Project/cv` → `object_detection/`(기존 `.git` 이동) + `face_avatar/`(신규 `git init`)
2. `face_avatar/.gitignore` (신규 생성)
3. `face_avatar/face_detector/prepare_dataset.py` — `DATA_ROOT` 경로 깊이 (`parents[3] → parents[4]`)
4. `face_avatar/AGENTS.md` — 실행 위치 경로 갱신

## 3. 무엇을 바꾸는가 (What)

- 기존 `.git`, `.gitignore`, `README.md`, `detect_camera.py`, `tensor/`, `yolo11n.pt`를 `object_detection/`으로 이동해 기존 커밋 이력과 원격 연결을 유지
- `AGENTS.md`, `docs/`, `face_detector/`를 `face_avatar/`로 이동 후 `git init` 및 `.gitignore` 생성
- `prepare_dataset.py`의 `DATA_ROOT`를 `Path(__file__).resolve().parents[4] / "Data" / "Face"`로 보정해 이동 후에도 `/Users/jihong/Desktop/Data/Face`를 정확히 가리키도록 수정

## 4. 영향 및 리스크

- `cv/.venv`는 상위 `cv/`에 그대로 유지되므로 두 프로젝트에서 공통 활성화(`source /Users/jihong/Desktop/Project/cv/.venv/bin/activate`)하여 사용한다.
- `face_avatar/`에서 `python -m face_detector.*` 실행 시 작업 디렉토리는 `/Users/jihong/Desktop/Project/cv/face_avatar`여야 한다.

## 5. 사용 개념 설명 (한글)

- **독립 Git 저장소 (`.git` 이동)**: Git은 저장소 루트의 숨김 폴더 `.git` 안에 모든 커밋 이력과 원격(`origin`) 주소를 보관한다. `.git`과 추적 파일들을 하위 폴더로 통째로 옮기면 히스토리 손실 없이 저장소 위치만 바꿀 수 있으며, 상위 폴더에 `.git`을 두지 않아야 하위 저장소 간 중첩 충돌(서브모듈 오인식)이 생기지 않는다.
- **`.gitignore`**: 용량이 큰 모델 가중치(`*.pt`, `*.h5`), 가상환경(`.venv/`), 캐시(`__pycache__/`) 등이 GitHub에 실수로 올라가지 않도록 추적에서 제외하는 설정 파일이다.
