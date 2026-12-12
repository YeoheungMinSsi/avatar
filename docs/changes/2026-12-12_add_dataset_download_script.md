# 2026-12-12: 크로스플랫폼 데이터셋 자동 다운로드 스크립트(`scripts/download_data.py`) 추가

- **상태**: 코드 작성 및 CLI 검증 완료

## 1. 왜 바꾸는가 (Why)

`face_detector/train.py`와 `face_landmark/train.py`에 `cuda → mps → cpu` 자동 감지 및 `--data-root` 옵션이 추가되어 Windows/Linux GPU PC에서도 학습할 수 있게 되었으나, 다른 PC에서 WFLW(98점 랜드마크)와 WIDER FACE(얼굴 검출) 데이터셋을 수동으로 찾아 받아야 하는 불편함이 있었다.

## 2. 어디에 바꾸는가 (Where)

- `face_avatar/scripts/download_data.py` (신규 파일)

## 3. 무엇을 바꾸는가 (What)

- Python 표준 라이브러리(`urllib.request`, `tarfile`, `zipfile`)만 사용해 Windows/macOS/Linux 어디서나 추가 설치 없이 동작하는 다운로드 스크립트 작성
- 지원 옵션:
  - `--landmark`: WFLW 98점(`train_data.tar.gz`, `test_data.tar.gz`) 다운로드 및 압축 해제
  - `--face`: WIDER FACE(`WIDER_train.zip`, `WIDER_val.zip`, `wider_face_split.zip`) 다운로드 및 압축 해제
  - `--all`: 두 데이터셋 모두 다운로드
  - `--out <경로>`: 저장 상위 경로 지정 (미지정 시 `face_avatar` 기준 `Data/` 자동 사용)
  - `--keep-archive`: 압축 해제 후 원본 `.tar.gz`/`.zip` 보관 (기본값: 자동 삭제)
  - `--force`: 이미 압축 해제된 폴더가 있어도 다시 다운로드

## 4. 영향 및 리스크

- 기존 학습/평가 코드(`face_detector/`, `face_landmark/`)는 수정하지 않으므로 기존 동작에 영향이 없다.
- HuggingFace 공개 미러 URL을 사용하므로 네트워크 연결이 필요하며, 대상 저장 경로에 충분한 디스크 여유 공간(WFLW ~1GB, WIDER FACE ~3.5GB)이 있어야 한다.

## 5. 사용 개념 설명 (한글)

- **표준 라이브러리 기반 크로스플랫폼 다운로드**: `curl`이나 `tar` 같은 OS별 쉘 명령 대신 파이썬 내장 `urllib.request`, `tarfile`, `zipfile`을 사용하면 Windows(PowerShell/CMD), macOS, Linux에서 동일한 명령으로 데이터셋을 받고 압축 해제할 수 있다.
