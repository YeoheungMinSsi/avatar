# AGENTS.md

## 필수 작업 규칙: 수정 전 변경 문서 작성
- 코드나 모델 구조를 수정하기 **전에** 먼저 `docs/changes/` 아래에 마크다운(`.md`) 파일을 생성해 변경 내용을 기록한다.
- 파일명 형식: `YYYY-MM-DD_<주제>.md`
- 문서에 반드시 포함할 항목:
  1. **왜 (Why)**: 변경이 필요한 이유, 기존 문제 증상 및 기준 수치(있는 경우)
  2. **어디에 (Where)**: 수정 대상 파일 경로와 함수/클래스 위치
  3. **무엇을 (What)**: 변경 전/후 내용 요약
  4. **영향/리스크**: 기존 가중치 호환성, 호출부·테스트 영향
  5. **사용 개념 설명 (한글)**: 변경에 도입된 모델 구조·손실 함수·전처리 개념(예: Linear vs 히트맵, FPN, Wing Loss 등)을 한글로 쉽게 풀어서 기록

## 프로젝트 환경 참고
- 실행 위치: `/Users/jihong/Desktop/Project/cv/face_avatar`
- 가상환경: `../.venv` (`/Users/jihong/Desktop/Project/cv/.venv`, PyTorch + Apple Silicon MPS 가속 사용)
- 얼굴 데이터셋 위치: `/Users/jihong/Desktop/Data/Face` (WIDER FACE)
