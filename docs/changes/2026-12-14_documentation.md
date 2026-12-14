# 2026-12-14 프로젝트 문서 정리

## 목적과 변경

프로젝트 사용법과 작업 이력을 쉽게 찾을 수 있도록 기존 README.md의 첫 부분에 개요와 실행 위치를 추가했다. AGENTS.md에는 Windows와 macOS 지원 원칙을 유지하고 작업마다 Markdown 문서를 작성하는 규칙을 추가했다. 중복된 설치 설명은 README.md에서 관리한다. .gitignore에서 AGENTS.md 제외 규칙을 제거했다.

## 검증

Windows PowerShell에서 `git status --short --untracked-files=all -- AGENTS.md README.md docs`로 문서 추적 여부를 확인한다. 기존 작업 문서는 그대로 유지했다. 이 작업은 실행 코드와 모델을 변경하지 않는다.
