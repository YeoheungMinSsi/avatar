# 2026-12-14 Git 업로드 제외 범위

새 모델의 결과 폴더와 웹캠 녹화가 실수로 추가되는 일을 줄이기 위해 상위 저장소와 아바타 저장소의 `.gitignore`를 각각 수정했다. `results/`와 `pt/` 전체, 녹화 영상, 실험 로그, 로컬 인증 파일과 편집기 설정을 제외한다. README에 두 저장소의 구분과 치아 표본 파일의 용도를 기록했다.

Windows PowerShell에서 각 저장소 루트의 `git check-ignore -v results/new/frame.png pt/demo.pt capture.mp4 .env`와 `git ls-files -ci --exclude-standard`로 제외 규칙과 추적 중인 파일을 확인했다. macOS에서 직접 실행하지 않았다. 기존 커밋 기록이나 이미 추적하는 파일에는 제외 규칙이 소급 적용되지 않는다.
