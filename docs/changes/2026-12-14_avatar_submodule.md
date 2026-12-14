# 상위 프로젝트의 avatar 하위 저장소 연결

## 문제와 변경

상위 [object-detection-test 저장소](https://github.com/YeoheungMinSsi/object-detection-test)는 `face/avatar`를 별도 저장소의 커밋으로 기록했으나 `.gitmodules`가 없었습니다. 새로 복제한 환경에서 하위 저장소 주소를 찾을 수 없었습니다.

상위 `.gitmodules`에 경로 `face/avatar`와 원격 주소 `https://github.com/YeoheungMinSsi/avatar.git`를 기록했습니다. 하위 저장소 참조도 `64c651d`에서 작업 시점에 GitHub에서 확인한 [a428f21](https://github.com/YeoheungMinSsi/avatar/commit/a428f21fab1ea8e05e88ce9cfdd8046bc0e6ae5b)로 변경하고 현재 작업 폴더에서 초기화했습니다. 기존 `avatar` 작업 폴더와 자체 Git 이력은 유지했습니다.

## 확인과 사용 방법

상위 프로젝트 루트에서 참조와 실제 체크아웃을 확인합니다.

```bash
git submodule status --cached -- face/avatar
git submodule status -- face/avatar
```

상위 저장소에 설정과 참조가 게시된 후 새 폴더에 복제할 때는 다음 명령을 사용합니다.

```bash
git clone --recurse-submodules https://github.com/YeoheungMinSsi/object-detection-test.git
```

상위 저장소를 이미 복제했고 `face/avatar`가 비어 있다면 설정이 포함된 상위 커밋에서 `git submodule update --init --recursive -- face/avatar`를 실행합니다. 하위 저장소만 사용할 때는 [avatar 저장소](https://github.com/YeoheungMinSsi/avatar)를 직접 복제할 수 있습니다.

## 검증과 게시 시 주의점

Windows x64, Git 2.56.1에서 상위 인덱스의 `.gitmodules`와 `face/avatar` 두 항목만 동일하게 복사한 임시 저장소를 만들었습니다. `git clone --recurse-submodules`로 하위 저장소를 GitHub에서 실제로 내려받아 원격 주소, 커밋, `RunAvatar.cmd`와 `avatar_live/app.py`의 존재, 복제본의 깨끗한 작업 상태를 확인했습니다. macOS는 미검증입니다.

Git은 하위 저장소의 커밋을 고정합니다. 작업 중인 파일 변경은 상위 참조에 포함되지 않습니다. 이후 새 앱 수정을 배포할 때는 하위 저장소의 변경을 먼저 커밋하고 원격에 게시한 뒤 상위 저장소에서 `git add -- .gitmodules face/avatar`로 참조를 다시 갱신해 함께 게시합니다. `pt/`의 모델 가중치는 Git에서 제외하므로 별도로 준비합니다.
