# 캐릭터 이미지 입력 형식 확장

## 목적과 변경

기존 앱과 명령줄 선택창은 PNG, JPG, JPEG, WebP, BMP, TIF, TIFF만 이미지 목록에 표시했습니다. Pillow가 읽을 수 있는 다른 파일도 기본 목록에서 빠졌고, HEIC를 열 플러그인이 설치되지 않았습니다. 수동 얼굴 지정 화면에서는 투명 픽셀의 색을 그대로 표시해 모델이 보는 회색 배경과 달랐습니다.

- [character_image.py](../../character_image.py)에서 입력 형식과 읽기 방식을 공유합니다. [데스크톱 앱](../../avatar_live/app.py)과 [명령줄 선택창](../../avatar_live/picker.py)에 동일한 대문자·소문자 패턴을 전달하고 모든 파일 선택도 유지합니다. 확장자 목록을 읽기 제한으로 사용하지 않습니다.
- [검출](../../character_detector/detect_image.py), [랜드마크](../../character_landmark/detect_image.py), [분할](../../character_segmentation/detect_image.py), 수동 지정에서 동일하게 EXIF 방향을 적용합니다. 투명 영역은 분석과 미리보기에서 회색으로 합성하고 원본 RGBA의 투명도는 유지합니다. 참고 이미지와 저장된 레이어의 원본 재로딩에도 같은 처리를 적용합니다.
- [requirements.txt](../../requirements.txt)에 Pillow 11.3 이상과 pillow-heif 1.0 이상을 지정했습니다. [Pillow의 AVIF 지원](https://pillow.readthedocs.io/en/stable/releasenotes/11.3.0.html)과 [pillow-heif 배포 파일](https://pypi.org/project/pillow-heif/#files)을 확인했습니다. 플러그인을 불러올 수 없는 환경에서도 다른 형식은 계속 사용할 수 있습니다.

## 지원 범위

| 분류 | 이미지 선택창의 확장자 |
| --- | --- |
| JPEG | .jpg, .jpeg, .jpe, .jfif |
| PNG, WebP, GIF | .png, .apng, .webp, .gif |
| HEIF, AVIF | .heic, .heif, .heics, .heifs, .hif, .avif, .avifs |
| 기타 | .bmp, .tif, .tiff, .jp2, .j2k, .ico, .tga |

한 파일에서 처음 열리는 화면 한 장을 캐릭터 원화로 사용합니다. 애니메이션 재생이나 다중 페이지 선택은 지원하지 않습니다. 컨테이너 내부 코덱과 파일 손상 여부에 따라 열리지 않을 수 있습니다.

## 재현 및 확인

Windows와 macOS에서 `face/avatar` 가상환경을 활성화한 다음 실행합니다. 기존 가상환경에서 이미지 라이브러리만 추가할 때는 첫 번째 명령을 사용합니다. 새로 설치할 때는 [README](../../README.md)의 전체 설치 절차를 따릅니다.

```bash
python -m pip install "pillow>=11.3" "pillow-heif>=1.0"
python -m pip check
python -m unittest avatar_live.test_images avatar_live.test_app
python -m unittest discover -s . -p "test*.py"
python -m avatar_live.app
```

- Windows x64, Python 3.12.16, Pillow 13.0.0, pillow-heif 1.9.0에서 의존성 검사와 전체 테스트 123개가 통과했습니다. [파일 읽기 테스트](../../avatar_live/test_images.py)는 22가지 확장자 패턴, 한글 경로, 첫 화면, 회전, 투명도, 손상 파일과 플러그인 안내를 확인합니다. 일부 확장자는 같은 코덱으로 저장한 테스트 파일입니다. [앱 테스트](../../avatar_live/test_app.py)는 두 선택창에 같은 필터를 전달하는지 확인합니다.
- 자체 캐릭터 예제를 JPG, JFIF, PNG, BMP, WebP, GIF, APNG, TIF, AVIF, HEIC, HEIF, JP2, TGA, ICO로 저장해 `LiveSession.load`로 각각 분석했습니다. 모두 512×512 미리보기가 생성됐고 손상된 파일을 넣은 뒤 기존 캐릭터가 유지됐습니다. 추가 학습과 가중치 교체는 없었습니다.
- 실제 파일 선택창 조작과 macOS 실기 검증은 진행하지 않았습니다. 기기별 HEIC 회전 정보와 여러 사진을 포함한 파일은 실제 원본에서도 추가 확인하면 좋습니다.
