# 11단계 · 일반 등급 상어 이빨 자료 검수

## 목적과 출처

합성 그림 이외에 다양한 선과 색으로 표현한 뾰족한 치열을 모아 향후 인식 오류를 점검할 자료를 마련했습니다. [Danbooru Face Crops 128](https://huggingface.co/datasets/nikhilr01/danbooru-face-crops-128)의 `9bb6f48b27c43f6e8224484bd54a073e308d8cde` 리비전에서 train 분할 02~29번 파일만 사용했습니다. 검증·테스트 분할은 사용하지 않았습니다.

## 필터와 검수

1. `character_segmentation/shark_data.py`가 Parquet 묶음을 메모리에서 처리합니다. 일반 등급 `g`, 단독 등장 `solo`와 `sharp_teeth` 또는 `shark_teeth`를 요구합니다. 노출·성적 묘사·속옷·수영복·유혈 등 제외 태그가 있으면 디코딩을 생략합니다.
2. 제공된 28점에서 입 4점의 신뢰도와 입 너비, 얼굴 대비 비율을 검사합니다. 원본 얼굴 전체는 저장하지 않습니다. `Data/CharacterSegmentation/shark_review/`에 입만 저장하고 원본 MD5와 픽셀 SHA-256으로 중복을 제외합니다.
3. 후보 154개를 확대해 검수했습니다. 선정적인 내용이 없고 뾰족한 치아가 반복해서 보이는 입 42개의 픽셀 해시를 [승인 목록](../../character_segmentation/shark_approved.json)에 기록했습니다. 일반 치아, 단일 덧니, 모양이 불분명한 후보 등은 최종 폴더에서 제외했습니다.
4. 승인된 표본의 등급·해시·중복 ID를 검사한 뒤 `Data/CharacterSegmentation/shark_real/`에 원본 ID별 PNG 42개, `manifest.json`과 `review/sheet_0.png`를 저장합니다. 기존 출력 폴더를 덮어쓰지 않습니다. 데이터 폴더는 Git에서 제외합니다.

## 재현

`face/avatar`의 가상환경에서 실행합니다. 다운로드에만 `character_segmentation/requirements-data.txt`의 PyArrow가 필요합니다. 내려받는 묶음은 수 GB이며 이미 처리한 번호는 건너뜁니다. 두 번째 명령은 후보 검수표까지만 만듭니다. 새로운 자료를 추가할 때는 별도로 육안 검수한 해시만 승인하세요.

```bash
python -m pip install -r character_segmentation/requirements-data.txt
python -m character_segmentation.shark_data --shards 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29
python -m character_segmentation.shark_data --approved character_segmentation/shark_approved.json
python -m unittest character_segmentation.test_shark_data
```

기본 출력이 있으면 세 번째 명령 끝에 `--out Data/CharacterSegmentation/shark_recheck`처럼 새 경로를 추가합니다.

## 검증과 한계

Windows x64, Python 3.12.16에서 42개의 등급과 해시를 확인했습니다. 승인 목록으로 임시 폴더에 다시 내보내 기존 이미지와 메타데이터, 검수표가 바이트 단위로 같음을 확인했습니다. `character_segmentation/test_shark_data.py`에서 등급·제외 태그, 중복, 승인되지 않은 파일, 변경된 픽셀 및 덮어쓰기 방지를 검사합니다. 기존 PyArrow 환경을 사용했고 새 설치와 macOS는 확인하지 않았습니다.

가로 18~31픽셀, 세로 13~24픽셀의 작은 입 영역입니다. 사람이 치열 유형만 확인한 양성 표본이므로 치아 개수 평균과 모델 가중치는 그대로 유지했습니다. 인식률 평가나 재학습 전에는 더 큰 원화의 치아별 경계, 일반 치아·덧니 등 비교군, 원본 ID별 학습·평가 분리가 필요합니다. 태그만으로 선정성이나 치열을 확정할 수 없어 추가 수집에도 육안 검수가 필요합니다.
