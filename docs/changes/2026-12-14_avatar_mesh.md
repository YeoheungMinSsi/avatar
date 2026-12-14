# 2026-12-14 캐릭터 98점 메시와 표정 합성

## 목적과 동작

눈·눈썹·입이 움직일 때 주변 피부와 턱에도 표정이 이어지도록 했다. [README의 구조도](../../README.md#표정-전달-방식과-한계)와 [랜드마크 학습 기록](2026-12-14_character_landmark_98.md)에서 전체 흐름과 좌표 구성을 확인할 수 있다.

- `character_segmentation/detect_image.py`, `extract.py`, `head.py`, `correct.py`에서 58·98점 파일을 모두 지원한다. 얼굴·입·머리 분할에는 공통 58점을 사용하고 `layers.json`에는 전체 좌표와 활성 상태를 남긴다.
- `avatar_live/mesh.py`는 캐릭터 98점에 이마·귀 주변과 캔버스 외곽 고정점을 추가한다. OpenCV Delaunay 삼각분할과 무게중심 좌표를 처음에 한 번 계산한다. 겹친 점은 연결할 때만 제외하며 삼각형 면적이 원래의 22% 미만으로 줄면 해당 점들의 이동량을 제한한다.
- `render.py`, `head.py`, `composite.py`는 사람의 무표정 대비 변화량을 눈꺼풀·홍채·눈썹·볼·입·턱에 적용한다. 메시와 자세의 역변환을 합쳐 색상과 투명도에 같은 좌표를 사용한다. 눈동자 가림과 치열 표현은 기존 부위별 렌더러에서 처리한다.
- `__main__.py`는 98점 메시를 기본으로 켠다. `--no-mesh`를 지정하거나 기존 58점 파일을 읽으면 메시를 사용하지 않는다. 메시를 구성할 수 없으면 경고 후 부위별 합성을 계속한다. `--mesh-out`은 유효한 메시가 있을 때만 동작한다.

## 실행과 비교

가상환경을 활성화한 후 `face/avatar`에서 실행한다. 첫 명령은 테스트용 그림을 만든다. 파일이 이미 있다면 첫 줄을 생략한다. 이미 사용한 출력 파일이나 폴더는 새 이름으로 변경한다.

```bash
python -m avatar_live.sample
python -m avatar_live --image results/avatar_live/sample.png --demo --teeth-style shark --no-gui --output results/avatar_live/avatar98.mp4 --mesh-out results/avatar_live/mesh98
python -m avatar_live --image results/avatar_live/sample.png --demo --teeth-style shark --no-gui --landmark-weights pt/character_landmark/character_landmark_v2.pt --output results/avatar_live/avatar58_baseline.mp4
python -m avatar_live --image results/avatar_live/sample.png --demo --no-mesh
python -m avatar_live
python -m unittest avatar_live.test_mesh avatar_live.test_head avatar_live.test_composite avatar_live.test_pipeline character_segmentation.test_pipeline character_landmark.test_pipeline character_detector.test_pipeline
```

이번 비교의 98점 원본 분할 파일은 `results/character_segmentation/images/sample_6/layers.json`이다. 다음에 같은 이미지를 실행하면 새 폴더 번호가 부여된다. 메시만 끈 결과와 비교하려면 같은 파일을 `--layers`에 넣고 `--no-mesh` 유무를 바꾼다.

## 확인한 결과와 한계

Windows x64, RTX 4070 Ti SUPER, CUDA에서 사람 검출 v1·랜드마크 v6, 캐릭터 검출 v7·랜드마크 v2 및 v3, 얼굴·입·머리 분할 v1을 사용했다.

| 검증 | 결과 |
| --- | --- |
| 위 모듈 회귀 테스트 | 68개 통과. 파일 호환, 무표정 동일성, 화면 경계, 입술 중복점, 메시 옵션, 두 합성 모드 포함 |
| 캐릭터 테스트 1,671장 | 예측 좌표를 512픽셀 정사각형에 놓고 왼눈 감기, 입 벌림, 웃음, 양쪽 눈썹 반대 방향과 오른쪽 위 시선을 최대로 적용했다. 메시 생성 실패·삼각형 뒤집힘·격자 누락 각 0건 |
| 직접 만든 캐릭터의 6초 데모 | 512×512, 30fps, 두 버전 모두 180프레임을 다시 읽었다. v3에서 고정점을 포함해 삼각형 220개, 입을 크게 벌린 시점에 턱끝 하강 약 13.4픽셀 |
| 사람 영상 입력 | WFLW 테스트 행 6·10·17의 사진을 각각 30프레임 반복하고 회색 화면 30프레임 추가. 640×480 영상에서 얼굴 90프레임 추적, 합성 파일 120프레임 재생 확인 |

처음에는 7장에서 고정점과 캔버스 외곽 사이에 매우 얇은 삼각형이 생겨 맨 바깥 격자의 보간값 일부가 비었다. 화면 한 변의 1% 이내인 고정점을 경계에 맞춘 후 같은 1,671장에서 누락이 사라졌다.

로컬 비교 파일은 `results/avatar_live/comparison_58_98.mp4`와 `comparison_58_98.png`이다. 메시 그림·좌표·최종 점검 수치는 같은 폴더 아래 `mesh98/mesh.png`, `mesh.json`, `stress_final.json`에 있다. 해당 파일들은 Git에서 제외한다.

표정 데모와 정지 사진 반복으로 실시간 카메라 지연이나 자연스러운 연속 발화까지 검증할 수는 없다. 실제 웹캠·macOS/MPS, 머리카락에 눈이 가려진 원화와 큰 옆얼굴에서의 품질은 추가 점검이 필요하다.
