# 2026-12-14 3단계 · 2.5D 회전과 전체 비교 검증

## 목적과 변경

머리카락, 귀, 피부와 눈에 같은 표면을 쓰면 회전할 때 서로 가려지는 순서가 잘 드러나지 않았다. [depth.py](../../avatar_live/depth.py)와 [head.py](../../avatar_live/head.py)에서 다음 처리를 적용했다.

1. 기존 머리 마스크의 피부·머리카락·귀 후보와 눈높이로 앞머리와 뒷머리를 추정한다. 피부색과 머리카락 색의 차이가 뚜렷한 경우 경계 주변만 색으로 보정한다.
2. 앞머리에 가려진 좁은 구간을 인접한 피부색으로 채워 둔다. 첫 비교에서 관자놀이에 피부색이 비쳐, 앞머리가 완전히 덮는 구간으로 채우기 범위를 제한했다.
3. 귀와 뒷머리가 있는 후면, 눈과 볼이 있는 얼굴, 앞머리 순으로 각 표면의 좌표를 계산해 합성한다. 귀와 뒷머리는 같은 원본을 사용하면서 이동량에 차이를 둔다. 얼굴 회전 방향의 먼 쪽 눈은 가로 폭을 줄이고, 앞머리는 관성과 회전에 따라 따로 이동한다.

머리 전체 모드에서 피부와 머리카락 마스크가 있으면 기본으로 적용한다. `--no-depth-layers`는 단일 표면으로 전환하고 `--no-hair-motion`은 관성만 끈다. `--face-only`는 머리카락과 귀를 합성하지 않는다. 기존 분할 가중치와 저장된 레이어 파일을 그대로 사용한다.

## 재현

가상환경을 활성화한 `face/avatar`에서 실행한다. 샘플 그림이 없을 때는 먼저 `python -m avatar_live.sample`을 실행한다. 녹화 파일은 새 이름을 지정한다.

```bash
python -m avatar_live
python -m avatar_live --image results/avatar_live/sample.png --demo-expressions --teeth-style shark --no-gui --output results/avatar_live/new_check.mp4
python -m avatar_live --image results/avatar_live/sample.png --demo-expressions --teeth-style shark --no-depth-layers
python -m unittest avatar_live.test_expression avatar_live.test_mesh avatar_live.test_head avatar_live.test_composite avatar_live.test_pipeline character_segmentation.test_pipeline character_landmark.test_pipeline character_detector.test_pipeline
```

## 검증과 결과 파일

Windows x64, RTX 4070 Ti SUPER, PyTorch 2.11.0+cu128에서 확인했다. 사람 검출 v1·랜드마크 v6과 캐릭터 검출 v7·랜드마크 v3·얼굴·입·머리 분할 v1을 사용했다. 새 가중치는 만들지 않았다.

- 8개 테스트 모듈에서 총 77개 검사 통과. 58점 레이어 60프레임, 얼굴 안쪽만 쓰는 데모 180프레임도 실행했다.
- 직접 그린 샘플에 같은 360프레임 입력으로 변경 전후 512×512 영상을 만들었다. 두 영상과 나란히 붙인 비교 영상에서 각각 30fps, 360프레임을 다시 읽었다.
- 별도 영상 입력은 WFLW 테스트 행 6·10·17의 인물 사진을 각각 30번 반복하고 회색 화면 30프레임을 넣었다. 얼굴이 있는 90프레임을 추적했고 640×480 합성 결과 120프레임을 다시 읽었다.
- 로컬 경로 `results/avatar_live/expression_study/` 아래에 `before.mp4`, `run.mp4`, `comparison.mp4`, `comparison.png`, `before.json`, `after.json`, `stress_new.json`이 있다. 이 폴더는 Git에 포함되지 않는다.

## 한계

앞뒤 머리카락을 따로 학습한 라벨은 없다. 머리카락과 피부색이 비슷하거나 가림이 심하면 추정한 경계가 틀릴 수 있다. 정면 그림에서 실제 옆모습을 복원할 수 있는 범위도 제한적이다. 실제 웹캠의 발화·가림·지연과 macOS/MPS는 직접 확인하지 않았다.
