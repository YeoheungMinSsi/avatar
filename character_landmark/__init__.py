"""화면 기준 캐릭터 98점. 사람 WFLW와 점 순서가 다르며 28·58점도 읽는다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "Data" / "CharacterLandmark"
WEIGHTS = ROOT / "pt" / "character_landmark"
RESULTS = ROOT / "results" / "character_landmark"
OLD_GROUPS = {"jaw": (0, 5), "left_brow": (5, 8), "right_brow": (8, 11),
              "left_eye": (11, 17), "right_eye": (17, 23), "nose": (23, 24), "mouth": (24, 28)}
GROUPS58 = {"jaw": (0, 17), "left_brow": (17, 22), "right_brow": (22, 27),
            "left_eye": (27, 35), "right_eye": (35, 43), "pupils": (43, 45),
            "nose": (45, 46), "mouth": (46, 58)}
# 28개 원본 라벨의 순서대로 대응되는 58점 인덱스.
ANCHORS58 = [0, 4, 8, 12, 16, 17, 19, 21, 22, 24, 26,
             27, 28, 29, 33, 32, 31, 35, 36, 37, 41, 40, 39, 45, 46, 49, 52, 55]
MIRROR58 = [*range(16, -1, -1), *range(26, 16, -1),
            37, 36, 35, 42, 41, 40, 39, 38, 29, 28, 27, 34, 33, 32, 31, 30,
            44, 43, 45, 52, 51, 50, 49, 48, 47, 46, 57, 56, 55, 54, 53]
COUNT58 = len(MIRROR58)

GROUPS = {"jaw": (0, 25), "left_brow": (25, 32), "right_brow": (32, 39),
          "left_eye": (39, 51), "right_eye": (51, 63),
          "left_iris": (63, 68), "right_iris": (68, 73),
          "nose": (73, 78), "mouth": (78, 90), "inner_mouth": (90, 98)}
# 98점에서 아래 순서로 뽑으면 v2의 좌표 순서가 된다.
COMMON58 = [0, 2, 3, 5, 6, 8, 9, 11, 12, 13, 15, 16, 18, 19, 21, 22, 24,
            25, 26, 28, 30, 31, 32, 33, 35, 37, 38,
            39, 41, 43, 44, 45, 47, 49, 50, 51, 53, 55, 56, 57, 59, 61, 62,
            63, 68, 73, *range(78, 90)]
ANCHORS = [COMMON58[i] for i in ANCHORS58]
MIRROR = [*range(24, -1, -1), *range(38, 24, -1),
          *(start + (4-i) % 12 for start in (51, 39) for i in range(12)),
          68, 69, 72, 71, 70, 63, 64, 67, 66, 65,
          73, 74, 76, 75, 77,
          *(78 + (6-i) % 12 for i in range(12)), *(90 + (4-i) % 8 for i in range(8))]
COUNT = len(MIRROR)
NOSE = GROUPS["nose"][0]


def groups_for(count):
    if count == len(ANCHORS):
        return OLD_GROUPS
    if count == COUNT58:
        return GROUPS58
    if count == COUNT:
        return GROUPS
    raise ValueError(f"지원하지 않는 랜드마크 수: {count}")


def as58(points):
    """기존 분할·합성 모듈의 기준점. 전체 좌표는 메시용으로 보존한다."""
    if points.shape == (COUNT, 2):
        return points[COMMON58]
    if points.shape == (COUNT58, 2):
        return points
    raise ValueError("캐릭터 분할에는 58점 또는 98점 좌표가 필요합니다.")


def weights_path(new=False, folder=WEIGHTS):
    prefix = "character_landmark_v"
    versions = {int(p.stem[len(prefix):]): p for p in folder.glob(f"{prefix}*.pt")
                if p.stem[len(prefix):].isdecimal() and p.is_file()}
    if new:
        return folder / f"{prefix}{max(versions, default=0) + 1}.pt"
    if not versions:
        raise FileNotFoundError("먼저 python -m character_landmark.train 을 실행하세요.")
    return versions[max(versions)]
