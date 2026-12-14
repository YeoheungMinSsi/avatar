"""WFLW의 0 기반 인덱스. 좌우는 EXIF 보정 후 화면 기준이다."""
import torch

MIRROR_PAIRS = (
    *((i, 32 - i) for i in range(16)),
    (33, 46), (34, 45), (35, 44), (36, 43), (37, 42),
    (38, 50), (39, 49), (40, 48), (41, 47),
    (55, 59), (56, 58),
    (60, 72), (61, 71), (62, 70), (63, 69), (64, 68), (65, 75), (66, 74), (67, 73),
    (76, 82), (77, 81), (78, 80), (83, 87), (84, 86),
    (88, 92), (89, 91), (93, 95), (96, 97),
)


def mirror_indices():
    indices = list(range(98))
    for a, b in MIRROR_PAIRS:
        indices[a], indices[b] = b, a
    return indices


def correct_training_order(points):
    """이미 반전된 사진의 좌표는 그대로 두고 채널 순서만 제자리에서 교정한다."""
    def orientation(i, j):
        v = points[:, j] - points[:, i]
        w = points[:, 16] - points[:, i]
        return v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]

    jaw, eyes = orientation(0, 32), orientation(60, 72)
    if not torch.all(torch.isfinite(points)) or (jaw * eyes <= 0).any():
        raise ValueError("턱과 눈의 방향이 불일치하거나 유효하지 않은 WFLW 좌표입니다.")
    mask = jaw < 0
    points[mask] = points[mask][:, mirror_indices()]
    return int(mask.sum())
