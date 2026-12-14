import math

import torch


def heatmap_loss(logits, target, sigma=0.8):
    """셀 중심과 정답 거리로 만든 가우시안 분포에 대한 교차 엔트로피."""
    h, w = logits.shape[-2:]
    def marginal(size, center):
        axis = torch.arange(size, device=target.device) + 0.5
        return torch.softmax(-0.5 * ((axis - center[..., None] * size) / sigma).square(), -1)

    x = marginal(w, target[..., 0])
    y = marginal(h, target[..., 1])
    logp = logits.float().flatten(2).log_softmax(-1).view_as(logits)
    return -((logp * x.unsqueeze(-2)).sum(-1) * y).sum(-1).mean()


def wing_loss(pred, target, w=0.1, epsilon=0.02):
    """
    작은 오차 구간에서 로그 곡선으로 기울기를 유지하는 Wing Loss.
    pred, target shape: (B, 98, 2) (0~1 정규화 좌표)
    """
    diff = (pred - target).abs()
    c = w - w * math.log(1.0 + w / epsilon)
    loss = torch.where(
        diff < w,
        w * torch.log1p(diff / epsilon),
        diff - c,
    )
    return loss.mean()


@torch.no_grad()
def compute_nme(pred, target, left_eye_idx=60, right_eye_idx=72):
    """
    WFLW 표준 NME(%): 98점 평균 유클리드 오차 / 양눈 바깥쪽 거리(60 <-> 72) * 100.
    pred, target shape: (B, 98, 2)
    """
    per_pt_dist = torch.linalg.norm(pred - target, dim=-1)  # (B, 98)
    mean_dist = per_pt_dist.mean(dim=-1)  # (B,)

    inter_ocular = torch.linalg.norm(
        target[:, left_eye_idx] - target[:, right_eye_idx], dim=-1
    ).clamp(min=1e-6)
    return (mean_dist / inter_ocular).mean() * 100.0
