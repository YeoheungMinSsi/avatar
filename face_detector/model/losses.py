import math

import torch
import torch.nn.functional as F

_NEIGHBOR_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),  (0, 0),  (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def _ciou(pred_boxes, true_boxes):
    """[cx, cy, w, h] 정규화 박스 쌍의 Complete IoU(겹침 + 중심 거리 + 종횡비)를 계산한다."""
    p_x1 = pred_boxes[:, 0] - pred_boxes[:, 2] * 0.5
    p_y1 = pred_boxes[:, 1] - pred_boxes[:, 3] * 0.5
    p_x2 = pred_boxes[:, 0] + pred_boxes[:, 2] * 0.5
    p_y2 = pred_boxes[:, 1] + pred_boxes[:, 3] * 0.5

    t_x1 = true_boxes[:, 0] - true_boxes[:, 2] * 0.5
    t_y1 = true_boxes[:, 1] - true_boxes[:, 3] * 0.5
    t_x2 = true_boxes[:, 0] + true_boxes[:, 2] * 0.5
    t_y2 = true_boxes[:, 1] + true_boxes[:, 3] * 0.5

    inter_w = (torch.minimum(p_x2, t_x2) - torch.maximum(p_x1, t_x1)).clamp(min=0.0)
    inter_h = (torch.minimum(p_y2, t_y2) - torch.maximum(p_y1, t_y1)).clamp(min=0.0)
    inter = inter_w * inter_h

    area_p = (p_x2 - p_x1).clamp(min=0.0) * (p_y2 - p_y1).clamp(min=0.0)
    area_t = (t_x2 - t_x1).clamp(min=0.0) * (t_y2 - t_y1).clamp(min=0.0)
    union = area_p + area_t - inter + 1e-7
    iou = inter / union

    enc_w = (torch.maximum(p_x2, t_x2) - torch.minimum(p_x1, t_x1)).clamp(min=0.0)
    enc_h = (torch.maximum(p_y2, t_y2) - torch.minimum(p_y1, t_y1)).clamp(min=0.0)
    c2 = enc_w.pow(2) + enc_h.pow(2) + 1e-7

    rho2 = (pred_boxes[:, 0] - true_boxes[:, 0]).pow(2) + (pred_boxes[:, 1] - true_boxes[:, 1]).pow(2)

    pw = pred_boxes[:, 2].clamp(min=1e-6)
    ph = pred_boxes[:, 3].clamp(min=1e-6)
    tw = true_boxes[:, 2].clamp(min=1e-6)
    th = true_boxes[:, 3].clamp(min=1e-6)

    v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / ((1.0 - iou) + v + 1e-7)

    return iou - (rho2 / c2 + alpha * v)


def face_detection_loss(grid_pred, targets, box_weight=5.0):
    """
    CenterNet 2D 가우시안 Penalty-Reduced Focal Loss + 중심 3x3 인접 칸 박스 공동 학습(CIoU + sqrt(wh) L1).
    grid_pred: (B, 5, G, G) -> [obj_logit, dx, dy, w, h]
    targets  : (B, 5)       -> [has_face, cx, cy, w, h] (0~1 정규화)
    """
    batch_size, _, grid_h, grid_w = grid_pred.shape
    device = grid_pred.device
    dtype = grid_pred.dtype
    obj_logits = grid_pred[:, 0]

    pos_mask = targets[:, 0] > 0.5
    pos_b = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)

    gx = torch.floor(targets[:, 1] * grid_w).long().clamp(0, grid_w - 1)
    gy = torch.floor(targets[:, 2] * grid_h).long().clamp(0, grid_h - 1)

    # 1) 2D 가우시안 히트맵 생성 (중심 칸 = 1.0, 인접 칸은 얼굴 크기 비례 부드러운 감소)
    obj_target = torch.zeros((batch_size, grid_h, grid_w), device=device, dtype=dtype)
    if pos_b.numel() > 0:
        pgx = gx[pos_b]
        pgy = gy[pos_b]
        ys = torch.arange(grid_h, device=device, dtype=dtype).view(1, grid_h, 1)
        xs = torch.arange(grid_w, device=device, dtype=dtype).view(1, 1, grid_w)
        sigma = (
            0.15 * torch.minimum(targets[pos_b, 3], targets[pos_b, 4]) * float(min(grid_h, grid_w))
        ).clamp(min=0.8, max=2.5).view(-1, 1, 1)
        dist2 = (xs - pgx.to(dtype).view(-1, 1, 1)).pow(2) + (ys - pgy.to(dtype).view(-1, 1, 1)).pow(2)
        obj_target[pos_b] = torch.exp(-dist2 / (2.0 * sigma.pow(2)))

    # 2) CenterNet Penalty-Reduced Focal Loss (alpha=2, beta=4)
    probs = torch.sigmoid(obj_logits)
    log_p = F.logsigmoid(obj_logits)
    log_1mp = F.logsigmoid(-obj_logits)
    pos_cells = obj_target.eq(1.0)

    pos_loss = -((1.0 - probs).pow(2) * log_p)[pos_cells].sum()
    neg_loss = -((1.0 - obj_target).pow(4) * probs.pow(2) * log_1mp)[~pos_cells].sum()
    cls_loss = (pos_loss + neg_loss) / pos_mask.float().sum().clamp(min=1.0)

    # 3) 중심 주변 3x3 칸(얼굴 내부) 박스 공동 학습 (가우시안 가중 평균)
    if pos_b.numel() > 0:
        offsets = torch.tensor(_NEIGHBOR_OFFSETS, device=device, dtype=torch.long)  # (9, 2) -> (dy, dx)
        ny = pgy.unsqueeze(1) + offsets[:, 0].unsqueeze(0)  # (P, 9)
        nx = pgx.unsqueeze(1) + offsets[:, 1].unsqueeze(0)  # (P, 9)

        in_bounds = (nx >= 0) & (nx < grid_w) & (ny >= 0) & (ny < grid_h)
        nx_c = nx.clamp(0, grid_w - 1)
        ny_c = ny.clamp(0, grid_h - 1)

        true_boxes = targets[pos_b, 1:5]  # (P, 4)
        t_x1 = (true_boxes[:, 0] - true_boxes[:, 2] * 0.5).unsqueeze(1)
        t_x2 = (true_boxes[:, 0] + true_boxes[:, 2] * 0.5).unsqueeze(1)
        t_y1 = (true_boxes[:, 1] - true_boxes[:, 3] * 0.5).unsqueeze(1)
        t_y2 = (true_boxes[:, 1] + true_boxes[:, 3] * 0.5).unsqueeze(1)

        cell_cx = (nx_c.to(dtype) + 0.5) / float(grid_w)
        cell_cy = (ny_c.to(dtype) + 0.5) / float(grid_h)
        in_face = (cell_cx >= t_x1) & (cell_cx <= t_x2) & (cell_cy >= t_y1) & (cell_cy <= t_y2)
        is_center = torch.zeros((1, 9), device=device, dtype=torch.bool)
        is_center[0, 4] = True
        valid = in_bounds & (in_face | is_center)

        b_idx = pos_b.unsqueeze(1).expand_as(nx_c)
        p_dx = grid_pred[b_idx, 1, ny_c, nx_c]
        p_dy = grid_pred[b_idx, 2, ny_c, nx_c]
        p_bw = grid_pred[b_idx, 3, ny_c, nx_c]
        p_bh = grid_pred[b_idx, 4, ny_c, nx_c]

        pred_boxes = torch.stack(
            [
                ((nx_c.to(dtype) + p_dx) / float(grid_w)).clamp(0.0, 1.0),
                ((ny_c.to(dtype) + p_dy) / float(grid_h)).clamp(0.0, 1.0),
                p_bw,
                p_bh,
            ],
            dim=-1,
        ).reshape(-1, 4)

        true_rep = true_boxes.unsqueeze(1).expand(-1, 9, -1).reshape(-1, 4)
        center_l1 = F.l1_loss(pred_boxes[:, 0:2], true_rep[:, 0:2], reduction="none").mean(dim=-1)
        size_l1 = F.l1_loss(
            torch.sqrt(pred_boxes[:, 2:4].clamp(min=1e-6)),
            torch.sqrt(true_rep[:, 2:4].clamp(min=1e-6)),
            reduction="none",
        ).mean(dim=-1)
        ciou_error = 1.0 - _ciou(pred_boxes, true_rep)
        per_cell_err = (center_l1 + size_l1 + ciou_error).view(-1, 9)

        weights = obj_target[b_idx, ny_c, nx_c] * valid.to(dtype)
        box_loss = (per_cell_err * weights).sum() / weights.sum().clamp(min=1.0)
    else:
        box_loss = grid_pred.new_tensor(0.0)

    return cls_loss + box_weight * box_loss
