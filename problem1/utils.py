import torch
from typing import List, Tuple


def generate_anchors(feature_map_sizes: List[Tuple[int, int]],
                     anchor_scales: List[List[int]],
                     image_size: int) -> List[torch.Tensor]:
    anchors_all: List[torch.Tensor] = []
    for (fh, fw), scales in zip(feature_map_sizes, anchor_scales):
        stride_h = image_size / fh
        stride_w = image_size / fw
        cy = (torch.arange(fh, dtype=torch.float32) + 0.5) * stride_h
        cx = (torch.arange(fw, dtype=torch.float32) + 0.5) * stride_w
        grid_y, grid_x = torch.meshgrid(cy, cx, indexing="ij") 
        centers = torch.stack([grid_x, grid_y], dim=-1)  
        anchors_per_map = []
        for s in scales:
            w = h = float(s)
            x1 = centers[..., 0] - w / 2
            y1 = centers[..., 1] - h / 2
            x2 = centers[..., 0] + w / 2
            y2 = centers[..., 1] + h / 2
            a = torch.stack([x1, y1, x2, y2], dim=-1)  
            anchors_per_map.append(a.reshape(-1, 4))
        anchors_all.append(torch.cat(anchors_per_map, dim=0))  
    return anchors_all


def _xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = (x2 - x1).clamp(min=1e-6)
    h = (y2 - y1).clamp(min=1e-6)
    return torch.stack([cx, cy, w, h], dim=-1)


def encode_deltas(anchors: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    a = _xyxy_to_cxcywh(anchors)
    g = _xyxy_to_cxcywh(gt_boxes)
    tx = (g[..., 0] - a[..., 0]) / a[..., 2]
    ty = (g[..., 1] - a[..., 1]) / a[..., 3]
    tw = torch.log(g[..., 2] / a[..., 2])
    th = torch.log(g[..., 3] / a[..., 3])
    return torch.stack([tx, ty, tw, th], dim=-1)


def decode_deltas(anchors: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    a = _xyxy_to_cxcywh(anchors)
    cx = deltas[..., 0] * a[..., 2] + a[..., 0]
    cy = deltas[..., 1] * a[..., 3] + a[..., 1]
    w = torch.exp(deltas[..., 2]) * a[..., 2]
    h = torch.exp(deltas[..., 3]) * a[..., 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return torch.stack([x1, y1, x2, y2], dim=-1)


def compute_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    x11, y11, x12, y12 = boxes1[:, 0], boxes1[:, 1], boxes1[:, 2], boxes1[:, 3]
    x21, y21, x22, y22 = boxes2[:, 0], boxes2[:, 1], boxes2[:, 2], boxes2[:, 3]
    inter_x1 = torch.max(x11[:, None], x21[None, :])
    inter_y1 = torch.max(y11[:, None], y21[None, :])
    inter_x2 = torch.min(x12[:, None], x22[None, :])
    inter_y2 = torch.min(y12[:, None], y22[None, :])
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h
    area1 = (x12 - x11).clamp(min=0) * (y12 - y11).clamp(min=0)
    area2 = (x22 - x21).clamp(min=0) * (y22 - y21).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    iou = torch.where(union > 0, inter / union, torch.zeros_like(union))
    return iou


def match_anchors_to_targets(
    anchors: torch.Tensor,
    target_boxes: torch.Tensor,
    target_labels: torch.Tensor,
    pos_threshold: float = 0.5,
    neg_threshold: float = 0.3,
):
    A = anchors.shape[0]
    device = anchors.device
    matched_labels = torch.zeros((A,), dtype=torch.long, device=device)
    matched_boxes = torch.zeros((A, 4), dtype=torch.float32, device=device)

    if target_boxes.numel() == 0:
        pos_mask = torch.zeros((A,), dtype=torch.bool, device=device)
        neg_mask = torch.ones((A,), dtype=torch.bool, device=device)
        return matched_labels, matched_boxes, pos_mask, neg_mask

    iou = compute_iou(anchors, target_boxes)  
    max_iou, max_idx = iou.max(dim=1)

    pos_mask = max_iou >= pos_threshold
    neg_mask = max_iou < neg_threshold

    if pos_mask.any():
        matched_boxes[pos_mask] = target_boxes[max_idx[pos_mask]]
        matched_labels[pos_mask] = target_labels[max_idx[pos_mask]] + 1  

    return matched_labels, matched_boxes, pos_mask, neg_mask


def batched_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float = 0.5, topk: int = 200):
    """Class-agnostic NMS, returns indices to keep."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0 and len(keep) < topk:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        ious = compute_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        remain = torch.nonzero(ious <= iou_thr).squeeze(1) + 1
        order = order[remain]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)
