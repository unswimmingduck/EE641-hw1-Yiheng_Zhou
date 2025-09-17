import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List
from types import SimpleNamespace

from utils import match_anchors_to_targets, encode_deltas


class DetectionLoss(nn.Module):
    def __init__(self, num_classes: int = 3, obj_weight=1.0, cls_weight=1.0, loc_weight=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.w = SimpleNamespace(obj=obj_weight, cls=cls_weight, loc=loc_weight)

    @staticmethod
    def _split_head(pred: torch.Tensor, num_anchors: int, num_classes: int):
        B, C, H, W = pred.shape
        pred = pred.view(B, num_anchors, 5 + num_classes, H, W)
        pred = pred.permute(0, 3, 4, 1, 2).contiguous().view(B, H * W * num_anchors, 5 + num_classes)
        return pred

    def hard_negative_mining(self, loss: torch.Tensor, pos_mask: torch.Tensor, neg_mask: torch.Tensor, ratio: float = 3.0):
        with torch.no_grad():
            num_pos = pos_mask.sum().item()
            if num_pos == 0:
                k = min(int(100), int(neg_mask.sum().item()))
                if k == 0:
                    return torch.zeros_like(neg_mask)
                _, idx = loss[neg_mask].topk(k)
                sel = torch.zeros_like(neg_mask)
                neg_indices = torch.nonzero(neg_mask).squeeze(1)
                sel[neg_indices[idx]] = True
                return sel
            max_neg = int(ratio * num_pos)
            max_neg = min(max_neg, int(neg_mask.sum().item()))
            if max_neg <= 0:
                return torch.zeros_like(neg_mask)
            _, idx = loss[neg_mask].topk(max_neg)
            sel = torch.zeros_like(neg_mask)
            neg_indices = torch.nonzero(neg_mask).squeeze(1)
            sel[neg_indices[idx]] = True
            return sel

    def forward(self, predictions: List[torch.Tensor], targets: List[Dict[str, torch.Tensor]], anchors: List[torch.Tensor]):
        device = predictions[0].device
        num_scales = len(predictions)
        B = predictions[0].shape[0]

        total_obj = 0.0
        total_cls = 0.0
        total_loc = 0.0

        for s in range(num_scales):
            H_, W_ = predictions[s].shape[2], predictions[s].shape[3]
            A_per_cell = len(anchors[s]) // (H_ * W_)
            pred = self._split_head(predictions[s], num_anchors=A_per_cell, num_classes=self.num_classes) 
            A_s = anchors[s].shape[0]
            anchors_s = anchors[s].to(device)

            obj_loss_s = 0.0
            cls_loss_s = 0.0
            loc_loss_s = 0.0

            for b in range(B):
                pred_b = pred[b]  
                t = targets[b]
                gt_boxes = t["boxes"].to(device)
                gt_labels = t["labels"].to(device)

                matched_labels, matched_boxes, pos_mask, neg_mask = match_anchors_to_targets(
                    anchors_s, gt_boxes, gt_labels, pos_threshold=0.5, neg_threshold=0.3
                )

                obj_target = torch.zeros((A_s,), dtype=torch.float32, device=device)
                obj_target[pos_mask] = 1.0
                obj_logit = pred_b[:, 4]
                obj_loss_all = F.binary_cross_entropy_with_logits(obj_logit, obj_target, reduction="none")

                sel_neg = self.hard_negative_mining(obj_loss_all.detach(), pos_mask, neg_mask, ratio=3.0)
                obj_mask = pos_mask | sel_neg
                obj_loss = (obj_loss_all[obj_mask]).mean() if obj_mask.any() else obj_loss_all.mean()
                obj_loss_s = obj_loss_s + obj_loss

                if pos_mask.any():
                    cls_logit = pred_b[pos_mask, 5 : 5 + self.num_classes]
                    cls_target = (matched_labels[pos_mask] - 1).clamp(min=0)
                    cls_loss = F.cross_entropy(cls_logit, cls_target, reduction="mean")
                    cls_loss_s = cls_loss_s + cls_loss

                    box_deltas = pred_b[pos_mask, 0:4]
                    tgt_deltas = encode_deltas(anchors_s[pos_mask], matched_boxes[pos_mask])
                    loc_loss = F.smooth_l1_loss(box_deltas, tgt_deltas, reduction="mean")
                    loc_loss_s = loc_loss_s + loc_loss

            total_obj += obj_loss_s / B
            total_cls += cls_loss_s / max(B, 1)
            total_loc += loc_loss_s / max(B, 1)

        loss_total = self.w.obj * total_obj + self.w.cls * total_cls + self.w.loc * total_loc
        return {
            "loss_total": loss_total,
            "loss_obj": total_obj.detach(),
            "loss_cls": total_cls.detach(),
            "loss_loc": total_loc.detach(),
        }
