from pathlib import Path
from typing import Dict, List
import argparse
import json

import torch
from PIL import Image, ImageDraw

from dataset import ShapeDetectionDataset, detection_collate
from model import MultiScaleDetector
from utils import generate_anchors, decode_deltas, batched_nms


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1 / (1 + torch.exp(-x))


def compute_ap(predictions: List[Dict], ground_truths: List[Dict], iou_threshold: float = 0.5):
    flat = []
    for p in predictions:
        for i in range(len(p["scores"])):
            flat.append((p["image_id"], p["boxes"][i], float(p["scores"][i])))
    flat.sort(key=lambda t: t[2], reverse=True)


    gt = {}
    for g in ground_truths:
        boxes = torch.tensor(g["boxes"], dtype=torch.float32) if len(g["boxes"]) else torch.zeros((0, 4))
        gt[g["image_id"]] = {"boxes": boxes, "used": torch.zeros((boxes.shape[0],), dtype=torch.bool)}

    tp, fp = [], []
    for img_id, box, score in flat:
        box = torch.tensor(box, dtype=torch.float32).unsqueeze(0)  
        if img_id not in gt or gt[img_id]["boxes"].numel() == 0:
            tp.append(0.0); fp.append(1.0); continue
        gtb = gt[img_id]["boxes"]  


        inter_w = (torch.minimum(box[:, 2], gtb[:, 2]) - torch.maximum(box[:, 0], gtb[:, 0])).clamp(min=0)
        inter_h = (torch.minimum(box[:, 3], gtb[:, 3]) - torch.maximum(box[:, 1], gtb[:, 1])).clamp(min=0)
        inter = inter_w * inter_h
        area_p = (box[:, 2]-box[:, 0]) * (box[:, 3]-box[:, 1])
        area_g = (gtb[:, 2]-gtb[:, 0]) * (gtb[:, 3]-gtb[:, 1])
        union = area_p[:, None] + area_g[None, :] - inter
        iou = (inter / union).squeeze(0)

        if iou.numel() == 0:
            tp.append(0.0); fp.append(1.0); continue
        best_iou, j = iou.max(dim=0)
        if best_iou >= iou_threshold and not gt[img_id]["used"][j]:
            tp.append(1.0); fp.append(0.0)
            gt[img_id]["used"][j] = True
        else:
            tp.append(0.0); fp.append(1.0)

    if len(tp) == 0:
        return 0.0

    tp = torch.tensor(tp).cumsum(0)
    fp = torch.tensor(fp).cumsum(0)
    npos = sum(len(g["boxes"]) if not hasattr(g["boxes"], "shape") else int(g["boxes"].shape[0])
               for g in ground_truths)
    recall = tp / max(npos, 1)
    precision = tp / torch.clamp(tp + fp, min=1e-6)

    ap = 0.0
    for t in torch.linspace(0, 1, steps=11):
        p = precision[recall >= t].max() if (recall >= t).any() else torch.tensor(0.0)
        ap += float(p) / 11.0
    return ap


def visualize_detections(image: Image.Image, predictions: Dict, ground_truths: Dict, save_path: str):
    draw = ImageDraw.Draw(image)
    W, H = image.size

    def _clamp_box(b):
        x1, y1, x2, y2 = map(float, b)
        x1 = max(0.0, min(x1, W - 1))
        y1 = max(0.0, min(y1, H - 1))
        x2 = max(0.0, min(x2, W - 1))
        y2 = max(0.0, min(y2, H - 1))
        if x2 < x1: x1, x2 = x2, x1
        if y2 < y1: y1, y2 = y2, y1
        return [x1, y1, x2, y2]


    for b in ground_truths.get("boxes", []):
        x1, y1, x2, y2 = _clamp_box(b)
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)


    cmap = {0: (255, 0, 0), 1: (0, 200, 255), 2: (255, 140, 0)}
    tag_h = 10
    for b, lab, sc in zip(
        predictions.get("boxes", []),
        predictions.get("labels", []),
        predictions.get("scores", []),
    ):
        x1, y1, x2, y2 = _clamp_box(b)
        color = cmap.get(int(lab), (255, 0, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        tag_w = 42
        x_left = max(0.0, min(x1, W - 1))
        x_right = min(x_left + tag_w, W - 1)
        y_bottom = min(max(0.0, y1), H - 1)
        y_top = max(0.0, y_bottom - tag_h)
        if y_bottom < y_top:
            y_bottom = y_top
        draw.rectangle([x_left, y_top, x_right, y_bottom], fill=color)
        draw.text((x_left + 2, y_top), f"{int(lab)}:{float(sc):.2f}", fill=(0, 0, 0))

    image.save(save_path)


@torch.no_grad()
def analyze_scale_performance(model, dataloader, anchors, score_thr=0.5, nms_iou=0.4):
    device = next(model.parameters()).device
    scale_hits = [0, 0, 0]
    total = 0

    for images, _ in dataloader:
        images = images.to(device)
        outputs = model(images)
        B = images.shape[0]

        for b in range(B):
            boxes_all, scores_all, scales_all = [], [], []
            for s, out in enumerate(outputs):
                _, _, H_, W_ = out.shape
                A = len(anchors[s]) // (H_ * W_)
                pred = out[b:b+1].view(1, A, 5 + model.num_classes, H_, W_)
                pred = pred.permute(0, 3, 4, 1, 2).reshape(-1, 5 + model.num_classes)

                deltas = pred[:, 0:4]
                obj = sigmoid(pred[:, 4])
                cls = sigmoid(pred[:, 5:])
                scores = obj * cls.max(dim=1).values
                boxes = decode_deltas(anchors[s].to(device), deltas)

                m = scores >= score_thr
                boxes_all.append(boxes[m])
                scores_all.append(scores[m])
                scales_all.append(torch.full((int(m.sum()),), s, device=scores.device))

            if sum(x.shape[0] for x in boxes_all) == 0:
                continue
            boxes = torch.cat(boxes_all, 0)
            scores = torch.cat(scores_all, 0)
            scales = torch.cat(scales_all, 0)
            keep = batched_nms(boxes, scores, iou_thr=nms_iou)
            scales = scales[keep]
            for s in range(3):
                scale_hits[s] += int((scales == s).sum())
            total += int(len(keep))

    return {f"scale_{i+1}": {"count": scale_hits[i], "ratio": (scale_hits[i] / max(total, 1))}
            for i in range(3)}


def _draw_anchor_coverage(anchors: torch.Tensor, image_size=224, step=1) -> Image.Image:
    img = Image.new("RGB", (image_size, image_size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    inds = torch.arange(0, anchors.shape[0], max(1, step))
    a = anchors[inds]
    for x1, y1, x2, y2 in a.tolist():
        draw.rectangle([x1, y1, x2, y2], outline=(0, 0, 0), width=1)
    return img


def _save_anchor_coverage(anchors_list, save_dir, image_size=224):
    save_dir.mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(anchors_list, 1):
        step = max(1, a.shape[0] // 1200)  
        img = _draw_anchor_coverage(a.cpu(), image_size=image_size, step=step)
        img.save(save_dir / f"anchor_coverage_scale{i}.png")


@torch.no_grad()
def _predict_one_image(outputs_per_scale, anchors_per_scale, num_classes, device, score_thr=0.5, nms_iou=0.4):
    boxes_all, scores_all, labels_all = [], [], []
    for s, out in enumerate(outputs_per_scale):
        _, _, H_, W_ = out.shape
        A = len(anchors_per_scale[s]) // (H_ * W_)
        pred = out.view(1, A, 5 + num_classes, H_, W_)
        pred = pred.permute(0, 3, 4, 1, 2).reshape(-1, 5 + num_classes)

        deltas = pred[:, 0:4]
        obj = sigmoid(pred[:, 4])
        cls_logits = pred[:, 5:]
        cls_probs = sigmoid(cls_logits)
        cls_scores, cls_ids = cls_probs.max(dim=1)
        scores = obj * cls_scores
        boxes = decode_deltas(anchors_per_scale[s].to(device), deltas)

        m = scores >= score_thr
        boxes_all.append(boxes[m])
        scores_all.append(scores[m])
        labels_all.append(cls_ids[m])

    if sum(x.shape[0] for x in boxes_all) == 0:
        return {"boxes": [], "scores": [], "labels": []}

    boxes = torch.cat(boxes_all, 0)
    scores = torch.cat(scores_all, 0)
    labels = torch.cat(labels_all, 0)
    keep = batched_nms(boxes, scores, iou_thr=nms_iou)
    return {
        "boxes": boxes[keep].cpu().tolist(),
        "scores": scores[keep].cpu().tolist(),
        "labels": labels[keep].cpu().tolist(),
    }


def plot_loss_curves(log_path="results/training_log.json", out_path="results/loss_curves.png"):
    try:
        import matplotlib.pyplot as plt
        with open(log_path, "r", encoding="utf-8") as f:
            log = json.load(f)
        epochs = [e["epoch"] for e in log["train"]]
        t_loss = [e["loss"] for e in log["train"]]
        v_loss = [e["loss"] for e in log["val"]]
        t_obj  = [e["obj"]  for e in log["train"]]
        v_obj  = [e["obj"]  for e in log["val"]]
        t_cls  = [e["cls"]  for e in log["train"]]
        v_cls  = [e["cls"]  for e in log["val"]]
        t_loc  = [e["loc"]  for e in log["train"]]
        v_loc  = [e["loc"]  for e in log["val"]]

        plt.figure(figsize=(8,6))
        plt.plot(epochs, t_loss, label="train_loss"); plt.plot(epochs, v_loss, label="val_loss")
        plt.plot(epochs, t_obj, label="train_obj");  plt.plot(epochs, v_obj, label="val_obj")
        plt.plot(epochs, t_cls, label="train_cls");  plt.plot(epochs, v_cls, label="val_cls")
        plt.plot(epochs, t_loc, label="train_loc");  plt.plot(epochs, v_loc, label="val_loc")
        plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("Training/Validation Loss Curves")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close()
    except Exception as e:
        print("[warn] plot_loss_curves skipped:", e)


def _tensor_to_grid_img(feat: torch.Tensor, grid=4) -> Image.Image:
    C, H, W = feat.shape
    n = min(C, grid * grid)
    feat = feat[:n].detach().cpu()
    fmin = feat.view(n, -1).min(dim=1).values[:, None, None]
    fmax = feat.view(n, -1).max(dim=1).values[:, None, None]
    norm = (feat - fmin) / torch.clamp(fmax - fmin, min=1e-6)
    norm = (norm * 255).byte().numpy()

    cell_h, cell_w = H, W
    canvas = Image.new("L", (grid * cell_w, grid * cell_h), 255)
    for i in range(n):
        r, c = divmod(i, grid)
        patch = Image.fromarray(norm[i], mode="L")
        canvas.paste(patch, (c * cell_w, r * cell_h))
    return canvas.convert("RGB")


@torch.no_grad()
def visualize_feature_maps(model: MultiScaleDetector, dataset: ShapeDetectionDataset, save_dir="results/visualizations", num_images=2):
    from torch.utils.data import DataLoader
    device = next(model.parameters()).device
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=detection_collate, num_workers=0)

    done = 0
    for images, _ in loader:
        if done >= num_images:
            break
        x = images.to(device)
        x = model.stem(x)
        f1 = model.block2(x)   # 56x56
        f2 = model.block3(f1)  # 28x28
        f3 = model.block4(f2)  # 14x14

        for i, f in enumerate([f1[0], f2[0], f3[0]], start=1):
            img = _tensor_to_grid_img(f, grid=4)  # 16-channel grid
            img.save(Path(save_dir) / f"features_scale{i}_img{done:02d}.png")
        done += 1


@torch.no_grad()
def _evaluate_map_for_anchors(model, dataset, anchors, score_thr=0.5, nms_iou=0.4):
    from torch.utils.data import DataLoader
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=detection_collate)

    preds_by_c = {0: [], 1: [], 2: []}
    gts_by_c   = {0: [], 1: [], 2: []}

    for images, targets in loader:
        images = images.to(device)
        outs = model(images)
        pd = _predict_one_image(outs, anchors, model.num_classes, device, score_thr=score_thr, nms_iou=nms_iou)
        img_id = targets[0]["image_id"]
        for b, s, c in zip(pd["boxes"], pd["scores"], pd["labels"]):
            preds_by_c[int(c)].append({"image_id": img_id, "boxes": [b], "scores": [s]})
        for c in [0, 1, 2]:
            gt_boxes_c = [b for b, lab in zip(targets[0]["boxes"].tolist(), targets[0]["labels"].tolist()) if lab == c]
            gts_by_c[c].append({"image_id": img_id, "boxes": gt_boxes_c})

    ap_c = {c: compute_ap(preds_by_c[c], gts_by_c[c], iou_threshold=0.5) for c in [0, 1, 2]}
    map50 = sum(ap_c.values()) / 3.0
    return ap_c, map50


def anchor_sweep_experiment(model, val_set, save_dir="results/visualizations"):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    configs = {
        "default": [[16, 24, 32], [48, 64, 96], [96, 128, 192]],
        "smaller": [[12, 16, 24], [36, 48, 64], [80, 96, 128]],
        "bigger":  [[20, 28, 36], [56, 80, 104], [112, 160, 208]],
    }
    fm_sizes = [(56, 56), (28, 28), (14, 14)]

    results = {}
    for name, scales in configs.items():
        anchors = generate_anchors(fm_sizes, scales, image_size=224)
        ap_c, map50 = _evaluate_map_for_anchors(model, val_set, anchors)
        results[name] = {"AP50_class_0": ap_c[0], "AP50_class_1": ap_c[1], "AP50_class_2": ap_c[2], "mAP50": map50}

    with open(Path(save_dir) / "anchor_sweep.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    try:
        import matplotlib.pyplot as plt
        names = list(results.keys())
        vals = [results[k]["mAP50"] for k in names]
        plt.figure(figsize=(6, 4))
        plt.bar(names, vals)
        plt.ylabel("mAP@0.5"); plt.title("Effect of Anchor Scales on Performance")
        plt.savefig(Path(save_dir) / "anchor_sweep.png", dpi=160, bbox_inches="tight"); plt.close()
    except Exception as e:
        print("[warn] anchor sweep plot skipped:", e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./datasets/detection")
    parser.add_argument("--weights",   type=str, default="results/best_model.pth")
    parser.add_argument("--num_images", type=int, default=10)
    parser.add_argument("--score_thr", type=float, default=0.5)
    parser.add_argument("--nms_iou",   type=float, default=0.4)
    args = parser.parse_args()

    root = Path(args.data_root)
    val_set = ShapeDetectionDataset(str(root / "val"), str(root / "val_annotations.json"))


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiScaleDetector(num_classes=3, num_anchors=3).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    fm_sizes = [(56, 56), (28, 28), (14, 14)]
    anchor_scales = [[16, 24, 32], [48, 64, 96], [96, 128, 192]]
    anchors = generate_anchors(fm_sizes, anchor_scales, image_size=224)

    vis_dir = Path("results/visualizations"); vis_dir.mkdir(parents=True, exist_ok=True)

    from torch.utils.data import DataLoader
    loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=detection_collate)

    done = 0
    all_preds_per_class = {0: [], 1: [], 2: []}
    all_gts_per_class = {0: [], 1: [], 2: []}

    for images, targets in loader:
        if done >= args.num_images:
            break
        images = images.to(device)
        outs = model(images)
        pred_dict = _predict_one_image(outs, anchors, model.num_classes, device,
                                       score_thr=args.score_thr, nms_iou=args.nms_iou)

        img_id = targets[0]["image_id"]
        for b, s, c in zip(pred_dict["boxes"], pred_dict["scores"], pred_dict["labels"]):
            all_preds_per_class[int(c)].append({"image_id": img_id, "boxes": [b], "scores": [s]})
        for c in [0, 1, 2]:
            gt_boxes_c = [b for b, lab in zip(targets[0]["boxes"].tolist(), targets[0]["labels"].tolist()) if lab == c]
            all_gts_per_class[c].append({"image_id": img_id, "boxes": gt_boxes_c})

        img_np = (images[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype("uint8")
        pil_img = Image.fromarray(img_np).convert("RGB")
        gt_for_img = {"boxes": targets[0]["boxes"].tolist(), "labels": targets[0]["labels"].tolist()}
        visualize_detections(pil_img, pred_dict, gt_for_img, vis_dir / f"det_{done:02d}.png")
        done += 1

    _save_anchor_coverage(anchors, vis_dir, image_size=224)

    val_loader8 = DataLoader(val_set, batch_size=8, shuffle=False, num_workers=0, collate_fn=detection_collate)
    scale_stats = analyze_scale_performance(model, val_loader8, anchors,
                                            score_thr=args.score_thr, nms_iou=args.nms_iou)
    with open(vis_dir / "scale_analysis.json", "w", encoding="utf-8") as f:
        json.dump(scale_stats, f, indent=2)

    metrics = {}
    ap_list = []
    for c in [0, 1, 2]:
        ap = compute_ap(all_preds_per_class[c], all_gts_per_class[c], iou_threshold=0.5)
        metrics[f"AP50_class_{c}"] = ap
        ap_list.append(ap)
    metrics["mAP50"] = sum(ap_list) / max(len(ap_list), 1)
    with open("results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_loss_curves("results/training_log.json", "results/loss_curves.png")
    visualize_feature_maps(model, val_set, save_dir=vis_dir, num_images=2)
    anchor_sweep_experiment(model, val_set, save_dir=vis_dir)

    print("[OK] Visualizations saved to:", str(vis_dir))
    print("[OK] Metrics saved to: results/metrics.json")
    print("[OK] Scale analysis:", scale_stats)


if __name__ == "__main__":
    main()
