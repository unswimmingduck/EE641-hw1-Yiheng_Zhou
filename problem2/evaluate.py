import os
import json
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet


@torch.no_grad()
def extract_keypoints_from_heatmaps(heatmaps: torch.Tensor) -> torch.Tensor:
    B, K, H, W = heatmaps.shape
    flat = heatmaps.view(B, K, -1)
    idx = flat.argmax(dim=-1)  
    y = (idx // W).float()
    x = (idx % W).float()
    coords = torch.stack([x, y], dim=-1)  
    return coords


def _normalize_scale(gt: np.ndarray, mode: str, img_wh: tuple) -> float:
    if mode == "image":
        w, h = img_wh
        return np.sqrt(w * w + h * h)
    x_min, y_min = gt[:, 0].min(), gt[:, 1].min()
    x_max, y_max = gt[:, 0].max(), gt[:, 1].max()
    if mode == "bbox":
        return float(np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2) + 1e-6)
    if mode == "torso":
        head = gt[0]
        feet_mid = (gt[3] + gt[4]) / 2.0
        return float(np.linalg.norm(head - feet_mid) + 1e-6)
    raise ValueError("Unknown normalize_by mode")


def compute_pck(predictions: torch.Tensor, ground_truths: torch.Tensor, thresholds: List[float], normalize_by: str, img_wh: tuple) -> Dict[float, float]:
    preds = predictions.detach().cpu().numpy()
    gts = ground_truths.detach().cpu().numpy()
    N, K, _ = preds.shape

    accs = []
    for alpha in thresholds:
        correct = 0
        total = N * K
        for i in range(N):
            scale = _normalize_scale(gts[i], normalize_by, img_wh)
            d = np.linalg.norm(preds[i] - gts[i], axis=-1)  # [K]
            correct += int((d <= alpha * scale).sum())
        accs.append(correct / total if total > 0 else 0.0)
    return {float(th): float(acc) for th, acc in zip(thresholds, accs)}


def plot_pck_curves(pck_heatmap: Dict[float, float], pck_regression: Dict[float, float], save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    th = sorted(pck_heatmap.keys())
    plt.figure()
    plt.plot(th, [pck_heatmap[t] for t in th], label="Heatmap")
    plt.plot(th, [pck_regression[t] for t in th], label="Regression")
    plt.xlabel("Threshold (alpha)")
    plt.ylabel("PCK")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def visualize_predictions(image: torch.Tensor, pred_keypoints: np.ndarray, gt_keypoints: np.ndarray, save_path: str, names=None):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img = image.squeeze(0).cpu().numpy()
    H, W = img.shape
    plt.figure()
    plt.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)

    plt.scatter(gt_keypoints[:, 0], gt_keypoints[:, 1], marker='o', s=40, label="GT")

    plt.scatter(pred_keypoints[:, 0], pred_keypoints[:, 1], marker='x', s=40, label="Pred")
    if names is not None:
        for i, n in enumerate(names):
            plt.text(gt_keypoints[i, 0] + 2, gt_keypoints[i, 1] + 2, n, fontsize=6)
    plt.legend()
    plt.gca().set_xlim([0, W])
    plt.gca().set_ylim([H, 0])
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def _load_models(dataset_root: str, outdir: str, heatmap_size: int, sigma: float):
    val_img = os.path.join(dataset_root, "keypoints", "val")
    val_ann = os.path.join(dataset_root, "keypoints", "val_annotations.json")

    ds_val_hm = KeypointDataset(val_img, val_ann, output_type="heatmap", heatmap_size=heatmap_size, sigma=sigma)
    ds_val_rg = KeypointDataset(val_img, val_ann, output_type="regression", heatmap_size=heatmap_size, sigma=sigma)

    K = ds_val_hm.num_keypoints
    hm = HeatmapNet(num_keypoints=K)
    rg = RegressionNet(num_keypoints=K)

    hm_path = os.path.join(outdir, "heatmap_model.pth")
    rg_path = os.path.join(outdir, "regression_model.pth")
    if os.path.isfile(hm_path):
        hm.load_state_dict(torch.load(hm_path, map_location="cpu"))
    if os.path.isfile(rg_path):
        rg.load_state_dict(torch.load(rg_path, map_location="cpu"))
    hm.eval(); rg.eval()
    return ds_val_hm, ds_val_rg, hm, rg


@torch.no_grad()
def run_eval(dataset_root: str, outdir: str, thresholds=(0.05, 0.1, 0.15, 0.2), heatmap_size=64, sigma=2.0):
    ds_val_hm, ds_val_rg, hm, rg = _load_models(dataset_root, outdir, heatmap_size, sigma)

    preds_hm, preds_rg, gts = [], [], []
    W, H = ds_val_hm.W_img, ds_val_hm.H_img

    for i in range(len(ds_val_hm)):
        img_hm, target_hm, meta = ds_val_hm[i]
        img_rg, target_rg, _ = ds_val_rg[i]
        assert meta["file_name"] == ds_val_rg[i][2]["file_name"]

        img_b = img_hm.unsqueeze(0)
        heatmaps = hm(img_b)  
        coords_hm = extract_keypoints_from_heatmaps(heatmaps)[0]  
        sx = W / float(ds_val_hm.heatmap_size)
        sy = H / float(ds_val_hm.heatmap_size)
        coords_hm_px = torch.stack([coords_hm[..., 0] * sx, coords_hm[..., 1] * sy], dim=-1) 

        coords_rg_norm = rg(img_b)[0].reshape(ds_val_rg.num_keypoints, 2) 
        coords_rg_px = torch.stack([coords_rg_norm[..., 0] * W, coords_rg_norm[..., 1] * H], dim=-1)

        gt_px = torch.tensor(ds_val_rg.items[i]["keypoints"], dtype=torch.float32)

        preds_hm.append(coords_hm_px)
        preds_rg.append(coords_rg_px)
        gts.append(gt_px)

    preds_hm = torch.stack(preds_hm, dim=0)  
    preds_rg = torch.stack(preds_rg, dim=0)  
    gts = torch.stack(gts, dim=0)          

    thresholds = list(thresholds)
    pck_hm = compute_pck(preds_hm, gts, thresholds, normalize_by="bbox", img_wh=(W, H))
    pck_rg = compute_pck(preds_rg, gts, thresholds, normalize_by="bbox", img_wh=(W, H))

    vis_dir = os.path.join(outdir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)
    plot_pck_curves(pck_hm, pck_rg, os.path.join(vis_dir, "pck_curve.png"))

    with open(os.path.join(outdir, "pck_summary.json"), "w") as f:
        json.dump({"heatmap": pck_hm, "regression": pck_rg}, f, indent=2)

    for i in range(min(8, len(ds_val_hm))):
        img, _, meta = ds_val_hm[i]
        visualize_predictions(
            img,
            preds_hm[i].cpu().numpy(),
            gts[i].cpu().numpy(),
            os.path.join(vis_dir, f"qual_heatmap_{i:03d}.png"),
            names=meta["keypoint_names"],
        )
        visualize_predictions(
            img,
            preds_rg[i].cpu().numpy(),
            gts[i].cpu().numpy(),
            os.path.join(vis_dir, f"qual_regression_{i:03d}.png"),
            names=meta["keypoint_names"],
        )

    print("Evaluation finished. PCK saved to", os.path.join(outdir, "pck_summary.json"))
    return pck_hm, pck_rg


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="results")
    parser.add_argument("--heatmap_size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=2.0)
    args = parser.parse_args()

    run_eval(args.dataset_root, args.outdir, heatmap_size=args.heatmap_size, sigma=args.sigma)


if __name__ == "__main__":
    main()