import os
import json
from copy import deepcopy

from dataset import KeypointDataset
from model import HeatmapNet
from train import train_heatmap_model, make_loaders


def ablation_study(dataset_root: str, outdir: str = "results", base_heatmap_size: int = 64, base_sigma: float = 2.0):
    summary = {}

    for S in [32, 64, 128]:
        loaders = make_loaders(dataset_root, "train", batch_size=32, output_type="heatmap", heatmap_size=S, sigma=base_sigma)
        model = HeatmapNet(num_keypoints=loaders[2], use_skip=True)
        log = train_heatmap_model(model, loaders[0], loaders[1], num_epochs=10, lr=1e-3, save_path=os.path.join(outdir, f"heatmap_S{S}.pth"))
        summary[f"res_{S}"] = log

    for sig in [1.0, 2.0, 3.0, 4.0]:
        loaders = make_loaders(dataset_root, "train", batch_size=32, output_type="heatmap", heatmap_size=base_heatmap_size, sigma=sig)
        model = HeatmapNet(num_keypoints=loaders[2], use_skip=True)
        log = train_heatmap_model(model, loaders[0], loaders[1], num_epochs=10, lr=1e-3, save_path=os.path.join(outdir, f"heatmap_sigma{sig}.pth"))
        summary[f"sigma_{sig}"] = log

    for flag in [True, False]:
        loaders = make_loaders(dataset_root, "train", batch_size=32, output_type="heatmap", heatmap_size=base_heatmap_size, sigma=base_sigma)
        model = HeatmapNet(num_keypoints=loaders[2], use_skip=flag)
        log = train_heatmap_model(model, loaders[0], loaders[1], num_epochs=10, lr=1e-3, save_path=os.path.join(outdir, f"heatmap_skip_{int(flag)}.pth"))
        summary[f"skip_{int(flag)}"] = log

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "ablation_log.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Ablation finished. Logs in", os.path.join(outdir, "ablation_log.json"))
    return summary


def analyze_failure_cases(dataset_root: str, outdir: str = "results"):
    from evaluate import run_eval, visualize_predictions
    import torch
    import numpy as np
    import os

    vis_dir = os.path.join(outdir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    pck_hm, pck_rg = run_eval(dataset_root, outdir)

    from dataset import KeypointDataset
    from model import HeatmapNet, RegressionNet
    val_img = os.path.join(dataset_root, "keypoints", "val")
    val_ann = os.path.join(dataset_root, "keypoints", "val_annotations.json")
    ds_val_hm = KeypointDataset(val_img, val_ann, output_type="heatmap")
    ds_val_rg = KeypointDataset(val_img, val_ann, output_type="regression")

    K = ds_val_hm.num_keypoints
    hm = HeatmapNet(num_keypoints=K)
    rg = RegressionNet(num_keypoints=K)
    hm.load_state_dict(torch.load(os.path.join(outdir, "heatmap_model.pth"), map_location="cpu"))
    rg.load_state_dict(torch.load(os.path.join(outdir, "regression_model.pth"), map_location="cpu"))
    hm.eval(); rg.eval()

    preds_hm, preds_rg, gts = [], [], []
    W, H = ds_val_hm.W_img, ds_val_hm.H_img
    from evaluate import extract_keypoints_from_heatmaps
    with torch.no_grad():
        for i in range(len(ds_val_hm)):
            img_hm, _, _ = ds_val_hm[i]
            img_b = img_hm.unsqueeze(0)
            heatmaps = hm(img_b)
            coords_hm = extract_keypoints_from_heatmaps(heatmaps)[0]
            sx = W / float(ds_val_hm.heatmap_size)
            sy = H / float(ds_val_hm.heatmap_size)
            coords_hm_px = torch.stack([coords_hm[..., 0] * sx, coords_hm[..., 1] * sy], dim=-1)
            coords_rg_norm = rg(img_b)[0].reshape(K, 2)
            coords_rg_px = torch.stack([coords_rg_norm[..., 0] * W, coords_rg_norm[..., 1] * H], dim=-1)
            gt_px = torch.tensor(ds_val_rg.items[i]["keypoints"], dtype=torch.float32)

            preds_hm.append(coords_hm_px)
            preds_rg.append(coords_rg_px)
            gts.append(gt_px)

    preds_hm = torch.stack(preds_hm, dim=0)
    preds_rg = torch.stack(preds_rg, dim=0)
    gts = torch.stack(gts, dim=0)

    err_hm = ((preds_hm - gts) ** 2).sum(dim=-1).sqrt().mean(dim=-1)  
    err_rg = ((preds_rg - gts) ** 2).sum(dim=-1).sqrt().mean(dim=-1)  

    idx_hm_good_rg_bad = torch.topk(err_rg - err_hm, k=min(5, len(err_rg))).indices.tolist()
    idx_rg_good_hm_bad = torch.topk(err_hm - err_rg, k=min(5, len(err_hm))).indices.tolist()
    idx_both_bad = torch.topk(torch.minimum(err_hm, err_rg), k=min(5, len(err_hm))).indices.tolist()

    for tag, idxs in [("hm_good_rg_bad", idx_hm_good_rg_bad), ("rg_good_hm_bad", idx_rg_good_hm_bad), ("both_bad", idx_both_bad)]:
        for i in idxs:
            img, _, meta = ds_val_hm[i]
            visualize_predictions(img, preds_hm[i].numpy(), gts[i].numpy(), os.path.join(vis_dir, f"{tag}_heatmap_{i:03d}.png"), names=meta["keypoint_names"])
            visualize_predictions(img, preds_rg[i].numpy(), gts[i].numpy(), os.path.join(vis_dir, f"{tag}_regression_{i:03d}.png"), names=meta["keypoint_names"])

    print("Failure case analysis saved to", vis_dir)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="results")
    parser.add_argument("--run", type=str, choices=["ablation", "failures"], default="ablation")
    args = parser.parse_args()

    if args.run == "ablation":
        ablation_study(args.dataset_root, args.outdir)
    else:
        analyze_failure_cases(args.dataset_root, args.outdir)


if __name__ == "__main__":
    main()