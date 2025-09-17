import json
import os
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F  # ★ 新增：用于插值
from torch.utils.data import DataLoader, random_split

try:
    from .dataset import KeypointDataset
    from .model import HeatmapNet, RegressionNet
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from dataset import KeypointDataset
    from model import HeatmapNet, RegressionNet


def _to_device(batch, device):
    x, y, meta = batch
    return x.to(device), y.to(device), meta


@torch.no_grad()
def _eval_epoch_heatmap(model, loader, criterion, device) -> Tuple[float, int]:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        x, y, _ = _to_device(batch, device)
        pred = model(x)  
        tgt = y
        if pred.ndim == 4 and tgt.ndim == 4 and pred.shape[-2:] != tgt.shape[-2:]:
            tgt = F.interpolate(tgt, size=pred.shape[-2:], mode="bilinear", align_corners=False)
        loss = criterion(pred, tgt)
        total += float(loss.item()) * x.size(0)
        n += x.size(0)
    return total / max(n, 1), n


@torch.no_grad()
def _eval_epoch_reg(model, loader, criterion, device) -> Tuple[float, int]:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        x, y, _ = _to_device(batch, device)
        pred = model(x)
        loss = criterion(pred, y)
        total += float(loss.item()) * x.size(0)
        n += x.size(0)
    return total / max(n, 1), n


def train_heatmap_model(
    model,
    train_loader,
    val_loader,
    num_epochs=30,
    lr=1e-3,
    save_path="results/heatmap_model.pth",
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    log = {"heatmap_train_loss": [], "heatmap_val_loss": []}
    best_val, best_state = float("inf"), None

    for epoch in range(1, num_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            x, y, _ = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            pred = model(x)  
            tgt = y
            if pred.ndim == 4 and tgt.ndim == 4 and pred.shape[-2:] != tgt.shape[-2:]:
                tgt = F.interpolate(tgt, size=pred.shape[-2:], mode="bilinear", align_corners=False)

            loss = criterion(pred, tgt)
            loss.backward()
            optimizer.step()

            total += float(loss.item()) * x.size(0)
            n += x.size(0)

        train_loss = total / max(n, 1)
        val_loss, _ = _eval_epoch_heatmap(model, val_loader, criterion, device)

        log["heatmap_train_loss"].append(train_loss)
        log["heatmap_val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(best_state, save_path)

        print(f"[Heatmap] Epoch {epoch:02d}: train {train_loss:.4f}, val {val_loss:.4f}")

    return log


def train_regression_model(
    model,
    train_loader,
    val_loader,
    num_epochs=30,
    lr=1e-3,
    save_path="results/regression_model.pth",
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    log = {"reg_train_loss": [], "reg_val_loss": []}
    best_val, best_state = float("inf"), None

    for epoch in range(1, num_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            x, y, _ = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * x.size(0)
            n += x.size(0)

        train_loss = total / max(n, 1)
        val_loss, _ = _eval_epoch_reg(model, val_loader, criterion, device)

        log["reg_train_loss"].append(train_loss)
        log["reg_val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(best_state, save_path)

        print(f"[Regress] Epoch {epoch:02d}: train {train_loss:.4f}, val {val_loss:.4f}")

    return log


def make_loaders(dataset_root: str, split: str, batch_size: int, output_type: str, heatmap_size: int, sigma: float):
    img_dir = os.path.join(dataset_root, "keypoints", split)
    ann = os.path.join(dataset_root, "keypoints", f"{split}_annotations.json")
    full = KeypointDataset(img_dir, ann, output_type=output_type, heatmap_size=heatmap_size, sigma=sigma)

    if split == "train":
        n_total = len(full)
        n_val = max(1, int(0.1 * n_total))
        n_train = n_total - n_val
        train_set, val_set = random_split(full, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    else:
        train_set, val_set = full, full

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )
    return train_loader, val_loader, full.num_keypoints


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, required=True, help="Path containing keypoints/{train,val}")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--heatmap_size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--outdir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    hm_train_loader, hm_val_loader, K = make_loaders(
        args.dataset_root, args.split, args.batch_size, "heatmap", args.heatmap_size, args.sigma
    )
    heatmap_model = HeatmapNet(num_keypoints=K)  
    log_hm = train_heatmap_model(
        heatmap_model, hm_train_loader, hm_val_loader,
        num_epochs=args.epochs, lr=args.lr,
        save_path=os.path.join(args.outdir, "heatmap_model.pth")
    )

    reg_train_loader, reg_val_loader, K2 = make_loaders(
        args.dataset_root, args.split, args.batch_size, "regression", args.heatmap_size, args.sigma
    )
    regression_model = RegressionNet(num_keypoints=K2)
    log_reg = train_regression_model(
        regression_model, reg_train_loader, reg_val_loader,
        num_epochs=args.epochs, lr=args.lr,
        save_path=os.path.join(args.outdir, "regression_model.pth")
    )

    log = {**log_hm, **log_reg}
    with open(os.path.join(args.outdir, "training_log.json"), "w") as f:
        json.dump(log, f, indent=2)

    print("Training finished. Models and logs saved to", args.outdir)


if __name__ == "__main__":
    main()
