import json
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import ShapeDetectionDataset, detection_collate
from model import MultiScaleDetector
from loss import DetectionLoss
from utils import generate_anchors


def train_epoch(model, dataloader, criterion, optimizer, device, anchors):
    model.train()
    logs = {"loss": 0.0, "obj": 0.0, "cls": 0.0, "loc": 0.0}

    for images, targets in dataloader:
        images = images.to(device)

        preds = model(images)
        loss_dict = criterion(preds, targets, anchors)
        loss = loss_dict["loss_total"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        logs["loss"] += float(loss.item())
        logs["obj"]  += float(loss_dict["loss_obj"])
        logs["cls"]  += float(loss_dict["loss_cls"])
        logs["loc"]  += float(loss_dict["loss_loc"])

    n = max(len(dataloader), 1)
    for k in logs:
        logs[k] /= n
    return logs


def validate(model, dataloader, criterion, device, anchors):
    model.eval()
    logs = {"loss": 0.0, "obj": 0.0, "cls": 0.0, "loc": 0.0}
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            preds = model(images)
            loss_dict = criterion(preds, targets, anchors)
            logs["loss"] += float(loss_dict["loss_total"])
            logs["obj"]  += float(loss_dict["loss_obj"])
            logs["cls"]  += float(loss_dict["loss_cls"])
            logs["loc"]  += float(loss_dict["loss_loc"])

    n = max(len(dataloader), 1)
    for k in logs:
        logs[k] /= n
    return logs


def make_anchors(image_size=224):
    feature_maps = [(56, 56), (28, 28), (14, 14)]
    anchor_scales = [[16, 24, 32], [48, 64, 96], [96, 128, 192]]
    return generate_anchors(feature_maps, anchor_scales, image_size=image_size)


def main():
    batch_size = 16
    learning_rate = 1e-3
    num_epochs = 50
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path("./datasets/detection")
    train_img_dir = root / "train"
    val_img_dir   = root / "val"
    train_ann = root / "train_annotations.json"
    val_ann   = root / "val_annotations.json"

    train_set = ShapeDetectionDataset(str(train_img_dir), str(train_ann))
    val_set   = ShapeDetectionDataset(str(val_img_dir),   str(val_ann))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=2, collate_fn=detection_collate)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False,
                              num_workers=2, collate_fn=detection_collate)

    model = MultiScaleDetector(num_classes=3, num_anchors=3).to(device)
    criterion = DetectionLoss(num_classes=3)
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)

    anchors = [a.to(device) for a in make_anchors(image_size=224)]

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    log = {"train": [], "val": []}

    for epoch in range(1, num_epochs + 1):
        tr = train_epoch(model, train_loader, criterion, optimizer, device, anchors)
        va = validate(model, val_loader,   criterion, device, anchors)

        log["train"].append({"epoch": epoch, **tr})
        log["val"].append({"epoch": epoch, **va})
        print(f"Epoch {epoch:03d} | train_loss={tr['loss']:.4f}  val_loss={va['loss']:.4f}")

        if va["loss"] < best_val:
            best_val = va["loss"]
            torch.save(model.state_dict(), results_dir / "best_model.pth")

        with open(results_dir / "training_log.json", "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
