from __future__ import annotations
import json
import os
from typing import Any, Dict, List, Tuple, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class ShapeDetectionDataset(Dataset):
    def __init__(self, image_dir: str, annotation_file: str, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        with open(annotation_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.images = sorted(data["images"], key=lambda x: x["id"])
        anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in data["annotations"]:
            anns_by_img.setdefault(ann["image_id"], []).append(ann)
        self.anns_by_img = anns_by_img
        self.categories = {c["id"]: c["name"] for c in data["categories"]}

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        meta = self.images[idx]
        path = os.path.join(self.image_dir, meta["file_name"])
        image = Image.open(path).convert("RGB")
        w, h = image.size

        anns = self.anns_by_img.get(meta["id"], [])
        boxes, labels = [], []
        for a in anns:
            x1, y1, x2, y2 = a["bbox"]  # XYXY
            x1 = max(0.0, min(float(x1), w - 1))
            y1 = max(0.0, min(float(y1), h - 1))
            x2 = max(0.0, min(float(x2), w - 1))
            y2 = max(0.0, min(float(y2), h - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(int(a["category_id"]))
        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long)

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        target = {"boxes": boxes, "labels": labels, "image_id": meta["id"], "size": (h, w)}
        return image, target


def detection_collate(batch: Sequence[Tuple[torch.Tensor, Dict[str, Any]]]):
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)
    return images, list(targets)
