import json
import math
import os
from typing import Literal, Tuple, Dict, Any, List

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


def _gaussian2d(h: int, w: int, cx: float, cy: float, sigma: float) -> np.ndarray:
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    d2 = (yy - cy) * (yy - cy) + (xx - cx) * (xx - cx)
    g = np.exp(-0.5 * d2 / (sigma * sigma))
    return g


class KeypointDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        annotation_file: str,
        output_type: Literal["heatmap", "regression"] = "heatmap",
        heatmap_size: int = 64,
        sigma: float = 2.0,
        normalize_regression: bool = True,
        transform=None,
    ):
        self.image_dir = image_dir
        self.output_type = output_type
        self.heatmap_size = heatmap_size
        self.sigma = float(sigma)
        self.normalize_regression = normalize_regression
        self.transform = transform

        with open(annotation_file, "r") as f:
            anns = json.load(f)

        self.items = anns["images"]
        self.keypoint_names = anns.get("keypoint_names", ["head", "left_hand", "right_hand", "left_foot", "right_foot"])
        self.num_keypoints = anns.get("num_keypoints", len(self.keypoint_names))

        if len(self.items) == 0:
            raise RuntimeError("Empty dataset.")
        sample_path = os.path.join(self.image_dir, self.items[0]["file_name"])
        with Image.open(sample_path) as im:
            self.H_img, self.W_img = im.size[1], im.size[0]

    def __len__(self):
        return len(self.items)

    def generate_heatmap(self, keypoints: np.ndarray, height: int, width: int) -> torch.Tensor:
        sx = width / float(self.W_img)
        sy = height / float(self.H_img)

        heatmaps = []
        for (x, y) in keypoints:
            cx = x * sx
            cy = y * sy
            g = _gaussian2d(height, width, cx, cy, self.sigma)
            heatmaps.append(g)
        heatmaps = np.stack(heatmaps, axis=0)  
        heatmaps = np.clip(heatmaps, 0.0, 1.0).astype(np.float32)
        return torch.from_numpy(heatmaps)

    def _pil_to_tensor(self, img: Image.Image) -> torch.Tensor:
        arr = np.array(img, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = arr[None, :, :]
        else:
            arr = arr[..., :1].transpose(2, 0, 1)
        return torch.from_numpy(arr)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        item = self.items[idx]
        path = os.path.join(self.image_dir, item["file_name"])
        with Image.open(path) as im:
            im = im.convert("L")  
            image = self._pil_to_tensor(im) 

        keypoints = np.array(item["keypoints"], dtype=np.float32)  
        if self.output_type == "heatmap":
            targets = self.generate_heatmap(keypoints, self.heatmap_size, self.heatmap_size) 
        else:
            if self.normalize_regression:
                kx = keypoints[:, 0] / float(self.W_img)
                ky = keypoints[:, 1] / float(self.H_img)
                kp = np.stack([kx, ky], axis=1).reshape(-1).astype(np.float32)
            else:
                kp = keypoints.reshape(-1).astype(np.float32)
            targets = torch.from_numpy(kp)  

        if self.transform is not None:
            image = self.transform(image)

        meta = {
            "image_id": item.get("id", idx),
            "file_name": item["file_name"],
            "orig_size": (self.H_img, self.W_img),
            "keypoint_names": self.keypoint_names,
        }
        return image, targets, meta