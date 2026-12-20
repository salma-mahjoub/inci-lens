"""Faster R-CNN (torchvision): model, data and prediction.

Imports PyTorch, so it is only loaded when this detector is used.
"""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

MAX_SIDE = 800  # longest side of the photo seen by the network
TRAIN_SHORT_SIDES = (480, 512, 544, 576, 608, 640)  # multi-scale training; the last is used at test
CLASSES = 2  # background + ingredients


def torch_device(device: str) -> str:
    """Ultralytics names the first GPU "0"; PyTorch calls it "cuda"."""
    return "cuda" if device.isdigit() else device


def build_model(pretrained: bool = True, small: bool = False) -> torch.nn.Module:
    """Faster R-CNN with a ResNet-50 FPN backbone, or a light MobileNet one for quick checks."""
    options = {
        "min_size": TRAIN_SHORT_SIDES,
        "max_size": MAX_SIDE,
        "box_score_thresh": 0.001,  # keep weak boxes: the scoring script applies its own threshold
    }
    builder = fasterrcnn_mobilenet_v3_large_fpn if small else fasterrcnn_resnet50_fpn_v2
    weights = (
        {"weights": "DEFAULT", "weights_backbone": None}
        if pretrained
        else {
            "weights": None,
            "weights_backbone": None,
        }
    )
    model = builder(**weights, **options)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, CLASSES)
    return model


class YoloFolderDataset(Dataset):
    """Photos and boxes of one split of the YOLO folder, in the format torchvision expects."""

    def __init__(
        self, folder: Path, split: str, train: bool = False, limit: int | None = None
    ) -> None:
        self.photos = sorted((folder / "images" / split).glob("*.jpg"))[:limit]
        self.label_dir = folder / "labels" / split
        self.train = train

    def __len__(self) -> int:
        return len(self.photos)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict]:
        photo = self.photos[index]
        image = cv2.cvtColor(cv2.imread(str(photo.resolve())), cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        rows = np.loadtxt(self.label_dir / f"{photo.stem}.txt", ndmin=2)
        centre, size = rows[:, 1:3], rows[:, 3:5]
        boxes = np.concatenate([centre - size / 2, centre + size / 2], axis=1) * [
            width,
            height,
            width,
            height,
        ]
        if self.train:  # light brightness and contrast changes; no flip, text must not be mirrored
            image = np.clip(
                image * random.uniform(0.7, 1.3) + random.uniform(-25, 25), 0, 255
            ).astype(np.uint8)
        tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.ones(len(boxes), dtype=torch.int64),
        }
        return tensor, target


def collate(batch: list) -> tuple:
    return tuple(zip(*batch, strict=True))


@torch.no_grad()
def detect(
    model: torch.nn.Module, images: list[torch.Tensor], device: str
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Boxes (as fractions of each photo) and scores found on each photo."""
    model.eval()
    outputs = model([image.to(device) for image in images])
    found = []
    for image, output in zip(images, outputs, strict=True):
        height, width = image.shape[1:]
        boxes = output["boxes"].cpu().numpy() / [width, height, width, height]
        found.append((boxes.astype(float), output["scores"].cpu().numpy().astype(float)))
    return found


def load_detector(weights: Path | str, device: str = "cpu"):
    """A function that finds the ingredient list on an RGB photo: (boxes, scores), boxes being
    (xmin, ymin, xmax, ymax) as fractions of the photo, best score first."""
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device).eval()

    def predict(photo_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tensor = torch.from_numpy(photo_rgb).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            return detect(model, [tensor], device)[0]

    return predict
