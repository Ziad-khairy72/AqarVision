"""Dataset + image transforms for the room-type / style classifier."""
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CV_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CV_DIR.parents[1]

with open(CV_DIR / "classes.json", encoding="utf-8") as f:
    _classes = json.load(f)
ROOM_TYPES = _classes["room_types"]
STYLES = _classes["styles"]

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def resolve_image_path(raw_path: str, data_dir) -> Path:
    """CSV paths look like '../data/raw/kitchen/modern/x.jpg' (sometimes with
    Windows backslashes). Keep only the part after 'raw/' and join it with
    `data_dir` (the folder that contains the room_type sub-folders)."""
    p = str(raw_path).replace("\\", "/")
    idx = p.find("raw/")
    rel = p[idx + 4:] if idx >= 0 else p
    return Path(data_dir) / rel


class RoomDataset(Dataset):
    """Returns (image_tensor, room_type_idx, style_idx)."""

    def __init__(self, csv_path, data_dir, train: bool = False):
        self.df = pd.read_csv(csv_path)
        self.data_dir = Path(data_dir)
        self.tf = get_transforms(train)
        self.room_idx = self.df["room_type"].map(ROOM_TYPES.index).tolist()
        self.style_idx = self.df["style"].map(STYLES.index).tolist()
        self.paths = [resolve_image_path(p, self.data_dir) for p in self.df["image_path"]]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.room_idx[i], self.style_idx[i]