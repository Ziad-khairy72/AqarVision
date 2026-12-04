"""Evaluate models/cv_model.pth on test_data.csv.

    python src/cv/evaluate.py --data-dir data/raw --csv-dir data/splits
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from dataset import PROJECT_ROOT, RoomDataset
from model import RoomStyleNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--csv-dir", default=".")
    ap.add_argument("--ckpt", default=str(PROJECT_ROOT / "models" / "cv_model.pth"))
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    rooms, styles = ck["room_types"], ck["styles"]
    model = RoomStyleNet(len(rooms), len(styles), ck["arch"], pretrained=False).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    ds = RoomDataset(Path(args.csv_dir) / "test_data.csv", args.data_dir, train=False)
    dl = DataLoader(ds, args.batch_size, num_workers=2)

    yr, pr, ys, ps = [], [], [], []
    with torch.no_grad():
        for x, r, s in dl:
            o_r, o_s = model(x.to(device))
            yr += r.tolist(); ys += s.tolist()
            pr += o_r.argmax(1).cpu().tolist(); ps += o_s.argmax(1).cpu().tolist()

    for name, y, p, names in [("ROOM TYPE", yr, pr, rooms), ("STYLE", ys, ps, styles)]:
        print(f"\n===== {name} =====")
        print("accuracy:", round(float(np.mean(np.array(y) == np.array(p))), 4))
        print(classification_report(y, p, target_names=names, digits=3))
        print("confusion matrix:\n", confusion_matrix(y, p))


if __name__ == "__main__":
    main()