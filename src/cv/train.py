"""Train the CV model and save models/cv_model.pth.

Example (from the project root):
    python src/cv/train.py --data-dir data/raw --csv-dir data/splits \
        --arch resnet50 --warmup-epochs 3 --epochs 15
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import IMG_SIZE, PROJECT_ROOT, ROOM_TYPES, STYLES, RoomDataset
from model import RoomStyleNet


def run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    tot = rc = sc = loss_sum = 0
    with torch.set_grad_enabled(train):
        for x, r, s in loader:
            x, r, s = x.to(device), r.to(device), s.to(device)
            out_r, out_s = model(x)
            loss = criterion(out_r, r) + criterion(out_s, s)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            n = x.size(0)
            tot += n
            loss_sum += loss.item() * n
            rc += (out_r.argmax(1) == r).sum().item()
            sc += (out_s.argmax(1) == s).sum().item()
    return loss_sum / tot, rc / tot, sc / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw", help="folder containing room_type sub-folders")
    ap.add_argument("--csv-dir", default=".", help="folder with train_data.csv / val_data.csv")
    ap.add_argument("--arch", default="resnet50", choices=["resnet18", "resnet50"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--warmup-epochs", type=int, default=3, help="epochs with frozen backbone")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "models" / "cv_model.pth"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    csv_dir = Path(args.csv_dir)
    train_ds = RoomDataset(csv_dir / "train_data.csv", args.data_dir, train=True)
    val_ds = RoomDataset(csv_dir / "val_data.csv", args.data_dir, train=False)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, args.batch_size, num_workers=args.workers)

    model = RoomStyleNet(len(ROOM_TYPES), len(STYLES), args.arch).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    head_params = list(model.room_head.parameters()) + list(model.style_head.parameters())
    optimizer = torch.optim.AdamW(head_params, lr=args.lr_head, weight_decay=1e-4)
    scheduler = None

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best, history = 0.0, []

    for epoch in range(1, args.epochs + 1):
        if epoch == 1 and args.warmup_epochs > 0:
            model.freeze_backbone(True)
        if epoch == args.warmup_epochs + 1:
            model.freeze_backbone(False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_finetune, weight_decay=1e-4)
            remaining = args.epochs - args.warmup_epochs
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(remaining, 1))

        t0 = time.time()
        tr = run_epoch(model, train_dl, device, criterion, optimizer)
        va = run_epoch(model, val_dl, device, criterion)
        if scheduler:
            scheduler.step()

        score = (va[1] + va[2]) / 2
        history.append({"epoch": epoch, "train": tr, "val": va})
        print(f"epoch {epoch:02d}/{args.epochs} | train loss {tr[0]:.3f} room {tr[1]:.3f} style {tr[2]:.3f} "
              f"| val loss {va[0]:.3f} room {va[1]:.3f} style {va[2]:.3f} | {time.time()-t0:.0f}s")

        if score > best:
            best = score
            torch.save({
                "state_dict": model.state_dict(),
                "arch": args.arch,
                "room_types": ROOM_TYPES,
                "styles": STYLES,
                "img_size": IMG_SIZE,
                "val_room_acc": va[1],
                "val_style_acc": va[2],
            }, out_path)
            print(f"  saved best model -> {out_path}")

    with open(out_path.with_suffix(".history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print("done. best mean val accuracy:", round(best, 4))


if __name__ == "__main__":
    main()