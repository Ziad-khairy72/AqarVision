"""Inference helper for the backend (FastAPI) and the UI.

    from src.cv.predict import predict_image
    predict_image("kitchen.jpg")
    # {"room_type": "kitchen", "room_confidence": 0.97,
    #  "style": "modern", "style_confidence": 0.81, "confidence": 0.89,
    #  "room_probs": {...}, "style_probs": {...}}

`predict_image` accepts a file path, raw bytes (e.g. `await file.read()` in
FastAPI), a file-like object, or a PIL image.
"""
import io
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

try:                                   # imported as a package: src.cv.predict
    from .model import RoomStyleNet
except ImportError:                    # run as a plain script from src/cv
    from model import RoomStyleNet

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "cv_model.pth"
_MEAN, _STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

_cache = {}


def _load(model_path=MODEL_PATH):
    key = str(model_path)
    if key not in _cache:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(model_path, map_location=device, weights_only=True)
        model = RoomStyleNet(len(ck["room_types"]), len(ck["styles"]), ck["arch"], pretrained=False)
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        tf = transforms.Compose([
            transforms.Resize((ck["img_size"], ck["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ])
        _cache[key] = (model, ck["room_types"], ck["styles"], tf, device)
    return _cache[key]


def _to_pil(image):
    if isinstance(image, Image.Image):
        img = image
    elif isinstance(image, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image))
    else:
        img = Image.open(image)   # path or file-like
    return ImageOps.exif_transpose(img).convert("RGB")


@torch.no_grad()
def predict_image(image, model_path=MODEL_PATH) -> dict:
    model, rooms, styles, tf, device = _load(model_path)
    x = tf(_to_pil(image)).unsqueeze(0).to(device)
    out_r, out_s = model(x)
    pr = torch.softmax(out_r, 1)[0].cpu()
    ps = torch.softmax(out_s, 1)[0].cpu()
    ri, si = int(pr.argmax()), int(ps.argmax())
    return {
        "room_type": rooms[ri],
        "room_confidence": round(float(pr[ri]), 4),
        "style": styles[si],
        "style_confidence": round(float(ps[si]), 4),
        "confidence": round(float((pr[ri] + ps[si]) / 2), 4),
        "room_probs": {n: round(float(p), 4) for n, p in zip(rooms, pr)},
        "style_probs": {n: round(float(p), 4) for n, p in zip(styles, ps)},
    }


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(predict_image(sys.argv[1]), indent=2, ensure_ascii=False))