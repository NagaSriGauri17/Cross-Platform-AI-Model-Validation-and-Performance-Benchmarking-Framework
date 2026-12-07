import sys
import glob
import torch
from PIL import Image
from src.model_loader import load_model

WNID_TO_IDX = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}

per_class = int(sys.argv[1]) if len(sys.argv) > 1 else 20  # 0 = all images

model, preprocess, cats = load_model()

print("Label mapping check:")
for wnid, idx in WNID_TO_IDX.items():
    print(f"  {wnid} -> {idx} -> {cats[idx]}")

items = []
for wnid, idx in WNID_TO_IDX.items():
    files = sorted(glob.glob(f"datasets/imagenette2-320/val/{wnid}/*.JPEG"))
    if per_class > 0:
        files = files[:per_class]
    items += [(f, idx) for f in files]
print(f"\nEvaluating {len(items)} images...")

correct = 0
batch_size = 32
for start in range(0, len(items), batch_size):
    chunk = items[start:start + batch_size]
    x = torch.stack([preprocess(Image.open(f).convert("RGB")) for f, _ in chunk])
    with torch.inference_mode():
        pred = model(x).argmax(dim=1)
    labels = torch.tensor([idx for _, idx in chunk])
    correct += (pred == labels).sum().item()

print(f"Top-1 accuracy: {correct}/{len(items)} = {correct / len(items):.3f}")
