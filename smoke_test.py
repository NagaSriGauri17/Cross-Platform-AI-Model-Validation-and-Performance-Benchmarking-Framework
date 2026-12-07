from PIL import Image
import torch
from src.model_loader import load_model

model, preprocess, categories = load_model()

img = Image.open("datasets/dog.jpg").convert("RGB")
x = preprocess(img).unsqueeze(0)
print("input shape:", tuple(x.shape))

with torch.inference_mode():
    logits = model(x)
print("output shape:", tuple(logits.shape))

probs = logits.softmax(dim=1)[0]
top_p, top_i = probs.topk(5)
for p, i in zip(top_p, top_i):
    print(f"{categories[i]}: {p:.4f}")
