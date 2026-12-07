import torch
from torchvision.models import resnet50, ResNet50_Weights


def load_model(weights_name="IMAGENET1K_V2"):
    weights = ResNet50_Weights[weights_name]
    model = resnet50(weights=weights).eval()
    return model, weights.transforms(), weights.meta["categories"]
