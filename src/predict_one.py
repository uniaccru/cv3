"""Classify a single photo and print the top-3 breeds.

Usage:
    python src/predict_one.py path/to/photo.jpg --weights outputs
"""
import argparse
import os

import torch
import torch.nn.functional as F
from PIL import Image

from common import build_model, eval_transform, get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--weights", default="outputs")
    args = parser.parse_args()

    device = get_device()
    class_names = torch.load(os.path.join(args.weights, "dog_classes.pth"))
    model = build_model(len(class_names), pretrained=False)
    model.load_state_dict(torch.load(os.path.join(args.weights, "dog_resnet18.pth"), map_location=device))
    model = model.to(device).eval()

    img = Image.open(args.image).convert("RGB")
    x = eval_transform()(img).unsqueeze(0).to(device)  # add batch dimension
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
    top_p, top_i = probs.topk(3)
    for p, i in zip(top_p, top_i):
        print(f"{class_names[i]}: {p.item():.1%}")


if __name__ == "__main__":
    main()
