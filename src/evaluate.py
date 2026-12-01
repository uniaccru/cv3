"""Evaluate the trained model on our own test set (data/test/<breed>/*.jpg).

Usage:
    python src/evaluate.py --weights outputs --test data/test
"""
import argparse
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

from common import build_model, eval_transform, get_device, predict_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="outputs", help="folder with dog_resnet18.pth and dog_classes.pth")
    parser.add_argument("--test", default="data/test")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    device = get_device()
    class_names = torch.load(os.path.join(args.weights, "dog_classes.pth"))
    model = build_model(len(class_names), pretrained=False)
    model.load_state_dict(torch.load(os.path.join(args.weights, "dog_resnet18.pth"), map_location=device))
    model = model.to(device).eval()

    test_data = datasets.ImageFolder(args.test, transform=eval_transform())
    # class folders must match the training ones, otherwise label numbers would shift
    assert test_data.classes == class_names, "class folders in test do not match the training classes"
    print("photos:", len(test_data), dict(Counter(test_data.targets)))
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    y_true, y_pred = predict_all(model, test_loader, device)
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report_test.txt"), "w") as f:
        f.write(report)

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=class_names).plot(
        ax=ax, xticks_rotation=90, colorbar=False)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "confusion_test.png"), dpi=150)
    plt.close()

    # show misclassified photos
    wrong = np.where(y_true != y_pred)[0]
    print("errors:", len(wrong), "of", len(y_true))
    if len(wrong) == 0:
        return
    n = min(len(wrong), 12)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, idx in zip(axes, wrong[:n]):
        path, _ = test_data.samples[idx]
        ax.imshow(Image.open(path).convert("RGB"))
        ax.set_title(f"true: {class_names[y_true[idx]]}\npred: {class_names[y_pred[idx]]}", fontsize=9)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "test_errors.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
