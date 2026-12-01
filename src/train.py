"""Fine-tune ResNet18 on data/train, validate on data/val, save weights and plots.

Usage:
    python src/train.py --data data --epochs 10 --out outputs
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

from common import build_model, eval_transform, get_device, predict_all, train_transform


def run_epoch(model, loader, criterion, optimizer, device, train):
    """One pass over the loader. Updates weights only if train=True."""
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)              # forward pass
            loss = criterion(outputs, labels)    # how wrong the network is
            if train:
                optimizer.zero_grad()            # clear gradients of the previous batch
                loss.backward()                  # compute gradients
                optimizer.step()                 # update weights
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, title, axis in (("loss", "Loss", ax[0]), ("acc", "Accuracy", ax[1])):
        axis.plot(epochs, history[f"train_{key}"], label="train")
        axis.plot(epochs, history[f"val_{key}"], label="val")
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = get_device()
    print("device:", device)

    train_data = datasets.ImageFolder(os.path.join(args.data, "train"), transform=train_transform())
    val_data = datasets.ImageFolder(os.path.join(args.data, "val"), transform=eval_transform())
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    class_names = train_data.classes

    model = build_model(len(class_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)  # all layers are trained

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for epoch in range(args.epochs):
        tl, ta = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        vl, va = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        for k, v in zip(history, (tl, vl, ta, va)):
            history[k].append(v)
        print(f"Epoch {epoch + 1}/{args.epochs}  train loss {tl:.3f} acc {ta:.3f} | "
              f"val loss {vl:.3f} acc {va:.3f}")

    torch.save(model.state_dict(), os.path.join(args.out, "dog_resnet18.pth"))
    torch.save(class_names, os.path.join(args.out, "dog_classes.pth"))
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    plot_curves(history, os.path.join(args.out, "curves.png"))

    # final metrics on val
    y_true, y_pred = predict_all(model, val_loader, device)
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    with open(os.path.join(args.out, "report_val.txt"), "w") as f:
        f.write(report)

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=class_names).plot(
        ax=ax, xticks_rotation=90, colorbar=False)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "confusion_val.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
