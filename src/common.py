"""Shared constants and helpers for the dog breed classifier."""
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

# 10 breeds selected from the 120 breeds of the Kaggle Dog Breed Identification dataset
BREEDS = [
    "shih-tzu", "cocker_spaniel", "borzoi",
    "golden_retriever", "labrador_retriever",
    "siberian_husky", "pug", "german_shepherd",
    "chihuahua", "french_bulldog",
]

# Statistics of ImageNet: the pretrained ResNet expects exactly this normalization
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_transform():
    """Training transform: resize + augmentations + normalization."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform():
    """Validation/test transform: no augmentations, only resize + normalization."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def build_model(num_classes, pretrained):
    """ResNet18 with the last fully connected layer replaced by a new one."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def predict_all(model, loader, device):
    """Run the model over a loader, return (true labels, predicted labels)."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            y_pred.extend(outputs.argmax(1).cpu().numpy())
            y_true.extend(labels.numpy())
    return np.array(y_true), np.array(y_pred)
