import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


DATA_DIR = "data"
TEST_DIR = os.path.join(DATA_DIR, "test")
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "resnet18_intel_best.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def get_dataloader():
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    return test_loader, test_dataset.classes


def load_model(num_classes: int):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def evaluate_model():
    loader, class_names = get_dataloader()
    model = load_model(num_classes=len(class_names))

    all_preds = []
    all_labels = []

    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        correct += (preds == labels).sum().item()
        total += labels.size(0)

    overall_acc = correct / total * 100.0
    print(f"Overall Test Accuracy: {overall_acc:.2f}%\n")

    cm = confusion_matrix(all_labels, all_preds)
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100.0

    print("Per-class accuracy:")
    for idx, cname in enumerate(class_names):
        correct_c = cm[idx, idx]
        total_c = cm[idx, :].sum()
        print(f"  {cname:<10}: {per_class_acc[idx]:5.2f}%  ({correct_c}/{total_c})")

    return cm, per_class_acc, class_names


def plot_confusion_matrix(cm, class_names):
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    out_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def plot_per_class_accuracy(per_class_acc, class_names):
    plt.figure(figsize=(8, 4))
    x = np.arange(len(class_names))
    plt.bar(x, per_class_acc)
    plt.xticks(x, class_names)
    plt.ylim(0, 100)
    plt.ylabel("Accuracy (%)")
    plt.title("Per-class Accuracy")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    out_path = os.path.join(MODELS_DIR, "per_class_accuracy.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    cm, per_class_acc, class_names = evaluate_model()
    plot_confusion_matrix(cm, class_names)
    plot_per_class_accuracy(per_class_acc, class_names)


if __name__ == "__main__":
    main()
