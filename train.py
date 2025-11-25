import os
import time
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm


# -----------------------------
# Config
# -----------------------------
DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODELS_DIR = "models"

NUM_EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 1e-4
NUM_WORKERS = 4  # if crashes, reduce to 2 or 0

os.makedirs(MODELS_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# -----------------------------
# Data transforms
# -----------------------------
input_size = 224

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(input_size, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet stats
        std=[0.229, 0.224, 0.225]
    ),
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(input_size),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# -----------------------------
# Datasets & loaders
# -----------------------------
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

class_names = train_dataset.classes
num_classes = len(class_names)
print(f"Classes: {class_names}")


# -----------------------------
# Model: ResNet18 (pretrained)
# -----------------------------
# For torchvision >= 0.13 style
weights = models.ResNet18_Weights.IMAGENET1K_V1
model = models.resnet18(weights=weights)

# Replace final layer
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, num_classes)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)


# -----------------------------
# Train & eval functions
# -----------------------------
def train_one_epoch(epoch_idx: int):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(train_loader, desc=f"Epoch {epoch_idx+1}/{NUM_EPOCHS}", leave=False)

    for images, labels in loop:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        loop.set_postfix(loss=loss.item())

    epoch_loss = running_loss / total
    epoch_acc = correct / total * 100.0
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate():
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total * 100.0
    return epoch_loss, epoch_acc


# -----------------------------
# Training loop with logging
# -----------------------------
def main():
    history = []
    best_acc = 0.0
    best_model_path = os.path.join(MODELS_DIR, "resnet18_intel_best.pth")
    last_model_path = os.path.join(MODELS_DIR, "resnet18_intel_last.pth")
    log_path = os.path.join(MODELS_DIR, "training_log.json")

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(epoch)
        val_loss, val_acc = evaluate()
        scheduler.step()

        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
            f"| Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% "
            f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% "
            f"| LR: {current_lr:.6f} | Time: {epoch_time:.1f}s"
        )

        # Save last model every epoch
        torch.save(model.state_dict(), last_model_path)

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"🔥 New best model saved at {best_model_path} (Val Acc: {best_acc:.2f}%)")

        # Log metrics
        history.append({
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "train_acc": float(train_acc),
            "val_acc": float(val_acc),
            "lr": float(current_lr),
            "epoch_time_sec": float(epoch_time),
        })

        # Write log to file each epoch (in case training stops midway)
        with open(log_path, "w") as f:
            json.dump(history, f, indent=2)

    print(f"✅ Training finished. Best Val Acc: {best_acc:.2f}%")
    print(f"Best model: {best_model_path}")
    print(f"Last model: {last_model_path}")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()
