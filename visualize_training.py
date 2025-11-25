import json
import os

import matplotlib.pyplot as plt


LOG_PATH = os.path.join("models", "training_log.json")


def load_history(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Training log not found: {path}")
    with open(path, "r") as f:
        history = json.load(f)
    return history


def plot_loss(history):
    epochs = [e["epoch"] for e in history]
    train_loss = [e["train_loss"] for e in history]
    val_loss = [e["val_loss"] for e in history]

    plt.figure()
    plt.plot(epochs, train_loss, marker="o", label="Train Loss")
    plt.plot(epochs, val_loss, marker="o", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.grid(True)
    plt.legend()
    out_path = os.path.join("models", "loss_curve.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_accuracy(history):
    epochs = [e["epoch"] for e in history]
    train_acc = [e["train_acc"] for e in history]
    val_acc = [e["val_acc"] for e in history]

    plt.figure()
    plt.plot(epochs, train_acc, marker="o", label="Train Accuracy (%)")
    plt.plot(epochs, val_acc, marker="o", label="Val Accuracy (%)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training vs Validation Accuracy")
    plt.grid(True)
    plt.legend()
    out_path = os.path.join("models", "accuracy_curve.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    history = load_history(LOG_PATH)
    plot_loss(history)
    plot_accuracy(history)


if __name__ == "__main__":
    main()
