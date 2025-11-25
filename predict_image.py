import argparse
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from pathlib import Path

from torchvision import datasets

DATA_DIR = "data/test"  # just to reuse class names from here

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_class_names():
    # Reuse ImageFolder only to get consistent class order
    ds = datasets.ImageFolder(
        DATA_DIR,
        transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]),
    )
    return ds.classes

def load_model(class_names, device):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, len(class_names))

    state_dict = torch.load("models/resnet18_intel.pth", map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model

def load_image(image_path: str):
    img = Image.open(image_path).convert("RGB")
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return tfm(img).unsqueeze(0)  # [1, C, H, W]

@torch.no_grad()
def predict(image_path: str):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    device = get_device()
    class_names = load_class_names()
    model = load_model(class_names, device)

    img_tensor = load_image(str(image_path)).to(device)

    outputs = model(img_tensor)
    probs = torch.softmax(outputs, dim=1)
    conf, pred_idx = torch.max(probs, dim=1)

    pred_class = class_names[pred_idx.item()]
    confidence = conf.item() * 100

    print(f"\nImage: {image_path}")
    print(f"Predicted class : {pred_class}")
    print(f"Confidence      : {confidence:.2f}%\n")

    # Show top-3 classes as well
    topk_conf, topk_idx = torch.topk(probs, k=min(3, len(class_names)), dim=1)
    print("Top predictions:")
    for c, idx in zip(topk_conf[0], topk_idx[0]):
        print(f"  {class_names[idx.item()]:10s} : {c.item() * 100:5.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=str, help="Path to image file")
    args = parser.parse_args()

    predict(args.image)
