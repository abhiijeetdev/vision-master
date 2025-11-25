import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_test_loader(batch_size: int = 64):
    data_dir = "data/test"

    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],   # standard ImageNet stats
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_dataset = datasets.ImageFolder(data_dir, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return test_loader, test_dataset.classes

def load_model(num_classes: int, device):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    state_dict = torch.load("models/resnet18_intel.pth", map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model

@torch.no_grad()
def evaluate():
    device = get_device()
    print(f"Using device: {device}")

    test_loader, class_names = get_test_loader()
    model = load_model(num_classes=len(class_names), device=device)

    total = 0
    correct = 0

    class_correct = {cls: 0 for cls in class_names}
    class_total = {cls: 0 for cls in class_names}

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (preds == labels).sum().item()

        for label, pred in zip(labels, preds):
            cls_name = class_names[label.item()]
            class_total[cls_name] += 1
            if label == pred:
                class_correct[cls_name] += 1

    overall_acc = 100.0 * correct / total
    print(f"\nOverall Test Accuracy: {overall_acc:.2f}%\n")

    print("Per-class accuracy:")
    for cls in class_names:
        if class_total[cls] == 0:
            acc = 0.0
        else:
            acc = 100.0 * class_correct[cls] / class_total[cls]
        print(f"  {cls:10s} : {acc:5.2f}%  ({class_correct[cls]}/{class_total[cls]})")

if __name__ == "__main__":
    evaluate()
