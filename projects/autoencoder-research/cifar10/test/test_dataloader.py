from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from training.dataset import get_cifar10_loaders


train_loader, val_loader, test_loader = get_cifar10_loaders()

print("Training samples:", len(train_loader.dataset))
print("Validation samples:", len(val_loader.dataset))
print("Testing samples:", len(test_loader.dataset))

images, labels = next(iter(train_loader))

print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)
print("Image minimum:", images.min().item())
print("Image maximum:", images.max().item())
