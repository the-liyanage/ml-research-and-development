import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from pathlib import Path


# Project paths
project_root = Path(__file__).resolve().parents[1]
data_path = project_root / "data"


# convert images to tensors
transform = transforms.ToTensor()

# load CIFAR - 10 training dataset
train_dataset = datasets.CIFAR10(
    root = data_path,
    train = True, 
    download = True, 
    transform = transform
)

# load CIFAR - 10 test dataset
test_dataset = datasets.CIFAR10(
    root = data_path,
    train = False,
    download = True, 
    transform = transform
)


# create DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size = 64, 
    shuffle = True
)

# insepct dataset
print("Training samples:", len(train_dataset))
print("Testing samples:,", len(test_dataset))

print("Classes:", train_dataset.classes)


# inspect one image
image, label = train_dataset[0]

print("\nSingle image transformation:")
print("Image shape:", image.shape)
print("Image dtype:", image.dtype)
print("Image minimum:", image.min().item())
print("Image maximum:", image.max().item())
print("Label:", label)
print("Class:", train_dataset.classes[label])


# inspect one batch
images, labels =  next(iter(train_loader))

print("\nBatch information:")
print("Images shape:", images.shape)
print("Labels shape", labels.shape)