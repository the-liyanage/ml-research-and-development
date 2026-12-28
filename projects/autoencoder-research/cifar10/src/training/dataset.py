
import torch

from torchvision import datasets, transforms
from torch.utils.data import random_split, DataLoader


def get_cifar10_loaders(batch_size=64):

    transform = transforms.ToTensor()

    # Load the original training dataset
    full_train_dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    # Split into training and validation datasets
    train_size = 45000
    val_size = 5000

    generator = torch.Generator().manual_seed(42)

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=generator
    )

    # Load the official test dataset separately
    test_dataset = datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader
