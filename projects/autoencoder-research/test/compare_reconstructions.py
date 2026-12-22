import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


from pathlib import Path
import sys

# Project paths
project_root = Path(__file__).resolve().parents[1]
src_path = project_root / "src"

sys.path.insert(0, str(src_path))

# paths - trained models
results_path = project_root/ "results"

fc_checkpoint = results_path / "fc_fashion_mnist.pth"
cnn_checkpoint = results_path / "cnn_fashion_mnist.pth"




# import models
from models.fc_autoencoder import FCAutoencoder
from models.cnn_autoencoder import CNNAutoencoder

# select device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


# setting up datasets

transform = transforms.ToTensor()

test_dataset = datasets.FashionMNIST(
    root = (project_root/ "data"),
    train = False,
    download = True, 
    transform = transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size = 64, 
    shuffle = False
)

images, labels  = next(iter(test_loader))

print("Images:", images.shape)
print("Labels:", labels.shape)


# initalize models
fc_model = FCAutoencoder().to(device)
cnn_model = CNNAutoencoder().to(device)

fc_model.load_state_dict(
    torch.load(fc_checkpoint, map_location = device, weights_only= True)
)

cnn_model.load_state_dict(
    torch.load(cnn_checkpoint, map_location=device, weights_only=True)
)

fc_model.eval()
cnn_model.eval()


images, labels = next(iter(test_loader))
images = images.to(device)

with torch.no_grad():
    fc_reconstructed = fc_model(images)
    
    cnn_reconstructed = cnn_model(images)
    
    
print("Original:", images.shape)
print("FC:", fc_reconstructed.shape)
print("CNN:", cnn_reconstructed.shape)




# VISUALIZATIONS 

# move tensors to CPU for plotting 
original = images.cpu()
fc_output = fc_reconstructed.cpu()
cnn_output = cnn_reconstructed.cpu()


fig, axes = plt.subplots(10, 3, figsize=(8, 20))


for i in range(10):
    # Original
    axes[i, 0].imshow(original[i].squeeze(), cmap="gray")
    axes[i, 0].set_title("Original")

    # FC reconstruction
    axes[i, 1].imshow(fc_output[i].squeeze(), cmap="gray")
    axes[i, 1].set_title("FC")

    # CNN reconstruction
    axes[i, 2].imshow(cnn_output[i].squeeze(), cmap="gray")
    axes[i, 2].set_title("CNN")
    
    # Remove axes
    for j in range(3):
        axes[i, j].axis("off")
plt.tight_layout()

plt.savefig(
    results_path / "fashion_mnist_fc_vs_cnn_comparison.png",
    dpi = 150, 
    bbox_inches = "tight"
)

plt.show()
    