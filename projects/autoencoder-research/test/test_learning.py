import torch
import torch.nn as nn


from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]/ "src")
    
    
)

from models.fc_autoencoder import FCAutoencoder

# select device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# load MNIST
transform = transforms.ToTensor()

dataset = datasets.MNIST(
    root="./projects/autoencoder-research/data",
    train = True, 
    download = True,
    transform = transform
)

loader = DataLoader(
    dataset,
    batch_size = 64, 
    shuffle = True
)


# initialize model
model = FCAutoencoder().to(device)

# define loss function
criterion = nn.MSELoss()

# define optimiser
optimizer = torch.optim.Adam(
    model.parameters(),
    lr = 0.001
)

# get one batch
images, labels = next(iter(loader))
images = images.to(device)

# forward propagation 
reconstructed = model(images)

# calculate reconstruction loss
loss = criterion(reconstructed, images)

print("Initial loss:", loss.item())

# Backpropagation
optimizer.zero_grad()

loss.backward()

# inspect gradients
first_layer = model.encoder[0]

print(
    "Gradient mean",
    first_layer.weight.grad.abs().mean().item()
)


# update the model parameters
optimizer.step()

# check loss again
with torch.no_grad():
    
    reconstructed = model(images)
    updated_loss = criterion(reconstructed, images)
    
    
print("Loss after one update:", updated_loss.item())