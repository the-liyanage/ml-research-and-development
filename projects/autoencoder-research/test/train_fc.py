import torch
import torch.nn as nn

import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


from pathlib import Path
import sys

# import model 
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from models.fc_autoencoder import FCAutoencoder

# device 
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


# dataset transformation
transform = transforms.ToTensor()

# load MNIST
dataset = datasets.MNIST(
    root = "projects/autoencoder-research/data",
    train = True, 
    transform = transform,
    download = True
)

# dataloader
loader = DataLoader(
    dataset,
    batch_size = 64, 
    shuffle = True
)

# initialize model 
model = FCAutoencoder().to(device)

# reconstruction loss
criterion = nn.MSELoss()


# optimizer 
optimizer = torch.optim.Adam(
    model.parameters(),
    lr = 0.001
)

# number of training epochs
num_epochs = 10

# training loop
for epoch in range(num_epochs):
    model.train()
    
    running_loss = 0.0
    
    for images, labels in loader:
        images = images.to(device)
        
        # forward pass
        outputs = model(images)
        
        # calculate reconstruction loss
        loss = criterion(outputs, images)
        
        # backpropagation 
        optimizer.zero_grad()
        loss.backward()
        
        # update model parameters
        optimizer.step()
        
        running_loss += loss.item()
        
    epoch_loss = running_loss/ len(loader)
    
    
    print(
        f"Epoch [{epoch +1} /{num_epochs}],"
        f"Loss: {epoch_loss:.6f}"
    )
    
# evaluation mode
model.eval()

# get a batch of test images
test_dataset = datasets.MNIST(
    root= "projects/autoencoder-research/data",
    train = False,
    transform = transform,
    download = True
)


test_loader = DataLoader(
    test_dataset,
    batch_size = 8,
    shuffle = True
)

images, labels = next(iter(test_loader))

images = images.to(device)

# generate reconstructions
with torch.no_grad():
    reconstructed = model(images)
    
    
# move tensors to CPU for visualization
images = images.cpu()
reconstructed = reconstructed.cpu()


# plt original and reconstructed images
fig, axes = plt.subplots(2, 8, figsize=(14, 4))

for i in range(8):
    axes[0, i].imshow(images[i].squeeze(), cmap = "gray")
    axes[0, i].set_title("Original")
    axes[0, i].axis("off")
    
    
    axes[1, i].imshow(reconstructed[i].squeeze(), cmap ="gray")
    axes[1, i].set_title("Reconstructed")
    axes[1, i].axis("off")
    
plt.tight_layout()
plt.show()