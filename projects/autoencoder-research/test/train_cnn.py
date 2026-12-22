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

from models.cnn_autoencoder import CNNAutoencoder


# device 
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# dataset transformation
transform = transforms.ToTensor()


# load Fashion/MNIST training dataset
dataset = datasets.FashionMNIST(
    root = "projects/autoencoder-research/data",
    train = True, 
    transform  = transform, 
    download = True
)

# training dataloadeer
loader = DataLoader(
    dataset,
    batch_size = 64, 
    shuffle = True
)

# initialize model
model = CNNAutoencoder().to(device)

# reconstruction loss
criterion = nn.MSELoss()

# optimizer 
optimizer = torch.optim.Adam(
    model.parameters(),
    lr = 0.001
)

# number of epochs
num_epochs = 20


# load Fashion/MNIST test dataset
test_dataset = datasets.FashionMNIST(
    root = "projects/autoencoder-research/data",
    train = False,
    transform = transform,
    download = True
    
)

# test dataloader
test_dataloader = DataLoader(
    test_dataset,
    batch_size = 64, 
    shuffle = False
)


# 1. TRAINING AND TESTING
for epoch in range(num_epochs):
    
    # TRAINING 
    model.train()
    
    running_loss = 0.0
    
    for images, _ in loader:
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
    
    epoch_loss = running_loss / len(loader)
    
    
    # TESTING
    model.eval()
    
    total_test_loss = 0.0
    
    with torch.no_grad():
        for images, _ in test_dataloader:
            
            
            images = images.to(device)
            
            outputs = model(images)
            
            loss = criterion(outputs, images)
            
            total_test_loss += loss.item() * images.size(0)
            
        test_loss = total_test_loss / len(test_dataset)
        
    # print both losses 
    print(
        f"Epoch [{epoch + 1}/{num_epochs}], "
        f"Training Loss: {epoch_loss:.6f}, "
        f"Test Loss: {test_loss:.6f}"
        )


# 2. SAVE TRAINED MODEL
results_dir = Path(__file__).resolve().parents[1] / "results"
results_dir.mkdir(parents=True, exist_ok=True)

torch.save(
    model.state_dict(),
    results_dir / "cnn_fashion_mnist.pth"
)

print("Model saved successfully!")


# 3. GENERATE RECONSTRUCTIONS FOR VISUALIZATION

images, labels = next(iter(test_dataloader))

images = images.to(device)

with torch.no_grad():
    reconstructed = model(images)

# move tensors to CPU for visualization
images = images.cpu()
reconstructed = reconstructed.cpu()

# plot original and reconstructed images
fig, axes = plt.subplots(2, 8, figsize=(14, 4))

for i in range(8):

    axes[0, i].imshow(images[i].squeeze(), cmap="gray")
    axes[0, i].set_title("Original")
    axes[0, i].axis("off")

    axes[1, i].imshow(reconstructed[i].squeeze(), cmap="gray")
    axes[1, i].set_title("Reconstructed")
    axes[1, i].axis("off")

plt.tight_layout()

plt.savefig(
    results_dir / "cnn_fashion_mnist_reconstructions.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()