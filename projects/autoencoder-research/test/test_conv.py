import torch
import torch.nn as nn


# create  a sample MNIST-shaped input
x = torch.randn(1, 1, 28, 28)


encoder = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
    nn.ReLU(),
    
    nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
    nn.ReLU(),
    
    nn.Flatten(),
    
    nn.Linear(32 * 7 * 7, 32)
)

decoder = nn.Sequential(
    nn.Linear(32, 32 * 7 * 7),
    nn.Unflatten(1, (32, 7, 7)),
    
    nn.ConvTranspose2d(
        32, 16, kernel_size=3, stride=2, padding=1, output_padding=1
    ),
    nn.ReLU(),
    
    
    nn.ConvTranspose2d(
        16, 1, kernel_size=3, stride=2, padding=1, output_padding=1
        
    ),
    nn.Sigmoid()
)


# pass input through convolution
latent = encoder(x)

print("Input shape:", x.shape)
print("Latent shape:", latent.shape)

output = decoder(latent)
print("Output shape:", output.shape)

