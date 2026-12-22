import torch
import torch.nn as nn


class CNNAutoencoder(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            
            nn.Flatten(),
            
            nn.Linear(32 * 7 * 7, 32 )
            
        )
        
        # Decoder
        self.decoder = nn.Sequential(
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
        
    def forward(self, x):
        
        # Encode
        encoded = self.encoder(x)
        
        # Decode
        decoded = self.decoder(encoded)
        
        
        return decoded