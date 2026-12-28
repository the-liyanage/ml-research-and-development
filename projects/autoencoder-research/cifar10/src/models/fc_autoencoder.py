import torch
import torch.nn as nn

class FCAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Encoder: compress the input
        self.encoder = nn.Sequential(
            nn.Linear(3072, 256),
            nn.ReLU(),
            
            nn.Linear(256, 128),
            nn.ReLU(),
            
            nn.Linear(128,32)
        )
        
        # Decoder: reconstruct the input 
        self.decoder = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(),
            
            nn.Linear(128, 256),
            nn.ReLU(),
            
            nn.Linear(256, 3072),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        
        # flatten image 
        x = x.view(x.size(0), -1)
        
        # compress
        encoded = self.encoder(x)
        
        # reconstruct 
        decoded = self.decoder(encoded)
        
        # restore image dimensions 
        decoded = decoded.view(-1, 3, 32, 32)
        
        
        return decoded