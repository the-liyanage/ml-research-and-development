import torch
import torch.nn as nn

 # nn.module --> base class for pytorch nn models
class CNNAutoencoder(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        
        # Encoder 
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            
            nn.Flatten(),
            
            nn.Linear(32 * 8 * 8, 32)
            
            
            
            
        )
        
        
        # Decoder 
        self.decoder = nn.Sequential(
            nn.Linear(32, 32* 8 * 8),
            nn.Unflatten(1,(32, 8, 8)),
            
            nn.ConvTranspose2d(
                32, 16, 
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            
            nn.ReLU(),
            
            nn.ConvTranspose2d(
                16, 3,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
                
            ),
            nn.Sigmoid()
            
            
        )
        
    def forward(self, x):
        
        # Eccode
        encoded = self.encoder(x)
        
        # Decode 
        decoded = self.decoder(encoded)
        
        
        return decoded
        
        