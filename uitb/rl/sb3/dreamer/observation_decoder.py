import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ObservationDecoder(nn.Module):
    """
    Improved ObservationDecoder with better initialization and optional improvements.
    """
    def __init__(self, latent_dim: int, deter_dim: int, output_shape=(3, 120, 160)):
        super().__init__()
        self.output_shape = output_shape
        self.latent_dim = latent_dim
        self.deter_dim = deter_dim
        
        # Calculate the seed spatial dimensions
        self.seed_h, self.seed_w = 4, 5
        self.seed_channels = 1024
        
        # Initial fully connected layer
        self.fc = nn.Linear(
            latent_dim + deter_dim, 
            self.seed_channels * self.seed_h * self.seed_w
        )
        
        # Deconvolutional layers with proper architecture
        self.deconv = nn.Sequential(
            # 4×5 → 11×13
            nn.ConvTranspose2d(1024, 256, kernel_size=5, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            
            # 11×13 → 25×29  
            nn.ConvTranspose2d(256, 128, kernel_size=5, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            
            # 25×29 → 53×61
            nn.ConvTranspose2d(128, 64, kernel_size=5, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            
            # 53×61 → 110×126
            nn.ConvTranspose2d(64, 32, kernel_size=6, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            
            # Final layer to get exact output channels
            nn.ConvTranspose2d(32, output_shape[0], kernel_size=5, stride=1, padding=2),
            nn.Sigmoid()  # Ensure output is in [0, 1] range
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier/orthogonal initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the observation decoder.
        
        Args:
            h: Deterministic state (B, deter_dim)
            z: Stochastic state (B, latent_dim)
            
        Returns:
            Reconstructed observation (B, C, H, W)
        """
        # Concatenate deterministic and stochastic states
        x = torch.cat([h, z], dim=-1)  # (B, latent_dim + deter_dim)
        
        # Project to spatial feature map
        x = self.fc(x)  # (B, 1024 * 4 * 5)
        
        # Reshape to feature map
        batch_size = x.shape[0]
        x = x.view(batch_size, self.seed_channels, self.seed_h, self.seed_w)  # (B, 1024, 4, 5)
        
        # Apply deconvolutional layers
        x = self.deconv(x)  # (B, C, H', W')
        
        # Crop/resize to exact target dimensions if needed
        _, current_h, current_w = x.shape[1:]
        target_c, target_h, target_w = self.output_shape
        
        if current_h != target_h or current_w != target_w:
            # Use interpolation to get exact size
            x = F.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)
        
        return x  # (B, target_c, target_h, target_w)

    def compute_output_size(self, input_h: int, input_w: int) -> tuple:
        """
        Helper method to compute output size given input dimensions.
        Useful for debugging and architecture design.
        """
        # Calculate output size through each layer
        h, w = input_h, input_w
        
        # Layer 1: ConvTranspose2d(1024, 256, kernel_size=5, stride=2, padding=1, output_padding=1)
        h = (h - 1) * 2 - 2 * 1 + 5 + 1  # output_padding = 1
        w = (w - 1) * 2 - 2 * 1 + 5 + 1
        
        # Continue for other layers...
        # This is useful for debugging your architecture
        return h, w


# Alternative version with skip connections (optional enhancement)
class ObservationDecoderWithSkips(nn.Module):
    """
    Enhanced version with skip connections for better reconstruction quality.
    """
    def __init__(self, latent_dim: int, deter_dim: int, output_shape=(3, 120, 160)):
        super().__init__()
        self.output_shape = output_shape
        
        # Initial projection
        self.fc = nn.Linear(latent_dim + deter_dim, 1024 * 4 * 5)
        
        # Decoder layers
        self.deconv1 = nn.ConvTranspose2d(1024, 256, kernel_size=5, stride=2, padding=1, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(256, 128, kernel_size=5, stride=2, padding=1, output_padding=1)
        self.deconv3 = nn.ConvTranspose2d(128, 64, kernel_size=5, stride=2, padding=1, output_padding=1)
        self.deconv4 = nn.ConvTranspose2d(64, 32, kernel_size=6, stride=2, padding=2, output_padding=1)
        
        # Skip connection layers (optional)
        self.skip1 = nn.Conv2d(256, 128, kernel_size=1)
        self.skip2 = nn.Conv2d(128, 64, kernel_size=1)
        
        # Final output layer
        self.final = nn.ConvTranspose2d(32, output_shape[0], kernel_size=5, stride=1, padding=2)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.ConvTranspose2d, nn.Conv2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h, z], dim=-1)
        x = self.fc(x)
        x = x.view(-1, 1024, 4, 5)
        
        # Decoder with skip connections
        x1 = F.relu(self.deconv1(x))      # 1024 → 256
        x2 = F.relu(self.deconv2(x1))     # 256 → 128
        
        # Optional skip connection
        if hasattr(self, 'skip1'):
            skip1_out = self.skip1(x1)
            if skip1_out.shape[2:] == x2.shape[2:]:
                x2 = x2 + skip1_out
        
        x3 = F.relu(self.deconv3(x2))     # 128 → 64
        x4 = F.relu(self.deconv4(x3))     # 64 → 32
        
        x = torch.sigmoid(self.final(x4))  # 32 → output_channels
        
        # Resize to target dimensions
        target_h, target_w = self.output_shape[1:]
        if x.shape[2] != target_h or x.shape[3] != target_w:
            x = F.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)
        
        return x