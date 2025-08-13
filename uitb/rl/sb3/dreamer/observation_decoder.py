import torch
import torch.nn as nn
import torch.nn.functional as F

class ObservationDecoder(nn.Module):
    def __init__(self, latent_dim: int, deter_dim: int, output_shape=(3, 120, 160)):
        super().__init__()
        self.output_shape = output_shape
        self.fc = nn.Linear(latent_dim + deter_dim, 1024 * 4 * 5)  # seed spatial size: 4×5

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(1024, 256, kernel_size=5, stride=2),   # 4×5 → 11×13
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=5, stride=2),    # 11×13 → 25×29
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=5, stride=2),     # 25×29 → 53×61
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=6, stride=2),      # 53×61 → 110×126
            nn.ReLU(),
            nn.ConvTranspose2d(32, output_shape[0], kernel_size=5, stride=1),  # → 114×130
            nn.Sigmoid()
        )

    def forward(self, h, z):
        x = torch.cat([h, z], dim=-1)
        x = self.fc(x)
        x = x.view(-1, 1024, 4, 5)  # example seed shape
        x = self.deconv(x)
    
        _, target_H, target_W = self.output_shape
        return x[:, :, :target_H, :target_W]