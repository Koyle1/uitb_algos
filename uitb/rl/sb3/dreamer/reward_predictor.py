import torch
import torch.nn as nn
import torch.nn.functional as F

class RewardPredictor(nn.Module):
    """
    Predicts scalar reward from [h_t, z_t]
    """
    def __init__(self, latent_dim: int, deter_dim: int, hidden_sizes=[400, 400]):
        super().__init__()
        layers = []
        in_dim = latent_dim + deter_dim
        for hs in hidden_sizes:
            layers.append(nn.Linear(in_dim, hs))
            layers.append(nn.ReLU())
            in_dim = hs
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, h, z):
        x = torch.cat([h, z], dim=-1)
        return self.mlp(x).squeeze(-1)  # (B,)