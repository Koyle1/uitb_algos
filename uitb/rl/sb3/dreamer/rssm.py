import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

def build_mlp(in_dim: int, hidden_dims: List[int], out_dim: Optional[int] = None, activate_final: bool = False):
    layers = []
    dims = [in_dim] + hidden_dims
    for i in range(len(hidden_dims)):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(nn.ReLU())
    if out_dim is not None:
        layers.append(nn.Linear(dims[-1], out_dim))
        if activate_final:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)

class ConvEncoder(nn.Module):
    """
    Encode images into a flat embedding.
    net_arch['conv_channels'] : list of out_channels for each conv layer
    Each conv uses kernel_size=4, stride=2, padding=1 by default (halves spatial dims)
    """
    def __init__(self, in_channels: int, conv_channels: List[int], input_size: Tuple[int, int]):
        super().__init__()
        layers = []
        current_in = in_channels
        for out_ch in conv_channels:
            layers.append(nn.Conv2d(current_in, out_ch, kernel_size=4, stride=2, padding=1))
            layers.append(nn.ReLU())
            current_in = out_ch
        self.conv = nn.Sequential(*layers)

        # compute flattened size after convs with a dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_size[0], input_size[1])
            flat = self.conv(dummy).view(1, -1)
            self.out_dim = flat.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        h = self.conv(x)
        return h.view(x.shape[0], -1)  # (B, out_dim)


class RSSM(nn.Module):
    """
    Recurrent State-Space Model (RSSM)
    - deterministic: h (RNN hidden)
    - stochastic: z ~ N(mean, std)
    Architecture is configurable via net_arch dict.

    Expected net_arch (example):
      {
        'in_channels': 3,
        'image_size': (64,64),
        'conv_channels': [32, 64, 128],
        'embed_fc': [256],         # MLP after conv to produce observation embedding
        'latent_dim': 32,         # dimension of z
        'rnn_hidden': 200,        # deterministic state size (h)
        'prior_fc': [200],        # MLP sizes for prior network
        'post_fc': [200],         # MLP sizes for posterior network
      }
    """
    def __init__(self, action_dim: int, net_arch: Dict):
        super().__init__()
        # config
        self.action_dim = action_dim
        self.in_channels = net_arch.get('in_channels', 3)
        self.image_size = net_arch.get('image_size', (64, 64))
        conv_channels = net_arch.get('conv_channels', [32, 64, 128])
        embed_fc = net_arch.get('embed_fc', [256])
        self.latent_dim = net_arch.get('latent_dim', 32)
        self.rnn_hidden = net_arch.get('rnn_hidden', 200)
        prior_fc = net_arch.get('prior_fc', [200])
        post_fc = net_arch.get('post_fc', [200])

        # Encoder to get observation embedding
        self.encoder = ConvEncoder(self.in_channels, conv_channels, self.image_size)
        self.obs_embed = build_mlp(self.encoder.out_dim, embed_fc, out_dim=embed_fc[-1]) if embed_fc else nn.Identity()
        
        # RNN cell for deterministic state
        self.rnn = nn.GRUCell(self.latent_dim + self.action_dim, self.rnn_hidden)

        # Prior network: p(z_t | h_t)
        # maps deterministic state -> gaussian params
        self.prior_mlp = build_mlp(self.rnn_hidden, prior_fc, out_dim=2 * self.latent_dim)

        # Posterior network: q(z_t | h_t, obs_embed)
        self.post_mlp = build_mlp(self.rnn_hidden + embed_fc[-1], post_fc, out_dim=2 * self.latent_dim)

        # Initialize small std bias for stability
        self.min_std = 1e-4
        self._init_weights()

    def _init_weights(self):
        # optional weight init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    # -------------------------
    # Gaussian helpers
    # -------------------------
    @staticmethod
    def gaussian_parameters(raw: torch.Tensor, min_std: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        raw: (..., 2*D) -> split to mean, std_param
        We convert std_param -> std via softplus to ensure positivity
        """
        mean, std_param = raw.chunk(2, dim=-1)
        std = F.softplus(std_param) + min_std
        return mean, std

    @staticmethod
    def sample_gaussian(mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        eps = torch.randn_like(mean)
        return mean + eps * std

    @staticmethod
    def kl_normal(qm, qs, pm=None, ps=None, eps=1e-8):
        """
        KL divergence between two diagonal Gaussians KL(q||p).
        If p is None, assume standard normal N(0,1)
        qm, qs : mean/std of q
        pm, ps : mean/std of p
        returns KL per dim (sum over last dim)
        """
        if pm is None:
            # KL(q||N(0,1))
            var_q = qs * qs
            return 0.5 * ( (qm * qm + var_q) - 1.0 - torch.log(var_q + eps) ).sum(dim=-1)
        else:
            var_q = qs * qs
            var_p = ps * ps
            term = (var_q + (qm - pm)**2) / (var_p + eps)
            return 0.5 * (torch.log((var_p + eps) / (var_q + eps)) + term - 1.0).sum(dim=-1)

    # -------------------------
    # State Initialization
    # -------------------------
    def init_state(self, batch_size: int, device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
        device = device or next(self.parameters()).device
        h = torch.zeros(batch_size, self.rnn_hidden, device=device)
        z = torch.zeros(batch_size, self.latent_dim, device=device)
        return {'h': h, 'z': z}

    # -------------------------
    # Single-step prior update (imagine step)
    # -------------------------
    def prior(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given deterministic state h (after applying rnn), compute prior params for z_t
        returns (mean, std)
        """
        raw = self.prior_mlp(h)
        return self.gaussian_parameters(raw, min_std=self.min_std)

    # -------------------------
    # Single-step posterior update (observe step)
    # -------------------------
    def posterior(self, h: torch.Tensor, obs_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.post_mlp(torch.cat([h, obs_embed], dim=-1))
        return self.gaussian_parameters(raw, min_std=self.min_std)

    # -------------------------
    # Observe: infer sequence of states from observations and actions
    # Inputs:
    #   obs_seq: (B, T, C, H, W)
    #   action_seq: (B, T, action_dim)
    # Returns dict with prior/posterior params, samples, and det states
    # -------------------------
    def observe(self, obs_seq: torch.Tensor, action_seq: torch.Tensor, initial_state: Optional[Dict] = None):
        """
        obs_seq: (B, T, C, H, W)
        action_seq: (B, T, action_dim)
        """
        B, T = obs_seq.shape[0], obs_seq.shape[1]
        device = obs_seq.device

        if initial_state is None:
            state = self.init_state(B, device)
        else:
            state = initial_state

        hs = []
        zs = []
        prior_means = []
        prior_stds = []
        post_means = []
        post_stds = []

        for t in range(T):
            obs_t = obs_seq[:, t]  # (B, C, H, W)
            a_tm1 = action_seq[:, t]  # for Dreamer style, we use action at same index to step

            # encode observation
            obs_e = self.encoder(obs_t)  # (B, embed_dim)
            obs_e = self.obs_embed(obs_e)

            # 1) compute deterministic state h_t = RNN(h_{t-1}, concat(z_{t-1}, a_{t-1}))
            rnn_input = torch.cat([state['z'], a_tm1], dim=-1)
            h_t = self.rnn(rnn_input, state['h'])

            # 2) prior from h_t
            p_mean, p_std = self.prior(h_t)

            # 3) posterior using h_t and obs embedding
            q_mean, q_std = self.posterior(h_t, obs_e)

            # sample z_t from posterior (training-time behavior)
            z_t = self.sample_gaussian(q_mean, q_std)

            # save and update state
            hs.append(h_t)
            zs.append(z_t)
            prior_means.append(p_mean)
            prior_stds.append(p_std)
            post_means.append(q_mean)
            post_stds.append(q_std)

            state = {'h': h_t, 'z': z_t}

        # stack along time
        def stack(xs):
            return torch.stack(xs, dim=1)  # (B, T, dim)

        return {
            'h': stack(hs),
            'z': stack(zs),
            'prior_mean': stack(prior_means),
            'prior_std': stack(prior_stds),
            'post_mean': stack(post_means),
            'post_std': stack(post_stds),
            'final_state': state
        }

    # -------------------------
    # Imagine: roll out prior-only given actions and optional start_state
    # Inputs:
    #   actions: (B, T, action_dim)
    #   start_state: dict with 'h' and 'z' (B, *)
    # Returns sequences of h, z, prior params
    # -------------------------
    def imagine(self, actions: torch.Tensor, start_state: Optional[Dict] = None):
        B, T = actions.shape[0], actions.shape[1]
        device = actions.device
        if start_state is None:
            state = self.init_state(B, device)
        else:
            state = start_state

        hs, zs, prior_means, prior_stds = [], [], [], []
        for t in range(T):
            a_tm1 = actions[:, t]
            rnn_input = torch.cat([state['z'], a_tm1], dim=-1)
            h_t = self.rnn(rnn_input, state['h'])
            p_mean, p_std = self.prior(h_t)
            z_t = self.sample_gaussian(p_mean, p_std)

            hs.append(h_t)
            zs.append(z_t)
            prior_means.append(p_mean)
            prior_stds.append(p_std)

            state = {'h': h_t, 'z': z_t}

        return {
            'h': torch.stack(hs, dim=1),
            'z': torch.stack(zs, dim=1),
            'prior_mean': torch.stack(prior_means, dim=1),
            'prior_std': torch.stack(prior_stds, dim=1),
            'final_state': state
        }
