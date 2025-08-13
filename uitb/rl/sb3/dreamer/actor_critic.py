import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

EPS = 1e-8

# ---------------------------
# Actor (squashed gaussian)
# ---------------------------
class Actor(nn.Module):
    """
    Gaussian policy with tanh squashing.
    Input: concatenated [h, z]
    Output: sample action, log_prob, mean (unsquashed)
    """
    def __init__(self, latent_dim: int, deter_dim: int, action_dim: int,
                 hidden_sizes=[256, 256], min_std=1e-4, max_std=1.0):
        super().__init__()
        in_dim = latent_dim + deter_dim
        layers = []
        for hs in hidden_sizes:
            layers.append(nn.Linear(in_dim, hs))
            layers.append(nn.ReLU())
            in_dim = hs
        self.net = nn.Sequential(*layers)
        self.mean_head = nn.Linear(in_dim, action_dim)
        self.logstd_head = nn.Linear(in_dim, action_dim)
        self.min_std = min_std
        self.max_std = max_std
        self.action_dim = action_dim

    def forward(self, h, z) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return: action_sample (squashed), log_prob, mean_unsquashed
        h: (B, deter_dim)
        z: (B, latent_dim)
        """
        x = torch.cat([h, z], dim=-1)
        feat = self.net(x)
        mean = self.mean_head(feat)                      # (B, action_dim)
        logstd = self.logstd_head(feat)
        # bound std for stability
        logstd = torch.tanh(logstd)                      # in (-1,1)
        logstd = logstd * 0.5 * math.log(self.max_std / (self.min_std + EPS))  # scale
        std = torch.exp(logstd).clamp(min=self.min_std, max=self.max_std)

        # reparameterize
        eps = torch.randn_like(mean)
        unsquashed = mean + eps * std                   # (B, action_dim)

        # squash with tanh and compute corrected log_prob
        squashed = torch.tanh(unsquashed)
        log_prob = gaussian_log_prob(mean, std, unsquashed)  # unsquashed log prob
        # apply Tanh correction: log(1 - tanh(x)^2) per action dim
        log_prob -= torch.log(1 - squashed.pow(2) + EPS).sum(dim=-1, keepdim=True)
        # return shapes: action (B, act_dim), log_prob (B,1), mean (B,act_dim)
        return squashed, log_prob.squeeze(-1), mean

def gaussian_log_prob(mean, std, value):
    """
    Diagonal gaussian log prob sum over dims.
    mean, std, value: (..., D)
    returns: (..., 1) log prob sum
    """
    var = std * std
    log_scale = torch.log(std + EPS)
    return -0.5 * (((value - mean) ** 2) / (var + EPS) + 2 * log_scale + math.log(2 * math.pi)).sum(dim=-1, keepdim=True)

# ---------------------------
# Critic (value function)
# ---------------------------
class Critic(nn.Module):
    """
    Value function V(h,z) -> scalar
    """
    def __init__(self, latent_dim: int, deter_dim: int, hidden_sizes=[256,256]):
        super().__init__()
        in_dim = latent_dim + deter_dim
        layers = []
        for hs in hidden_sizes:
            layers.append(nn.Linear(in_dim, hs))
            layers.append(nn.ReLU())
            in_dim = hs
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, h, z):
        x = torch.cat([h, z], dim=-1)
        return self.net(x).squeeze(-1)  # (B,)

# ---------------------------
# Lambda-return (vectorized)
# ---------------------------
def lambda_return(rewards, values, bootstrap, discount, lam):
    """
    Compute lambda-returns (vectorized).
    rewards: (B, T)
    values: (B, T)   -- value predictions for each imagined step
    bootstrap: (B,)  -- value after last step used for bootstrapping
    discount: scalar
    lam: lambda parameter (0..1)

    returns: (B, T) with lambda-targets for each time-step t
    Implementation follows: G_t^λ = (1-λ) * sum_{n=1}^{∞} λ^{n-1} G_t^{(n)} + λ^{∞} V_{t+∞}
    Numerically computed via backwards recursion (see Sutton & Barto / Dreamer implementation).
    """
    B, T = rewards.shape
    returns = torch.zeros_like(rewards)
    # Append bootstrap to values for convenience
    next_values = torch.cat([values[:, 1:], bootstrap.unsqueeze(1)], dim=1)  # (B, T)
    last = bootstrap  # (B,)
    # Backwards recursion
    for t in reversed(range(T)):
        r = rewards[:, t]
        v = values[:, t]
        nv = next_values[:, t]
        # one-step target
        one_step = r + discount * nv
        # λ-return recursion:
        last = one_step + discount * lam * (last - nv)
        returns[:, t] = last
    return returns  # (B, T)

# ---------------------------
# Fixed Imagination training step - SOLUTION FOR DOUBLE BACKWARD ERROR
# ---------------------------
def imagine_and_update_actor_critic(self, starts):
    """
    FIXED VERSION: Drop-in replacement for your existing method.
    This avoids the double backward error by using a single backward call.
    """
    
    # Clear gradients
    self.actor_optimizer.zero_grad()
    self.critic_optimizer.zero_grad()
    
    # Get initial states
    h = starts['h']  # (B, deter_dim)
    z = starts['z']  # (B, latent_dim)
    B = h.shape[0]
    
    # Storage for imagination rollout
    imagined_rewards = []
    imagined_values = []
    imagined_log_probs = []
    
    # Imagination rollout
    h_current = h
    z_current = z
    
    for t in range(self.imagine_horizon):
        # Actor selects action
        action, log_prob, mean = self.actor(h_current, z_current)
        imagined_log_probs.append(log_prob)
        
        # Critic predicts value
        value = self.critic(h_current, z_current)
        imagined_values.append(value)
        
        # Predict reward (detached for stability)
        reward = self.reward_predictor(h_current.detach(), z_current.detach())
        if reward.dim() == 2:
            reward = reward.squeeze(-1)
        imagined_rewards.append(reward.detach())
        
        # RSSM transition (detached to prevent RSSM gradients)
        with torch.no_grad():
            rnn_input = torch.cat([z_current, action.detach()], dim=-1)
            h_next = self.rssm.rnn(rnn_input, h_current)
            z_mean, z_std = self.rssm.prior(h_next)
            z_next = self.rssm.sample_gaussian(z_mean, z_std)
            
            # Update for next iteration
            h_current = h_next.detach()
            z_current = z_next.detach()
    
    # Convert to tensors
    imagined_rewards = torch.stack(imagined_rewards, dim=1)  # (B, T)
    imagined_values = torch.stack(imagined_values, dim=1)    # (B, T)
    imagined_log_probs = torch.stack(imagined_log_probs, dim=1)  # (B, T)
    
    # Compute lambda returns
    bootstrap = imagined_values[:, -1].detach()
    returns = self.lambda_return(
        imagined_rewards, 
        imagined_values.detach(), 
        bootstrap, 
        self.discount, 
        self.lam
    )
    
    # Compute losses
    critic_loss = F.mse_loss(imagined_values.view(-1), returns.view(-1)) * self.value_scale
    
    advantages = returns - imagined_values.detach()
    actor_loss = -(imagined_log_probs * advantages.detach()).mean() * self.actor_scale
    
    # Add entropy bonus if configured
    if hasattr(self, 'entropy_scale') and self.entropy_scale > 0:
        entropy_loss = imagined_log_probs.mean() * self.entropy_scale
        actor_loss = actor_loss + entropy_loss
    
    # CRITICAL FIX: Single combined backward call
    total_loss = critic_loss + actor_loss
    total_loss.backward()
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0)
    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0)
    
    # Update parameters
    self.actor_optimizer.step()
    self.critic_optimizer.step()
    
    # Return metrics
    return {
        'actor_loss': actor_loss.item(),
        'critic_loss': critic_loss.item(),
        'total_loss': total_loss.item(),
        'imagined_reward_mean': imagined_rewards.mean().item(),
        'imagined_value_mean': imagined_values.mean().item(),
        'returns_mean': returns.mean().item(),
        'advantages_mean': advantages.mean().item()
    }


# ---------------------------
# EMERGENCY FIX: Use retain_graph if you absolutely must call backward twice
# ---------------------------
def imagination_actor_critic_update_retain_graph(
    rssm,
    actor,
    critic,
    reward_predictor,
    start_state: dict,
    imagine_horizon: int = 15,
    discount: float = 0.99,
    lam: float = 0.95,
    actor_optimizer=None,
    critic_optimizer=None,
    entropy_scale: float = 1e-3,
    value_scale: float = 1.0,
    actor_scale: float = 1.0,
    device='cuda'
):
    """
    EMERGENCY FIX: If you must keep separate backward calls, use retain_graph=True.
    WARNING: This is less efficient and not recommended for production.
    """
    
    # Your existing imagination rollout code here...
    # (Same as your current implementation)
    
    h = start_state['h'].to(device)
    z = start_state['z'].to(device)
    
    # ... imagination rollout code ...
    # (implement your existing logic here)
    
    # CRITICAL FIX: Use retain_graph=True on first backward call
    critic_optimizer.zero_grad()
    # critic_loss.backward(retain_graph=True)  # Keep the graph for second backward
    # critic_optimizer.step()
    
    actor_optimizer.zero_grad()
    # actor_loss.backward()  # Now this won't error
    # actor_optimizer.step()
    
    # Note: This approach is memory inefficient and should be avoided
    pass


