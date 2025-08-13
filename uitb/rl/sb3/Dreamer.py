"""
Dreamer Trainer integration module
Assumptions:
- There's a `dreamer` package in your PYTHONPATH exposing the following classes/functions:
    - dreamer.rssm.RSSM
    - dreamer.models.ObservationDecoder
    - dreamer.models.RewardPredictor
    - dreamer.models.Actor
    - dreamer.models.Critic
  If your package uses different names, adjust the imports below.

This module provides `DreamerTrainer` which mirrors the shape of your PPO class:
- sets up vectorized envs (re-uses make_vec_env and Monitor_customops)
- collects real env rollouts into a replay buffer
- alternates world-model updates and imagination-based actor/critic updates
- checkpointing and basic logging

This is a minimal but runnable skeleton. You will likely want to tune hyperparameters
and add features (normalization, prioritized replay, mixed precision, distributed rollout, etc.).
"""

import os
import time
import math
import pathlib
from typing import Dict, Any, Optional

import shutil
import inspect

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Try to import dreamer components from the dreamer package.
# If your package organizes them differently, change these imports.


from .dreamer.rssm import RSSM
from .dreamer.observation_decoder import ObservationDecoder
from .dreamer.reward_predictor import RewardPredictor 
from .dreamer.actor_critic import Actor, Critic


# Reuse your env helpers
from .PPO import make_vec_env, Monitor_customops  # adjust import path if needed
from ..base import BaseRLModel

from collections import defaultdict
import torch.nn.functional as F

DEFAULT_DREAMER_CONFIG = {
    # System/device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers": 4,  # parallel environments
    "net_arch": {},    # pass extra network architecture kwargs if needed

    # Replay buffer
    "replay_capacity": 1000,  # episodes
    "chunk_size": 50,         # sequence length for training

    # Optimizers / learning rates
    "wm_lr": 1e-3,    # world model learning rate
    "actor_lr": 6e-4, # actor learning rate
    "critic_lr": 6e-4,# critic learning rate

    # Training iterations per update
    "world_model_iters": 100,   # per learn() cycle
    "actor_critic_iters": 50,   # per learn() cycle
    "batch_size": 16,           # sequences per batch

    # Imagination rollout
    "imagine_horizon": 15,
    "discount": 0.99,
    "lambda": 0.95,

    # Loss scales
    "img_scale": 1.0,
    "rew_scale": 1.0,
    "kl_scale": 1.0,
    "free_nats": 3.0,  # KL free bits

    # Checkpointing
    "checkpoint_every": 1000,
}



# -----------------------------
# Simple replay buffer for sequences
# -----------------------------
class SequenceReplayBuffer:
    """A simple FIFO replay buffer storing episodes (sequences).
    Stores observations (images), actions, rewards, and optionally terminal flags.
    Samples random contiguous chunks of length `chunk_size` for training the world model.
    """
    def __init__(self, capacity_episodes: int = 1000, chunk_size: int = 50):
        self.capacity = capacity_episodes
        self.chunk_size = chunk_size
        self.storage = []  # list of episodes: dicts with keys 'obs','acts','rews'

    def add_episode(self, obs_seq, act_seq, rew_seq):
        # obs_seq: (T, C, H, W) or list of arrays
        ep = {'obs': np.asarray(obs_seq), 'acts': np.asarray(act_seq), 'rews': np.asarray(rew_seq)}
        self.storage.append(ep)
        if len(self.storage) > self.capacity:
            self.storage.pop(0)

    def can_sample(self, batch_size: int):
        return len(self.storage) >= batch_size

    def sample_batch(self, batch_size: int):
        # returns tensors: obs: (B, T, C, H, W), acts: (B, T, A), rews: (B, T)
        assert self.can_sample(batch_size)
        B = batch_size
        obs_batches, act_batches, rew_batches = [], [], []
        for _ in range(B):
            # sample an episode with enough length
            while True:
                ep = self.storage[np.random.randint(len(self.storage))]
                T = ep['obs'].shape[0]
                if T >= self.chunk_size:
                    start = np.random.randint(0, T - self.chunk_size + 1)
                    obs_batches.append(ep['obs'][start:start + self.chunk_size])
                    act_batches.append(ep['acts'][start:start + self.chunk_size])
                    rew_batches.append(ep['rews'][start:start + self.chunk_size])
                    break
        obs = np.stack(obs_batches, axis=0)
        acts = np.stack(act_batches, axis=0)
        rews = np.stack(rew_batches, axis=0)
        # convert to torch
        obs = torch.from_numpy(obs).float()
        acts = torch.from_numpy(acts).float()
        rews = torch.from_numpy(rews).float()
        return obs, acts, rews


# -----------------------------
# Helper function to extract vision observations from Dict observation space
# -----------------------------
def extract_vision_obs(obs_dict):
    """Extract vision observation from Dict observation space.
    
    Args:
        obs_dict: Dict observation with keys like 'vision', 'stateful_information', etc.
        
    Returns:
        Vision observation as numpy array with shape (C, H, W)
    """
    if 'vision' in obs_dict:
        vision_obs = obs_dict['vision']
        # Ensure proper shape (C, H, W)
        if vision_obs.ndim == 3:
            if vision_obs.shape[2] <= 4:  # Likely (H, W, C) format
                vision_obs = np.transpose(vision_obs, (2, 0, 1))
        return vision_obs
    else:
        raise ValueError("No 'vision' key found in observation space")


# -----------------------------
# Dreamer Trainer
# -----------------------------
class DreamerTrainer(BaseRLModel):
    def __init__(self, simulator, dreamer_config: Dict[str, Any] = None, checkpoint_path: Optional[str] = None, wandb_id = None):
        cfg = DEFAULT_DREAMER_CONFIG.copy()
        if dreamer_config is not None:
            cfg.update(dreamer_config)
        dreamer_config = cfg
        
        self.simulator = simulator
        self.simulator_folder = simulator.simulator_folder
        self.run_parameters = simulator.run_parameters
        self.device = dreamer_config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')

        self.wandb_id = wandb_id

        # --- env setup: reuse your make_vec_env / Monitor wrapper ---
        self.n_envs = dreamer_config.get('num_workers', 4)
        env_kwargs = {'simulator_folder': self.simulator_folder}
        self.envs = make_vec_env(simulator.__class__, n_envs=self.n_envs, env_kwargs=env_kwargs,
                                 vec_env_cls=None, monitor_kwargs={'info_keywords': tuple()})

        # single env for evaluation / checkpoint sanity
        self.eval_env = simulator.__class__(**{"simulator_folder": self.simulator_folder})

        # --- Get observation and action space info ---
        action_dim = simulator.action_space.shape[0]
        
        # Handle Dict observation space - extract vision component
        if hasattr(simulator.observation_space, 'spaces') and 'vision' in simulator.observation_space.spaces:
            vision_space = simulator.observation_space.spaces['vision']
            obs_shape = vision_space.shape  # Should be (C, H, W)
            print(f"Using vision observation space with shape: {obs_shape}")
        else:
            # Fallback - assume direct Box space (for compatibility)
            obs_shape = simulator.observation_space.shape
            print(f"Using direct observation space with shape: {obs_shape}")
        
        # Ensure obs_shape is in (C, H, W) format
        if len(obs_shape) == 3:
            if obs_shape[2] <= 4:  # Likely (H, W, C) format
                obs_shape = (obs_shape[2], obs_shape[0], obs_shape[1])
                print(f"Converted observation shape to (C, H, W): {obs_shape}")

        net_arch = dreamer_config.get('net_arch', {})

        # instantiate dreamer network components (user's dreamer package expected)
        assert RSSM is not None, "RSSM class not found. Make sure your dreamer package exposes RSSM."
        assert ObservationDecoder is not None and RewardPredictor is not None
        assert Actor is not None and Critic is not None

        print(50 * "=")
        print('Debugging')
        print(f"obs shape: {obs_shape}")
        print(f"action dim: {action_dim}")
        print(f"observation space type: {type(simulator.observation_space)}")
        if hasattr(simulator.observation_space, 'spaces'):
            print(f"observation space keys: {list(simulator.observation_space.spaces.keys())}")
        print(50 * "=")
        
        
        self.rssm = RSSM(action_dim=action_dim, net_arch={**net_arch, 'in_channels': obs_shape[0], 'image_size': (obs_shape[1], obs_shape[2])}).to(self.device)
        self.obs_decoder = ObservationDecoder(latent_dim=self.rssm.latent_dim, deter_dim=self.rssm.rnn_hidden, output_shape=obs_shape).to(self.device)
        self.reward_predictor = RewardPredictor(latent_dim=self.rssm.latent_dim, deter_dim=self.rssm.rnn_hidden).to(self.device)
        self.actor = Actor(latent_dim=self.rssm.latent_dim, deter_dim=self.rssm.rnn_hidden, action_dim=action_dim).to(self.device)
        self.critic = Critic(latent_dim=self.rssm.latent_dim, deter_dim=self.rssm.rnn_hidden).to(self.device)

        # --- optimizers ---
        self.wm_optimizer = optim.Adam(list(self.rssm.parameters()) + list(self.obs_decoder.parameters()) + list(self.reward_predictor.parameters()), lr=dreamer_config.get('wm_lr', 1e-3))
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=dreamer_config.get('actor_lr', 6e-4))
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=dreamer_config.get('critic_lr', 6e-4))

        # --- replay buffer ---
        self.replay = SequenceReplayBuffer(capacity_episodes=dreamer_config.get('replay_capacity', 1000), chunk_size=dreamer_config.get('chunk_size', 50))

        # training hyperparams
        self.world_model_iters = dreamer_config.get('world_model_iters', 100)
        self.actor_critic_iters = dreamer_config.get('actor_critic_iters', 50)
        self.batch_size = dreamer_config.get('batch_size', 16)
        self.imagine_horizon = dreamer_config.get('imagine_horizon', 15)
        self.discount = dreamer_config.get('discount', 0.99)
        self.lam = dreamer_config.get('lambda', 0.95)

        # loss scales
        self.img_scale = dreamer_config.get('img_scale', 1.0)
        self.rew_scale = dreamer_config.get('rew_scale', 1.0)
        self.kl_scale = dreamer_config.get('kl_scale', 1.0)
        self.free_nats = dreamer_config.get('free_nats', 3.0)

        self.value_scale = dreamer_config.get('value_scale', 1.0)
        self.actor_scale = dreamer_config.get('actor_scale', 1.0)
        self.entropy_scale = dreamer_config.get('entropy_scale', 1.0)

        # checkpointing
        self.checkpoint_folder = os.path.join(self.simulator_folder, 'dreamer_checkpoints')
        os.makedirs(self.checkpoint_folder, exist_ok=True)
        self.checkpoint_every = dreamer_config.get('checkpoint_every', 1000)

        # bookkeeping
        self.num_steps = 0
        self.episode_buffers = [defaultdict(list) for _ in range(self.n_envs)]

        # Store whether we're using dict obs space
        self.use_dict_obs = hasattr(simulator.observation_space, 'spaces')

    # Helper method to extract vision observations
    def _extract_vision_obs(self, obs):
        """Extract vision observations from potentially Dict observation space."""
        if self.use_dict_obs:
            if isinstance(obs, list):
                # Vectorized environment returns list of dict observations
                return np.array([extract_vision_obs(o) for o in obs])
            else:
                # Single dict observation
                return extract_vision_obs(obs)
        else:
            # Direct observation (Box space)
            return obs

    # ------------------------
    # World model loss (updated to handle vision extraction)
    # ------------------------
    def world_model_loss(self, obs_seq, act_seq, rew_seq):
        # move to device
        obs_seq = obs_seq.to(self.device)
        act_seq = act_seq.to(self.device)
        rew_seq = rew_seq.to(self.device)

        rssm_out = self.rssm.observe(obs_seq, act_seq)
        h_seq = rssm_out['h']
        z_seq = rssm_out['z']
        prior_mean = rssm_out['prior_mean']
        prior_std = rssm_out['prior_std']
        post_mean = rssm_out['post_mean']
        post_std = rssm_out['post_std']

        B, T = h_seq.shape[:2]
        h_flat = h_seq.reshape(B*T, -1)
        z_flat = z_seq.reshape(B*T, -1)
        obs_target = obs_seq.reshape(B*T, *obs_seq.shape[2:]).to(self.device)
        rew_target = rew_seq.reshape(B*T).to(self.device)

        obs_pred = self.obs_decoder(h_flat, z_flat)
        img_loss = nn.functional.mse_loss(obs_pred, obs_target, reduction='mean')

        rew_pred = self.reward_predictor(h_flat, z_flat)
        if rew_pred.dim() == 2:
            rew_pred = rew_pred.squeeze(-1)
        rew_loss = nn.functional.mse_loss(rew_pred, rew_target, reduction='mean')

        kl = self.rssm.kl_normal(post_mean, post_std, prior_mean, prior_std)
        kl = torch.mean(torch.clamp(kl, min=self.free_nats))

        total_loss = self.img_scale * img_loss + self.rew_scale * rew_loss + self.kl_scale * kl
        metrics = {'img_loss': img_loss.item(), 'rew_loss': rew_loss.item(), 'kl': kl.item(), 'total_loss': total_loss.item()}
        return total_loss, metrics

    # ------------------------
    # World model training loop (mini-batch)
    # ------------------------
    def train_world_model(self, iters: int):
        if not self.replay.can_sample(self.batch_size):
            return {}
        stats = defaultdict(float)
        for i in range(iters):
            obs_batch, act_batch, rew_batch = self.replay.sample_batch(self.batch_size)
            self.wm_optimizer.zero_grad()
            loss, metrics = self.world_model_loss(obs_batch, act_batch, rew_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.rssm.parameters()) + list(self.obs_decoder.parameters()) + list(self.reward_predictor.parameters()), 100.0)
            self.wm_optimizer.step()
            for k, v in metrics.items():
                stats[k] += v
        for k in stats:
            stats[k] /= max(1, iters)
        return stats

    # ------------------------
    # Imagination actor-critic update (uses earlier code)
    # ------------------------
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

    # ------------------------
    # Utilities to sample posterior start states from replay buffer
    # ------------------------
    def sample_posterior_starts(self, batch_size: int):
        # sample a batch of sequences and run rssm.observe to get posterior states; return final posterior 'h' and 'z'
        obs_batch, act_batch, rew_batch = self.replay.sample_batch(batch_size)
        obs_batch = obs_batch.to(self.device)
        act_batch = act_batch.to(self.device)
        out = self.rssm.observe(obs_batch, act_batch)
        # return final state (last time-step)
        final_h = out['h'][:, -1, :].detach()
        final_z = out['z'][:, -1, :].detach()
        return {'h': final_h, 'z': final_z}

    # ------------------------
    # Main training loop: collects env data, fills replay, alternates WM and actor/critic updates
    # ------------------------
    def learn(self, callback=None, total_timesteps: int = 10_000_000, collect_every: int = 100, seed: Optional[int] = None, **kwargs):
        """Main training loop: collects env data, fills replay, alternates WM and actor/critic updates.
        
        Args:
            callback: Optional callback for logging/monitoring
            total_timesteps: Total number of timesteps to train for
            collect_every: Number of steps to collect before training
            seed: Random seed (currently unused)
            **kwargs: Additional parameters are ignored for compatibility
        """
        print('Training start...')
        # Optionally log ignored parameters for debugging
        if kwargs:
            print(f"Ignoring additional parameters: {list(kwargs.keys())}")
        # Handle both old gym (2 returns) and new gymnasium (2 returns) APIs for reset
        reset_result = self.envs.reset()
        if isinstance(reset_result, tuple):
            obs, _ = reset_result  # New gymnasium API returns (obs, info)
        else:
            obs = reset_result  # Old gym API returns just obs
        # Extract vision observations from potentially Dict observation space
        obs = self._extract_vision_obs(obs)
        # Flatten obs shape if vec env returns (B, obs) arrays
        # Assume obs is ndarray of shape (n_envs, C, H, W)

        episode_obs = [[] for _ in range(self.n_envs)]
        episode_acts = [[] for _ in range(self.n_envs)]
        episode_rews = [[] for _ in range(self.n_envs)]

        start_time = time.time()
        steps = 0
        while steps < total_timesteps:
            print(f'Step: {steps}')
            # interact with envs for collect_every steps
            for _ in range(collect_every):
                # prepare actions: use actor on last posterior or zeros if replay empty
                with torch.no_grad():
                    action = self.actor(obs)  # get action from actor network
                    action = action.cpu().numpy()

                # optional exploration noise
                action += np.random.normal(0, 0.1, size=action.shape)
                # clip if action space is bounded
                action = np.clip(action, self.envs.action_space.low, self.envs.action_space.high)

                ## Handle both old gym (4 returns) and new gymnasium (5 returns) APIs
                step_result = self.envs.step(action)
                if len(step_result) == 4:
                    # Old gym API: (obs, reward, done, info)
                    next_obs, rewards, done, infos = step_result
                    term = done  # In old API, done combines terminated and truncated
                    trunc = [False] * len(done)  # No truncation info in old API
                else:
                    # New gymnasium API: (obs, reward, terminated, truncated, info)
                    next_obs, rewards, term, trunc, infos = step_result
                
                print(  f"Rewards: {rewards[1]}, Terminated: {term[1]}, Truncated: {trunc[1]}")
                
                # Extract vision observations
                next_obs = self._extract_vision_obs(next_obs)
                
                steps += self.n_envs
                self.num_steps += self.n_envs
                
                done_flag = term[i] or trunc[i]
                max_len = 100  # optional safeguard for very long episodes

                
                # store per-env
                for i in range(self.n_envs):
                    episode_obs[i].append(next_obs[i])
                    episode_acts[i].append(action[i])
                    episode_rews[i].append(rewards[i])
                    
                    if done_flag or len(episode_obs[i]) >= max_len: 
                        final_reward = sum(episode_rews[i])
                        print(final_reward)
                        # 🔹 Final episode reward logging
                        if len(episode_obs[i]) > 0:
                            self.replay.add_episode(episode_obs[i], episode_acts[i], episode_rews[i])
                        episode_obs[i] = []
                        episode_acts[i] = []
                        episode_rews[i] = []

            # After collecting, train world model
            print('Train world model...')
            wm_stats = self.train_world_model(self.world_model_iters)

            # sample posterior starts and run imagination actor-critic updates
            if self.replay.can_sample(self.batch_size):
                print('Train actor critic...')
                starts = self.sample_posterior_starts(self.batch_size)
                ac_stats = self.imagine_and_update_actor_critic(starts)
                print(ac_stats)
            else:
                ac_stats = {}

            # checkpointing
            if self.num_steps % self.checkpoint_every < self.n_envs:
                chk_path = os.path.join(self.checkpoint_folder, f'dreamer_{self.num_steps}.pth')
                torch.save({
                    'rssm': self.rssm.state_dict(),
                    'obs_decoder': self.obs_decoder.state_dict(),
                    'rew': self.reward_predictor.state_dict(),
                    'actor': self.actor.state_dict(),
                    'critic': self.critic.state_dict(),
                    'rssm_opt': self.rssm_optimizer.state_dict(),
                    'actor_opt': self.actor_optimizer.state_dict(),
                    'critic_opt': self.critic_optimizer.state_dict(),
                    'rng_state': torch.get_rng_state(),
                    'np_rng_state': np.random.get_state(),
                    'num_steps': self.num_steps,
                    'replay': self.replay.serialize(),  # if implemented
                }, chk_path)

        print("Training finished. Time elapsed:", time.time() - start_time)




    def lambda_return(self, rewards, values, bootstrap, discount, lam):
        B, T = rewards.shape
        returns = torch.zeros_like(rewards)
        next_values = torch.cat([values[:, 1:], bootstrap.unsqueeze(1)], dim=1)
        last = bootstrap
        for t in reversed(range(T)):
            r = rewards[:, t]
            nv = next_values[:, t]
            one_step = r + discount * nv
            last = one_step + discount * lam * (last - nv)
            returns[:, t] = last
        return returns
