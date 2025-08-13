"""
Fixed Dreamer Trainer integration module

Key fixes:
1. Removed undefined obs_encoder - using RSSM's built-in encoder instead
2. Fixed action selection to use proper RSSM states
3. Added missing optimizer reference
4. Fixed variable scoping issues in training loop
5. Added proper state management for actor network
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
from .dreamer.rssm import RSSM
from .dreamer.observation_decoder import ObservationDecoder
from .dreamer.reward_predictor import RewardPredictor 
from .dreamer.actor_critic import Actor, Critic

# Reuse your env helpers
from .PPO import make_vec_env, Monitor_customops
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
    "imagine_horizon": 120,
    "discount": 0.99,
    "lambda": 0.95,

    # Loss scales
    "img_scale": 1.0,
    "rew_scale": 1.0,
    "kl_scale": 1.0,
    "free_nats": 3.0,  # KL free bits

    # Actor-critic scales
    "value_scale": 1.0,
    "actor_scale": 1.0,
    "entropy_scale": 1e-3,

    # Exploration
    "exploration_noise": 0.1,
    "max_episode_length": 1000,

    # Checkpointing
    "checkpoint_every": 1000,
}

# Simple replay buffer for sequences (unchanged)
class SequenceReplayBuffer:
    """A simple FIFO replay buffer storing episodes (sequences)."""
    def __init__(self, capacity_episodes: int = 1000, chunk_size: int = 50):
        self.capacity = capacity_episodes
        self.chunk_size = chunk_size
        self.storage = []

    def add_episode(self, obs_seq, act_seq, rew_seq):
        ep = {'obs': np.asarray(obs_seq), 'acts': np.asarray(act_seq), 'rews': np.asarray(rew_seq)}
        self.storage.append(ep)
        if len(self.storage) > self.capacity:
            self.storage.pop(0)

    def can_sample(self, batch_size: int):
        return len(self.storage) >= batch_size

    def sample_batch(self, batch_size: int):
        assert self.can_sample(batch_size)
        B = batch_size
        obs_batches, act_batches, rew_batches = [], [], []
        for _ in range(B):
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
        return (torch.from_numpy(obs).float(), 
                torch.from_numpy(acts).float(), 
                torch.from_numpy(rews).float())

# Helper function to extract vision observations
def extract_vision_obs(obs_dict):
    """Extract vision observation from Dict observation space."""
    if 'vision' in obs_dict:
        vision_obs = obs_dict['vision']
        if vision_obs.ndim == 3 and vision_obs.shape[2] <= 4:
            vision_obs = np.transpose(vision_obs, (2, 0, 1))
        return vision_obs
    else:
        raise ValueError("No 'vision' key found in observation space")

# Fixed Dreamer Trainer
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

        # Environment setup
        self.n_envs = dreamer_config.get('num_workers', 4)
        env_kwargs = {'simulator_folder': self.simulator_folder}
        self.envs = make_vec_env(simulator.__class__, n_envs=self.n_envs, env_kwargs=env_kwargs,
                                 vec_env_cls=None, monitor_kwargs={'info_keywords': tuple()})
        self.eval_env = simulator.__class__(**{"simulator_folder": self.simulator_folder})

        # Get observation and action space info
        action_dim = simulator.action_space.shape[0]
        
        # Handle Dict observation space
        if hasattr(simulator.observation_space, 'spaces') and 'vision' in simulator.observation_space.spaces:
            vision_space = simulator.observation_space.spaces['vision']
            obs_shape = vision_space.shape
            self.use_dict_obs = True
        else:
            obs_shape = simulator.observation_space.shape
            self.use_dict_obs = False
        
        # Ensure obs_shape is in (C, H, W) format
        if len(obs_shape) == 3 and obs_shape[2] <= 4:
            obs_shape = (obs_shape[2], obs_shape[0], obs_shape[1])

        net_arch = dreamer_config.get('net_arch', {})
        
        # Initialize Dreamer components
        self.rssm = RSSM(action_dim=action_dim, 
                        net_arch={**net_arch, 
                                 'in_channels': obs_shape[0], 
                                 'image_size': (obs_shape[1], obs_shape[2])}).to(self.device)
        
        self.obs_decoder = ObservationDecoder(latent_dim=self.rssm.latent_dim, 
                                            deter_dim=self.rssm.rnn_hidden, 
                                            output_shape=obs_shape).to(self.device)
        
        self.reward_predictor = RewardPredictor(latent_dim=self.rssm.latent_dim, 
                                              deter_dim=self.rssm.rnn_hidden).to(self.device)
        
        self.actor = Actor(latent_dim=self.rssm.latent_dim, 
                          deter_dim=self.rssm.rnn_hidden, 
                          action_dim=action_dim).to(self.device)
        
        self.critic = Critic(latent_dim=self.rssm.latent_dim, 
                           deter_dim=self.rssm.rnn_hidden).to(self.device)

        # Optimizers
        self.wm_optimizer = optim.Adam(
            list(self.rssm.parameters()) + 
            list(self.obs_decoder.parameters()) + 
            list(self.reward_predictor.parameters()), 
            lr=dreamer_config.get('wm_lr', 1e-3)
        )
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=dreamer_config.get('actor_lr', 6e-4))
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=dreamer_config.get('critic_lr', 6e-4))

        # Replay buffer
        self.replay = SequenceReplayBuffer(
            capacity_episodes=dreamer_config.get('replay_capacity', 1000), 
            chunk_size=dreamer_config.get('chunk_size', 50)
        )

        # Training hyperparameters
        self.world_model_iters = dreamer_config.get('world_model_iters', 100)
        self.actor_critic_iters = dreamer_config.get('actor_critic_iters', 50)
        self.batch_size = dreamer_config.get('batch_size', 16)
        self.imagine_horizon = dreamer_config.get('imagine_horizon', 15)
        self.discount = dreamer_config.get('discount', 0.99)
        self.lam = dreamer_config.get('lambda', 0.95)

        # Loss scales
        self.img_scale = dreamer_config.get('img_scale', 1.0)
        self.rew_scale = dreamer_config.get('rew_scale', 1.0)
        self.kl_scale = dreamer_config.get('kl_scale', 1.0)
        self.free_nats = dreamer_config.get('free_nats', 3.0)
        self.value_scale = dreamer_config.get('value_scale', 1.0)
        self.actor_scale = dreamer_config.get('actor_scale', 1.0)
        self.entropy_scale = dreamer_config.get('entropy_scale', 1e-3)

        # Exploration
        self.exploration_noise = dreamer_config.get('exploration_noise', 0.1)
        self.max_episode_length = dreamer_config.get('max_episode_length', 1000)

        # Checkpointing
        self.checkpoint_folder = os.path.join(self.simulator_folder, 'dreamer_checkpoints')
        os.makedirs(self.checkpoint_folder, exist_ok=True)
        self.checkpoint_every = dreamer_config.get('checkpoint_every', 1000)

        # State management
        self.num_steps = 0
        self.env_states = [self.rssm.init_state(1, self.device) for _ in range(self.n_envs)]

    def _extract_vision_obs(self, obs):
        """Extract vision observations from potentially Dict observation space."""
        if self.use_dict_obs:
            if isinstance(obs, list):
                return np.array([extract_vision_obs(o) for o in obs])
            else:
                return extract_vision_obs(obs)
        else:
            return obs

    def world_model_loss(self, obs_seq, act_seq, rew_seq):
        """Compute world model loss."""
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
        obs_target = obs_seq.reshape(B*T, *obs_seq.shape[2:])
        rew_target = rew_seq.reshape(B*T)

        # Observation reconstruction loss
        obs_pred = self.obs_decoder(h_flat, z_flat)
        img_loss = F.mse_loss(obs_pred, obs_target, reduction='mean')

        # Reward prediction loss
        rew_pred = self.reward_predictor(h_flat, z_flat)
        if rew_pred.dim() == 2:
            rew_pred = rew_pred.squeeze(-1)
        rew_loss = F.mse_loss(rew_pred, rew_target, reduction='mean')

        # KL divergence loss
        kl = self.rssm.kl_normal(post_mean, post_std, prior_mean, prior_std)
        kl = torch.mean(torch.clamp(kl, min=self.free_nats))

        total_loss = self.img_scale * img_loss + self.rew_scale * rew_loss + self.kl_scale * kl
        metrics = {
            'img_loss': img_loss.item(), 
            'rew_loss': rew_loss.item(), 
            'kl': kl.item(), 
            'total_loss': total_loss.item()
        }
        return total_loss, metrics

    def train_world_model(self, iters: int):
        """Train the world model."""
        if not self.replay.can_sample(self.batch_size):
            return {}
        
        stats = defaultdict(float)
        for i in range(iters):
            obs_batch, act_batch, rew_batch = self.replay.sample_batch(self.batch_size)
            self.wm_optimizer.zero_grad()
            loss, metrics = self.world_model_loss(obs_batch, act_batch, rew_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.rssm.parameters()) + 
                list(self.obs_decoder.parameters()) + 
                list(self.reward_predictor.parameters()), 
                100.0
            )
            self.wm_optimizer.step()
            for k, v in metrics.items():
                stats[k] += v
        
        for k in stats:
            stats[k] /= max(1, iters)
        return stats

    def imagine_and_update_actor_critic(self, starts, num_variants=16, perturb_std=0.01):
        """
        Imagines multiple trajectories per starting latent by applying small perturbations,
        then updates actor and critic based on all imagined rollouts.

        Args:
            starts: dict with 'h' and 'z' tensors from real experiences
            num_variants: number of perturbed rollouts per starting latent
            perturb_std: standard deviation of Gaussian noise to apply to latents
        """
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()

        h_starts = starts['h']
        z_starts = starts['z']

        imagined_rewards = []
        imagined_values = []
        imagined_log_probs = []

        B = h_starts.shape[0]

        for i in range(B):  # Loop over each real start
            h0 = h_starts[i:i+1]  # Keep batch dimension
            z0 = z_starts[i:i+1]
            
            for v in range(num_variants):  # Loop over perturbed variants
                # Apply small Gaussian perturbation
                h_current = h0 + torch.randn_like(h0) * perturb_std
                z_current = z0 + torch.randn_like(z0) * perturb_std

                variant_rewards = []
                variant_values = []
                variant_log_probs = []

                for t in range(self.imagine_horizon):
                    action, log_prob, mean = self.actor(h_current, z_current)
                    variant_log_probs.append(log_prob)
                    
                    value = self.critic(h_current, z_current)
                    variant_values.append(value)
                    
                    reward = self.reward_predictor(h_current.detach(), z_current.detach())
                    if reward.dim() == 2:
                        reward = reward.squeeze(-1)
                    variant_rewards.append(reward.detach())
                    
                    # Next latent step
                    with torch.no_grad():
                        rnn_input = torch.cat([z_current, action.detach()], dim=-1)
                        h_next = self.rssm.rnn(rnn_input, h_current)
                        z_mean, z_std = self.rssm.prior(h_next)
                        z_next = self.rssm.sample_gaussian(z_mean, z_std)
                        h_current = h_next.detach()
                        z_current = z_next.detach()

                # Stack this variant's trajectory
                imagined_rewards.append(torch.stack(variant_rewards, dim=0))
                imagined_values.append(torch.stack(variant_values, dim=0))
                imagined_log_probs.append(torch.stack(variant_log_probs, dim=0))

        # Convert lists into tensors of shape (B*num_variants, imagine_horizon, ...)
        imagined_rewards = torch.stack(imagined_rewards, dim=0).transpose(0,1)  # shape (B*num_variants, T)
        imagined_values = torch.stack(imagined_values, dim=0).transpose(0,1)
        imagined_log_probs = torch.stack(imagined_log_probs, dim=0).transpose(0,1)

        bootstrap = imagined_values[:, -1].detach()
        returns = self.lambda_return(
            imagined_rewards, imagined_values.detach(), bootstrap, 
            self.discount, self.lam
        )

        critic_loss = F.mse_loss(imagined_values.view(-1), returns.view(-1)) * self.value_scale
        advantages = returns - imagined_values.detach()
        actor_loss = -(imagined_log_probs * advantages.detach()).mean() * self.actor_scale

        if self.entropy_scale > 0:
            entropy_loss = imagined_log_probs.mean() * self.entropy_scale
            actor_loss = actor_loss + entropy_loss

        total_loss = critic_loss + actor_loss
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0)

        self.actor_optimizer.step()
        self.critic_optimizer.step()

        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'total_loss': total_loss.item(),
            'imagined_reward_mean': imagined_rewards.mean().item(),
            'imagined_value_mean': imagined_values.mean().item(),
            'returns_mean': returns.mean().item(),
            'advantages_mean': advantages.mean().item()
        }

    def sample_posterior_starts(self, batch_size: int):
        """Sample posterior start states from replay buffer."""
        obs_batch, act_batch, rew_batch = self.replay.sample_batch(batch_size)
        obs_batch = obs_batch.to(self.device)
        act_batch = act_batch.to(self.device)
        out = self.rssm.observe(obs_batch, act_batch)
        final_h = out['h'][:, -1, :].detach()
        final_z = out['z'][:, -1, :].detach()
        return {'h': final_h, 'z': final_z}

    def get_action(self, obs, env_idx):
        """Get action from current observation using current RSSM state."""
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
            
            # Get observation embedding
            obs_embed = self.rssm.encoder(obs_tensor)
            obs_embed = self.rssm.obs_embed(obs_embed)
            
            # Get current state
            current_state = self.env_states[env_idx]
            h_current = current_state['h']
            
            # Get posterior distribution and sample
            post_mean, post_std = self.rssm.posterior(h_current, obs_embed)
            z_current = self.rssm.sample_gaussian(post_mean, post_std)
            
            # Get action from actor
            action, _, _ = self.actor(h_current, z_current)
            action = action.cpu().numpy().squeeze(0)
            
            return action, {'h': h_current, 'z': z_current}

    def update_env_state(self, env_idx, action, new_state):
        """Update the RSSM state for a specific environment."""
        with torch.no_grad():
            current_state = self.env_states[env_idx]
            action_tensor = torch.from_numpy(action).float().unsqueeze(0).to(self.device)
            
            # RNN transition
            rnn_input = torch.cat([current_state['z'], action_tensor], dim=-1)
            h_new = self.rssm.rnn(rnn_input, current_state['h'])
            
            # Use the new latent state from get_action
            self.env_states[env_idx] = {'h': h_new, 'z': new_state['z']}

    def learn(self, callback=None, total_timesteps: int = 10_000_000, 
              collect_every: int = 100, seed: Optional[int] = None, **kwargs):
        """Main training loop with fixed action selection and state management."""
        print('Training start...')
        if kwargs:
            print(f"Ignoring additional parameters: {list(kwargs.keys())}")
        
        # Reset environments
        reset_result = self.envs.reset()
        if isinstance(reset_result, tuple):
            obs, _ = reset_result
        else:
            obs = reset_result
        
        obs = self._extract_vision_obs(obs)
        
        # Initialize episode storage
        episode_obs = [[] for _ in range(self.n_envs)]
        episode_acts = [[] for _ in range(self.n_envs)]
        episode_rews = [[] for _ in range(self.n_envs)]

        start_time = time.time()
        steps = 0
        
        while steps < total_timesteps:
            print(f'Step: {steps}')
            
            # Collect environment interactions
            for _ in range(collect_every):
                actions = []
                
                # Get actions for each environment
                for i in range(self.n_envs):
                    if self.replay.can_sample(1):  # Use learned policy
                        action, new_state = self.get_action(obs[i], i)
                    else:  # Random exploration
                        action = self.envs.action_space.sample()
                        new_state = None
                    
                    # Add exploration noise
                    action += np.random.normal(0, self.exploration_noise, size=action.shape)
                    action = np.clip(action, self.envs.action_space.low, self.envs.action_space.high)
                    actions.append(action)
                
                actions = np.array(actions)
                
                # Step environments
                step_result = self.envs.step(actions)
                if len(step_result) == 4:
                    obs, rewards, done, infos = step_result
                    term = done
                    trunc = [False] * len(done)
                else:
                    obs, rewards, term, trunc, infos = step_result
                
                obs = self._extract_vision_obs(obs)
                steps += self.n_envs
                self.num_steps += self.n_envs
                
                # Store experiences and handle episode endings
                for i in range(self.n_envs):
                    episode_obs[i].append(obs[i])
                    episode_acts[i].append(actions[i])
                    episode_rews[i].append(rewards[i])
                    
                    # Update environment state if using learned policy
                    if self.replay.can_sample(1):
                        _, new_state = self.get_action(obs[i], i)
                        self.update_env_state(i, actions[i], new_state)
                    
                    done_flag = term[i] or trunc[i]
                    if done_flag or len(episode_obs[i]) >= self.max_episode_length:
                        final_reward = sum(episode_rews[i])
                        print(f"Episode finished with reward: {final_reward}")
                        
                        if len(episode_obs[i]) > 1:  # Need at least 2 steps for sequences
                            self.replay.add_episode(episode_obs[i], episode_acts[i], episode_rews[i])
                        
                        # Reset episode storage and environment state
                        episode_obs[i] = []
                        episode_acts[i] = []
                        episode_rews[i] = []
                        self.env_states[i] = self.rssm.init_state(1, self.device)

            # Train world model
            if self.replay.can_sample(self.batch_size):
                print('Train world model...')
                wm_stats = self.train_world_model(self.world_model_iters)
                print(f"World model stats: {wm_stats}")
                
                # Train actor-critic
                print('Train actor critic...')
                starts = self.sample_posterior_starts(self.batch_size)
                ac_stats = self.imagine_and_update_actor_critic(starts)
                print(f"Actor-critic stats: {ac_stats}")
            else:
                print(f"Not enough data for training. Replay buffer size: {len(self.replay.storage)}")

            # Checkpointing
            if self.num_steps % self.checkpoint_every < self.n_envs:
                chk_path = os.path.join(self.checkpoint_folder, f'dreamer_{self.num_steps}.pth')
                torch.save({
                    'rssm': self.rssm.state_dict(),
                    'obs_decoder': self.obs_decoder.state_dict(),
                    'reward_predictor': self.reward_predictor.state_dict(),
                    'actor': self.actor.state_dict(),
                    'critic': self.critic.state_dict(),
                    'wm_optimizer': self.wm_optimizer.state_dict(),
                    'actor_optimizer': self.actor_optimizer.state_dict(),
                    'critic_optimizer': self.critic_optimizer.state_dict(),
                    'num_steps': self.num_steps,
                }, chk_path)
                print(f"Checkpoint saved at step {self.num_steps}")

        print("Training finished. Time elapsed:", time.time() - start_time)

    def lambda_return(self, rewards, values, bootstrap, discount, lam):
        """Compute lambda returns for actor-critic training."""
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