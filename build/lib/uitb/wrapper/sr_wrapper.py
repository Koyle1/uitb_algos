import gym
import copy
import numpy as np

class SiblingRivalryWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.last_initial_state = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Save initial mujoco state for cloning siblings
        self.last_initial_state = (copy.deepcopy(self.env.model), copy.deepcopy(self.env.data))
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["sr_reward"] = reward  # can log separate SR reward
        return obs, reward, terminated, truncated, info