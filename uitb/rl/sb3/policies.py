import collections
import warnings
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import gymnasium as gym
import numpy as np
import torch as th
from torch import nn

from stable_baselines3.common.distributions import (
    BernoulliDistribution,
    CategoricalDistribution,
    DiagGaussianDistribution,
    Distribution,
    MultiCategoricalDistribution,
    StateDependentNoiseDistribution,
    make_proba_distribution,
    SquashedDiagGaussianDistribution,
)
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    MlpExtractor,
    NatureCNN,
    create_mlp,
)
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.sac.policies import SACPolicy, Actor, ContinuousCritic
from stable_baselines3.td3.policies import TD3Policy


class ActorCriticPolicyStdDecay(BasePolicy):
  """
  Policy class for actor-critic algorithms (has both policy and value prediction).
  Used by A2C, PPO and the likes.

  :param observation_space: Observation space
  :param action_space: Action space
  :param lr_schedule: Learning rate schedule (could be constant)
  :param net_arch: The specification of the policy and value networks.
  :param activation_fn: Activation function
  :param ortho_init: Whether to use or not orthogonal initialization
  :param use_sde: Whether to use State Dependent Exploration or not
  :param log_std_init: Initial value for the log standard deviation
  :param std_decay_threshold: If a value (0, 1] is given then std is not learned and instead decays linearly
  :param std_decay_min: Minimum std value
  :param full_std: Whether to use (n_features x n_actions) parameters
      for the std instead of only (n_features,) when using gSDE
  :param sde_net_arch: Network architecture for extracting features
      when using gSDE. If None, the latent features from the policy will be used.
      Pass an empty list to use the states as features.
  :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
      a positive standard deviation (cf paper). It allows to keep variance
      above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
  :param squash_output: Whether to squash the output using a tanh function,
      this allows to ensure boundaries when using gSDE.
  :param features_extractor_class: Features extractor to use.
  :param features_extractor_kwargs: Keyword arguments
      to pass to the features extractor.
  :param normalize_images: Whether to normalize images or not,
       dividing by 255.0 (True by default)
  :param optimizer_class: The optimizer to use,
      ``th.optim.Adam`` by default
  :param optimizer_kwargs: Additional keyword arguments,
      excluding the learning rate, to pass to the optimizer
  """

  def __init__(
      self,
      observation_space: gym.spaces.Space,
      action_space: gym.spaces.Space,
      lr_schedule: Schedule,
      net_arch: Optional[List[Union[int, Dict[str, List[int]]]]] = None,
      activation_fn: Type[nn.Module] = nn.Tanh,
      ortho_init: bool = True,
      use_sde: bool = False,
      log_std_init: float = 0.0,
      std_decay_threshold: float = 0.0,
      std_decay_min: float = 0.1,
      full_std: bool = True,
      sde_net_arch: Optional[List[int]] = None,
      use_expln: bool = False,
      squash_output: bool = False,
      features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
      features_extractor_kwargs: Optional[Dict[str, Any]] = None,
      normalize_images: bool = True,
      optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
      optimizer_kwargs: Optional[Dict[str, Any]] = None,
      wandb_id: str = None
  ):

    if optimizer_kwargs is None:
      optimizer_kwargs = {}
      # Small values to avoid NaN in Adam optimizer
      if optimizer_class == th.optim.Adam:
        optimizer_kwargs["eps"] = 1e-5

    super(ActorCriticPolicyStdDecay, self).__init__(
      observation_space,
      action_space,
      features_extractor_class,
      features_extractor_kwargs,
      optimizer_class=optimizer_class,
      optimizer_kwargs=optimizer_kwargs,
      squash_output=squash_output,
    )

    # Default network architecture, from stable-baselines
    if net_arch is None:
      if features_extractor_class == FlattenExtractor:
        net_arch = [dict(pi=[64, 64], vf=[64, 64])]
      else:
        net_arch = []

    self.net_arch = net_arch
    self.activation_fn = activation_fn
    self.ortho_init = ortho_init

    self.features_extractor = features_extractor_class(self.observation_space, **self.features_extractor_kwargs)
    self.features_dim = self.features_extractor.features_dim

    self.normalize_images = normalize_images
    assert 0 <= std_decay_threshold <= 1, "std decay threshold must be included in range [0, 1]"
    self.std_decay_threshold = std_decay_threshold
    self.std_decay_min = std_decay_min
    self.log_std_init = log_std_init
    dist_kwargs = None
    # Keyword arguments for gSDE distribution
    if use_sde:
      dist_kwargs = {
        "full_std": full_std,
        "squash_output": squash_output,
        "use_expln": use_expln,
        "learn_features": sde_net_arch is not None,
      }

    self.sde_features_extractor = None
    self.sde_net_arch = sde_net_arch
    self.use_sde = use_sde
    self.dist_kwargs = dist_kwargs

    # Action distribution
    self.action_dist = make_proba_distribution(action_space, use_sde=use_sde, dist_kwargs=dist_kwargs)

    self._build(lr_schedule)

  def _get_constructor_parameters(self) -> Dict[str, Any]:
    data = super()._get_constructor_parameters()

    default_none_kwargs = self.dist_kwargs or collections.defaultdict(lambda: None)

    data.update(
      dict(
        net_arch=self.net_arch,
        activation_fn=self.activation_fn,
        use_sde=self.use_sde,
        log_std_init=self.log_std_init,
        squash_output=default_none_kwargs["squash_output"],
        full_std=default_none_kwargs["full_std"],
        sde_net_arch=default_none_kwargs["sde_net_arch"],
        use_expln=default_none_kwargs["use_expln"],
        lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
        ortho_init=self.ortho_init,
        optimizer_class=self.optimizer_class,
        optimizer_kwargs=self.optimizer_kwargs,
        features_extractor_class=self.features_extractor_class,
        features_extractor_kwargs=self.features_extractor_kwargs,
      )
    )
    return data

  def reset_noise(self, n_envs: int = 1) -> None:
    """
    Sample new weights for the exploration matrix.

    :param n_envs:
    """
    assert isinstance(self.action_dist,
                      StateDependentNoiseDistribution), "reset_noise() is only available when using gSDE"
    self.action_dist.sample_weights(self.log_std, batch_size=n_envs)

  def _build_mlp_extractor(self) -> None:
    """
    Create the policy and value networks.
    Part of the layers can be shared.
    """
    # Note: If net_arch is None and some features extractor is used,
    #       net_arch here is an empty list and mlp_extractor does not
    #       really contain any layers (acts like an identity module).
    self.mlp_extractor = MlpExtractor(
      self.features_dim, net_arch=self.net_arch, activation_fn=self.activation_fn, device=self.device
    )

  def _build(self, lr_schedule: Schedule) -> None:
    """
    Create the networks and the optimizer.

    :param lr_schedule: Learning rate schedule
        lr_schedule(1) is the initial learning rate
    """
    self._build_mlp_extractor()

    latent_dim_pi = self.mlp_extractor.latent_dim_pi

    # Separate features extractor for gSDE
    if self.sde_net_arch is not None:
      self.sde_features_extractor, latent_sde_dim = create_sde_features_extractor(
        self.features_dim, self.sde_net_arch, self.activation_fn
      )

    if isinstance(self.action_dist, DiagGaussianDistribution):
      self.action_net, self.log_std = self.action_dist.proba_distribution_net(
        latent_dim=latent_dim_pi, log_std_init=self.log_std_init
      )
    elif isinstance(self.action_dist, StateDependentNoiseDistribution):
      latent_sde_dim = latent_dim_pi if self.sde_net_arch is None else latent_sde_dim
      self.action_net, self.log_std = self.action_dist.proba_distribution_net(
        latent_dim=latent_dim_pi, latent_sde_dim=latent_sde_dim, log_std_init=self.log_std_init
      )
    elif isinstance(self.action_dist, CategoricalDistribution):
      self.action_net = self.action_dist.proba_distribution_net(latent_dim=latent_dim_pi)
    elif isinstance(self.action_dist, MultiCategoricalDistribution):
      self.action_net = self.action_dist.proba_distribution_net(latent_dim=latent_dim_pi)
    elif isinstance(self.action_dist, BernoulliDistribution):
      self.action_net = self.action_dist.proba_distribution_net(latent_dim=latent_dim_pi)
    else:
      raise NotImplementedError(f"Unsupported distribution '{self.action_dist}'.")

    # If we're doing linearly decaying std, then self.log_std must be excluded from gradient calculation graph
    if self.std_decay_threshold > 0:
      self.log_std.requires_grad_(False)

    self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
    # Init weights: use orthogonal initialization
    # with small initial weight for the output
    if self.ortho_init:
      # TODO: check for features_extractor
      # Values from stable-baselines.
      # features_extractor/mlp values are
      # originally from openai/baselines (default gains/init_scales).
      module_gains = {
        self.features_extractor: np.sqrt(2),
        self.mlp_extractor: np.sqrt(2),
        self.action_net: 0.01,
        self.value_net: 1,
      }
      for module, gain in module_gains.items():
        module.apply(partial(self.init_weights, gain=gain))

    # Setup optimizer with initial learning rate
    self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

  def forward(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
    """
    Forward pass in all the networks (actor and critic)

    :param obs: Observation
    :param deterministic: Whether to sample or use deterministic actions
    :return: action, value and log probability of the action
    """
    latent_pi, latent_vf, latent_sde = self._get_latent(obs)
    # Evaluate the values for the given observations
    values = self.value_net(latent_vf)
    distribution = self._get_action_dist_from_latent(latent_pi, latent_sde=latent_sde)
    actions = distribution.get_actions(deterministic=deterministic)
    log_prob = distribution.log_prob(actions)
    return actions, values, log_prob

  def _get_latent(self, obs: th.Tensor) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
    """
    Get the latent code (i.e., activations of the last layer of each network)
    for the different networks.

    :param obs: Observation
    :return: Latent codes
        for the actor, the value function and for gSDE function
    """
    # Preprocess the observation if needed
    features = self.extract_features(obs, self.features_extractor)
    latent_pi, latent_vf = self.mlp_extractor(features)

    # Features for sde
    latent_sde = latent_pi
    if self.sde_features_extractor is not None:
      latent_sde = self.sde_features_extractor(features)
    return latent_pi, latent_vf, latent_sde

  def _get_action_dist_from_latent(self, latent_pi: th.Tensor, latent_sde: Optional[th.Tensor] = None) -> Distribution:
    """
    Retrieve action distribution given the latent codes.

    :param latent_pi: Latent code for the actor
    :param latent_sde: Latent code for the gSDE exploration function
    :return: Action distribution
    """
    mean_actions = self.action_net(latent_pi)

    if isinstance(self.action_dist, DiagGaussianDistribution):
      return self.action_dist.proba_distribution(mean_actions, self.log_std)
    elif isinstance(self.action_dist, CategoricalDistribution):
      # Here mean_actions are the logits before the softmax
      return self.action_dist.proba_distribution(action_logits=mean_actions)
    elif isinstance(self.action_dist, MultiCategoricalDistribution):
      # Here mean_actions are the flattened logits
      return self.action_dist.proba_distribution(action_logits=mean_actions)
    elif isinstance(self.action_dist, BernoulliDistribution):
      # Here mean_actions are the logits (before rounding to get the binary actions)
      return self.action_dist.proba_distribution(action_logits=mean_actions)
    elif isinstance(self.action_dist, StateDependentNoiseDistribution):
      return self.action_dist.proba_distribution(mean_actions, self.log_std, latent_sde)
    else:
      raise ValueError("Invalid action distribution")

  def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
    """
    Get the action according to the policy for a given observation.

    :param observation:
    :param deterministic: Whether to use stochastic or deterministic actions
    :return: Taken action according to the policy
    """
    latent_pi, _, latent_sde = self._get_latent(observation)
    distribution = self._get_action_dist_from_latent(latent_pi, latent_sde)
    return distribution.get_actions(deterministic=deterministic)

  def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
    """
    Evaluate actions according to the current policy,
    given the observations.

    :param obs:
    :param actions:
    :return: estimated value, log likelihood of taking those actions
        and entropy of the action distribution.
    """
    latent_pi, latent_vf, latent_sde = self._get_latent(obs)
    distribution = self._get_action_dist_from_latent(latent_pi, latent_sde)
    log_prob = distribution.log_prob(actions)
    values = self.value_net(latent_vf)
    return values, log_prob, distribution.entropy()

class ActorCriticPolicyTanhActions(BasePolicy):
  """
  Policy class for actor-critic algorithms (has both policy and value prediction).
  Used by A2C, PPO and the likes.

  :param observation_space: Observation space
  :param action_space: Action space
  :param lr_schedule: Learning rate schedule (could be constant)
  :param net_arch: The specification of the policy and value networks.
  :param activation_fn: Activation function
  :param ortho_init: Whether to use or not orthogonal initialization
  :param use_sde: Whether to use State Dependent Exploration or not
  :param log_std_init: Initial value for the log standard deviation
  :param full_std: Whether to use (n_features x n_actions) parameters
      for the std instead of only (n_features,) when using gSDE
  :param sde_net_arch: Network architecture for extracting features
      when using gSDE. If None, the latent features from the policy will be used.
      Pass an empty list to use the states as features.
  :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
      a positive standard deviation (cf paper). It allows to keep variance
      above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
  :param squash_output: Whether to squash the output using a tanh function,
      this allows to ensure boundaries when using gSDE.
  :param features_extractor_class: Features extractor to use.
  :param features_extractor_kwargs: Keyword arguments
      to pass to the features extractor.
  :param normalize_images: Whether to normalize images or not,
       dividing by 255.0 (True by default)
  :param optimizer_class: The optimizer to use,
      ``th.optim.Adam`` by default
  :param optimizer_kwargs: Additional keyword arguments,
      excluding the learning rate, to pass to the optimizer
  """

  def __init__(
      self,
      observation_space: gym.spaces.Space,
      action_space: gym.spaces.Space,
      lr_schedule: Schedule,
      net_arch: Optional[List[Union[int, Dict[str, List[int]]]]] = None,
      activation_fn: Type[nn.Module] = nn.Tanh,
      ortho_init: bool = True,
      use_sde: bool = False,
      log_std_init: float = 0.0,
      full_std: bool = True,
      sde_net_arch: Optional[List[int]] = None,
      use_expln: bool = False,
      squash_output: bool = False,
      features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
      features_extractor_kwargs: Optional[Dict[str, Any]] = None,
      normalize_images: bool = True,
      optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
      optimizer_kwargs: Optional[Dict[str, Any]] = None,
      wandb_id: str = None
  ):

    if optimizer_kwargs is None:
      optimizer_kwargs = {}
      # Small values to avoid NaN in Adam optimizer
      if optimizer_class == th.optim.Adam:
        optimizer_kwargs["eps"] = 1e-5

    super(ActorCriticPolicyTanhActions, self).__init__(
      observation_space,
      action_space,
      features_extractor_class,
      features_extractor_kwargs,
      optimizer_class=optimizer_class,
      optimizer_kwargs=optimizer_kwargs,
      squash_output=squash_output
    )

    # Default network architecture, from stable-baselines
    if net_arch is None:
      if features_extractor_class == NatureCNN:
        net_arch = []
      else:
        net_arch = [dict(pi=[64, 64], vf=[64, 64])]

    self.net_arch = net_arch
    self.activation_fn = activation_fn
    self.ortho_init = ortho_init

    self.features_extractor = features_extractor_class(self.observation_space, **self.features_extractor_kwargs)
    self.features_dim = self.features_extractor.features_dim

    self.normalize_images = normalize_images
    self.log_std_init = log_std_init
    dist_kwargs = None
    # Keyword arguments for gSDE distribution
    if use_sde:
      dist_kwargs = {
        "full_std": full_std,
        "squash_output": squash_output,
        "use_expln": use_expln,
        "learn_features": False,
      }

    if sde_net_arch is not None:
      warnings.warn("sde_net_arch is deprecated and will be removed in SB3 v2.4.0.", DeprecationWarning)

    self.use_sde = use_sde
    self.dist_kwargs = dist_kwargs

    # Action distribution
    self.action_dist = make_proba_distribution(action_space, use_sde=use_sde, dist_kwargs=dist_kwargs)

    self._build(lr_schedule)

  def _get_constructor_parameters(self) -> Dict[str, Any]:
    data = super()._get_constructor_parameters()

    default_none_kwargs = self.dist_kwargs or collections.defaultdict(lambda: None)

    data.update(
      dict(
        net_arch=self.net_arch,
        activation_fn=self.activation_fn,
        use_sde=self.use_sde,
        log_std_init=self.log_std_init,
        squash_output=default_none_kwargs["squash_output"],
        full_std=default_none_kwargs["full_std"],
        use_expln=default_none_kwargs["use_expln"],
        lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
        ortho_init=self.ortho_init,
        optimizer_class=self.optimizer_class,
        optimizer_kwargs=self.optimizer_kwargs,
        features_extractor_class=self.features_extractor_class,
        features_extractor_kwargs=self.features_extractor_kwargs,
      )
    )
    return data

  def reset_noise(self, n_envs: int = 1) -> None:
    """
    Sample new weights for the exploration matrix.

    :param n_envs:
    """
    assert isinstance(self.action_dist,
                      StateDependentNoiseDistribution), "reset_noise() is only available when using gSDE"
    self.action_dist.sample_weights(self.log_std, batch_size=n_envs)

  def _build_mlp_extractor(self) -> None:
    """
    Create the policy and value networks.
    Part of the layers can be shared.
    """
    # Note: If net_arch is None and some features extractor is used,
    #       net_arch here is an empty list and mlp_extractor does not
    #       really contain any layers (acts like an identity module).
    self.mlp_extractor = MlpExtractor(
      self.features_dim,
      net_arch=self.net_arch,
      activation_fn=self.activation_fn,
      device=self.device,
    )

  def _build(self, lr_schedule: Schedule) -> None:
    """
    Create the networks and the optimizer.

    :param lr_schedule: Learning rate schedule
        lr_schedule(1) is the initial learning rate
    """
    self._build_mlp_extractor()

    latent_dim_pi = self.mlp_extractor.latent_dim_pi

    if isinstance(self.action_dist, DiagGaussianDistribution):
      self.action_net, self.log_std = self.action_dist.proba_distribution_net(
        latent_dim=latent_dim_pi, log_std_init=self.log_std_init
      )
    elif isinstance(self.action_dist, StateDependentNoiseDistribution):
      self.action_net, self.log_std = self.action_dist.proba_distribution_net(
        latent_dim=latent_dim_pi, latent_sde_dim=latent_dim_pi, log_std_init=self.log_std_init
      )
    elif isinstance(self.action_dist, (CategoricalDistribution, MultiCategoricalDistribution, BernoulliDistribution)):
      self.action_net = self.action_dist.proba_distribution_net(latent_dim=latent_dim_pi)
    else:
      raise NotImplementedError(f"Unsupported distribution '{self.action_dist}'.")

    self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
    # Init weights: use orthogonal initialization
    # with small initial weight for the output
    if self.ortho_init:
      # TODO: check for features_extractor
      # Values from stable-baselines.
      # features_extractor/mlp values are
      # originally from openai/baselines (default gains/init_scales).
      module_gains = {
        self.features_extractor: np.sqrt(2),
        self.mlp_extractor: np.sqrt(2),
        self.action_net: 0.01,
        self.value_net: 1,
      }
      for module, gain in module_gains.items():
        module.apply(partial(self.init_weights, gain=gain))

    # Setup optimizer with initial learning rate
    self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

  def forward(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
    """
    Forward pass in all the networks (actor and critic)

    :param obs: Observation
    :param deterministic: Whether to sample or use deterministic actions
    :return: action, value and log probability of the action
    """
    # Preprocess the observation if needed
    features = self.extract_features(obs, self.features_extractor)
    latent_pi, latent_vf = self.mlp_extractor(features)
    # Evaluate the values for the given observations
    values = self.value_net(latent_vf)
    distribution = self._get_action_dist_from_latent(latent_pi)
    actions = distribution.get_actions(deterministic=deterministic)
    log_prob = distribution.log_prob(actions)
    return actions, values, log_prob

  def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> Distribution:
    """
    Retrieve action distribution given the latent codes.

    :param latent_pi: Latent code for the actor
    :return: Action distribution
    """
    mean_actions = self.action_net(latent_pi)
    mean_actions = th.tanh(mean_actions)

    if isinstance(self.action_dist, DiagGaussianDistribution):
      return self.action_dist.proba_distribution(mean_actions, self.log_std)
    elif isinstance(self.action_dist, CategoricalDistribution):
      # Here mean_actions are the logits before the softmax
      return self.action_dist.proba_distribution(action_logits=mean_actions)
    elif isinstance(self.action_dist, MultiCategoricalDistribution):
      # Here mean_actions are the flattened logits
      return self.action_dist.proba_distribution(action_logits=mean_actions)
    elif isinstance(self.action_dist, BernoulliDistribution):
      # Here mean_actions are the logits (before rounding to get the binary actions)
      return self.action_dist.proba_distribution(action_logits=mean_actions)
    elif isinstance(self.action_dist, StateDependentNoiseDistribution):
      return self.action_dist.proba_distribution(mean_actions, self.log_std, latent_pi)
    else:
      raise ValueError("Invalid action distribution")

  def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
    """
    Get the action according to the policy for a given observation.

    :param observation:
    :param deterministic: Whether to use stochastic or deterministic actions
    :return: Taken action according to the policy
    """
    return self.get_distribution(observation).get_actions(deterministic=deterministic)

  def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
    """
    Evaluate actions according to the current policy,
    given the observations.

    :param obs:
    :param actions:
    :return: estimated value, log likelihood of taking those actions
        and entropy of the action distribution.
    """
    # Preprocess the observation if needed
    features = self.extract_features(obs, self.features_extractor)
    latent_pi, latent_vf = self.mlp_extractor(features)
    distribution = self._get_action_dist_from_latent(latent_pi)
    log_prob = distribution.log_prob(actions)
    values = self.value_net(latent_vf)
    return values, log_prob, distribution.entropy()

  def get_distribution(self, obs: th.Tensor) -> Distribution:
    """
    Get the current policy distribution given the observations.

    :param obs:
    :return: the action distribution.
    """
    features = self.extract_features(obs, self.features_extractor)
    latent_pi = self.mlp_extractor.forward_actor(features)
    return self._get_action_dist_from_latent(latent_pi)

  def predict_values(self, obs: th.Tensor) -> th.Tensor:
    """
    Get the estimated values according to the current policy given the observations.

    :param obs:
    :return: the estimated values.
    """
    features = self.extract_features(obs, self.features_extractor)
    latent_vf = self.mlp_extractor.forward_critic(features)
    return self.value_net(latent_vf)

class MultiInputActorCriticPolicyTanhActions(ActorCriticPolicyTanhActions):
  """
  MultiInputActorClass policy class for actor-critic algorithms (has both policy and value prediction).
  Used by A2C, PPO and the likes.

  :param observation_space: Observation space (Tuple)
  :param action_space: Action space
  :param lr_schedule: Learning rate schedule (could be constant)
  :param net_arch: The specification of the policy and value networks.
  :param activation_fn: Activation function
  :param ortho_init: Whether to use or not orthogonal initialization
  :param use_sde: Whether to use State Dependent Exploration or not
  :param log_std_init: Initial value for the log standard deviation
  :param full_std: Whether to use (n_features x n_actions) parameters
      for the std instead of only (n_features,) when using gSDE
  :param sde_net_arch: Network architecture for extracting features
      when using gSDE. If None, the latent features from the policy will be used.
      Pass an empty list to use the states as features.
  :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
      a positive standard deviation (cf paper). It allows to keep variance
      above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
  :param squash_output: Whether to squash the output using a tanh function,
      this allows to ensure boundaries when using gSDE.
  :param features_extractor_class: Uses the CombinedExtractor
  :param features_extractor_kwargs: Keyword arguments
      to pass to the feature extractor.
  :param normalize_images: Whether to normalize images or not,
       dividing by 255.0 (True by default)
  :param optimizer_class: The optimizer to use,
      ``th.optim.Adam`` by default
  :param optimizer_kwargs: Additional keyword arguments,
      excluding the learning rate, to pass to the optimizer
  """

  def __init__(
      self,
      observation_space: gym.spaces.Dict,
      action_space: gym.spaces.Space,
      lr_schedule: Schedule,
      net_arch: Optional[List[Union[int, Dict[str, List[int]]]]] = None,
      activation_fn: Type[nn.Module] = nn.Tanh,
      ortho_init: bool = True,
      use_sde: bool = False,
      log_std_init: float = 0.0,
      full_std: bool = True,
      sde_net_arch: Optional[List[int]] = None,
      use_expln: bool = False,
      squash_output: bool = False,
      features_extractor_class: Type[BaseFeaturesExtractor] = CombinedExtractor,
      features_extractor_kwargs: Optional[Dict[str, Any]] = None,
      normalize_images: bool = True,
      optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
      optimizer_kwargs: Optional[Dict[str, Any]] = None,
      wandb_id: str = None,
      sr_rivalry: bool = False
  ):
    super(MultiInputActorCriticPolicyTanhActions, self).__init__(
      observation_space,
      action_space,
      lr_schedule,
      net_arch,
      activation_fn,
      ortho_init,
      use_sde,
      log_std_init,
      full_std,
      sde_net_arch,
      use_expln,
      squash_output,
      features_extractor_class,
      features_extractor_kwargs,
      normalize_images,
      optimizer_class,
      optimizer_kwargs,
    )

#################################################################################################################################################################

############################ SAC ################################################################################################################################

class SacActorCriticPolicyTanhActions(SACPolicy):
    """
    Policy class for SAC algorithm with tanh actions.
    
    This class simply inherits from SACPolicy and overrides the actor creation
    to use a TanhActor instead of the standard Actor.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = True,
        wandb_id: str = None,
    ):
        print("DEBUG: Initializing SacActorCriticPolicyTanhActions")
        
        # Initialize parent with exact parameters (no extra keyword arguments)
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            use_sde,
            log_std_init,
            use_expln,
            clip_mean,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            n_critics,
            share_features_extractor,
        )
        print("DEBUG: Parent initialization complete")

    def make_actor(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> Actor:
        """
        Create a TanhActor instead of the standard Actor.
        """
        print("DEBUG: Creating TanhActor")
        
        # Get the standard actor kwargs
        actor_kwargs = self._update_features_extractor(
            self.actor_kwargs, features_extractor
        )
        
        print(f"DEBUG: Actor kwargs keys: {list(actor_kwargs.keys())}")
        print(f"DEBUG: Net arch: {actor_kwargs.get('net_arch', 'Not found')}")
        
        # Create TanhActor with the same kwargs as standard Actor
        tanh_actor = TanhActor(**actor_kwargs).to(self.device)
        
        print("DEBUG: TanhActor created successfully")
        return tanh_actor

class TanhActor(nn.Module):
    """
    Custom Actor network that applies tanh to the final actions (not the mean).
    This ensures proper exploration while keeping actions bounded.
    """
    
    def __init__(
        self,
        observation_space,
        action_space,
        net_arch: List[int],
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        full_std: bool = True,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        normalize_images: bool = True,
    ):
        super().__init__()
        
        self.observation_space = observation_space
        self.action_space = action_space
        self.net_arch = net_arch
        self.features_dim = features_dim
        self.activation_fn = activation_fn
        self.use_sde = use_sde
        self.full_std = full_std
        self.use_expln = use_expln
        self.clip_mean = clip_mean
        self.normalize_images = normalize_images
        self.log_std_init = log_std_init
        
        # Action dimension
        action_dim = action_space.shape[0]
        
        # Features extractor
        self.features_extractor = features_extractor
        
        # Policy network (latent_pi_net)
        if len(net_arch) > 0:
            # create_mlp returns a list, we need to wrap it in Sequential
            mlp_layers = create_mlp(features_dim, -1, net_arch, activation_fn)
            self.latent_pi_net = nn.Sequential(*mlp_layers)
            latent_pi_dim = net_arch[-1]
        else:
            self.latent_pi_net = nn.Identity()
            latent_pi_dim = features_dim
        
        # Mean output layer
        self.mu = nn.Linear(latent_pi_dim, action_dim)
        
        # Log standard deviation
        if use_sde:
            # SDE implementation
            self.action_dist = SquashedDiagGaussianDistribution(action_dim)
            self.log_std = None  # Will be set by SDE
            self.sde_features_extractor = None
        else:
            # Standard implementation
            if full_std:
                self.log_std = nn.Parameter(
                    th.ones(action_dim) * log_std_init, requires_grad=True
                )
            else:
                self.log_std = nn.Parameter(
                    th.tensor(log_std_init), requires_grad=True
                )
        
        # Constants for log std clipping
        self.LOG_STD_MIN = -20
        self.LOG_STD_MAX = 2
        
        print(f"Corrected TanhActor initialized with:")
        print(f"  - latent_pi_net: {self.latent_pi_net}")
        print(f"  - mu: {self.mu}")
        print(f"  - log_std: {self.log_std}")
    
    def extract_features(self, obs: th.Tensor, features_extractor: BaseFeaturesExtractor) -> th.Tensor:
        """
        Extract features from observations with type conversion.
        """
        # Convert observations to float32 if they're float64
        if isinstance(obs, dict):
            converted_obs = {}
            for key, value in obs.items():
                if isinstance(value, th.Tensor) and value.dtype == th.float64:
                    converted_obs[key] = value.float()
                else:
                    converted_obs[key] = value
            obs = converted_obs
        elif isinstance(obs, th.Tensor) and obs.dtype == th.float64:
            obs = obs.float()
        
        return features_extractor(obs)
    
    def get_action_dist_params(self, obs: th.Tensor) -> Tuple[th.Tensor, th.Tensor, Dict[str, th.Tensor]]:
        """
        Get the parameters for the action distribution.
        NOTE: We do NOT apply tanh to the mean here - that happens in forward()
        
        :param obs: Observation
        :return: Raw mean, log_std and optional keyword arguments for the distribution
        """
        features = self.extract_features(obs, self.features_extractor)
        latent_pi = self.latent_pi_net(features)
        mean_actions = self.mu(latent_pi)
        
        # DO NOT apply tanh here - keep the raw mean for proper exploration
        
        if self.use_sde:
            latent_sde = latent_pi
            if self.sde_features_extractor is not None:
                latent_sde = self.sde_features_extractor(features)
            return mean_actions, self.log_std, dict(latent_sde=latent_sde)
        
        # Handle log_std properly
        log_std = self.log_std
        if isinstance(log_std, th.Tensor):
            if log_std.dim() == 0:  # scalar
                log_std = log_std.expand(mean_actions.shape[-1:])
            log_std = log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
            
        return mean_actions, log_std, {}

    def forward(self, obs: th.Tensor, deterministic: bool = False) -> th.Tensor:
        """
        Forward pass to get actions.
        Tanh is applied to the FINAL actions, not the mean.
        
        :param obs: Observation
        :param deterministic: Whether to use deterministic actions
        :return: Actions bounded by tanh
        """
        mean_actions, log_std, kwargs = self.get_action_dist_params(obs)
        
        if deterministic:
            # Apply tanh to the mean for deterministic actions
            return th.tanh(mean_actions)
        
        # For stochastic actions: sample first, then apply tanh
        if self.use_sde:
            # Let SDE handle the sampling
            raw_actions = self.action_dist.get_actions(
                deterministic=False, 
                mean_actions=mean_actions, 
                **kwargs
            )
        else:
            # Sample from normal distribution
            std = log_std.exp()
            noise = th.randn_like(mean_actions)
            raw_actions = mean_actions + noise * std
        
        # Apply tanh to the final sampled actions
        return th.tanh(raw_actions)

    def action_log_prob(self, obs: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        Get actions and their log probabilities for the given observations.
        Properly handles the tanh transformation in the log probability calculation.
        
        :param obs: Observation
        :return: Actions and log probabilities
        """
        mean_actions, log_std, kwargs = self.get_action_dist_params(obs)
        
        if self.use_sde:
            # For SDE, this is more complex - use the distribution
            return self.action_dist.log_prob_from_params(mean_actions, log_std, **kwargs)
        else:
            # Sample raw actions (before tanh)
            log_std_clamped = log_std
            if isinstance(log_std, th.Tensor):
                if log_std.dim() == 0:
                    log_std_clamped = log_std.expand(mean_actions.shape[-1:])
                log_std_clamped = log_std_clamped.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
            
            std = log_std_clamped.exp()
            
            # Sample raw actions
            eps = th.randn_like(mean_actions)
            raw_actions = mean_actions + eps * std
            
            # Apply tanh to get final actions
            actions = th.tanh(raw_actions)
            
            # Calculate log probability of raw actions (Gaussian)
            log_prob = -0.5 * (eps**2 + 2 * np.log(2 * np.pi)) - log_std_clamped
            log_prob = log_prob.sum(dim=1, keepdim=True)
            
            # Apply tanh correction: log|d/dx tanh(x)| = log(1 - tanh^2(x))
            log_prob -= th.log(1 - actions**2 + 1e-6).sum(dim=1, keepdim=True)
            
            return actions, log_prob
    
    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        """
        Predict method compatible with SB3 policy interface.
        """
        return self.forward(observation, deterministic=deterministic)
    
    def set_training_mode(self, mode: bool) -> None:
        """
        Set the training mode for the actor network.
        This method is required by SB3.
        """
        self.train(mode)
        if hasattr(self.features_extractor, 'set_training_mode'):
            self.features_extractor.set_training_mode(mode)
    
    def reset_noise(self, n_envs: int = 1) -> None:
        """
        Reset the noise for SDE if used.
        This method is required by SB3.
        """
        if self.use_sde:
            if hasattr(self.action_dist, 'sample_weights'):
                self.action_dist.sample_weights(self.log_std, batch_size=n_envs)
    
    def get_std(self) -> th.Tensor:
        """
        Get the standard deviation for the action distribution.
        """
        if self.use_sde:
            return th.ones_like(self.log_std) if self.log_std is not None else th.ones(self.action_space.shape[0])
        return self.log_std.exp()
    
    def proba_distribution_net(self, latent_dim: int) -> Tuple[nn.Module, nn.Parameter]:
        """
        Create the layers and parameters that represent the distribution.
        This is for compatibility with SB3's distribution system.
        """
        action_dim = self.action_space.shape[0]
        mean_actions_net = nn.Linear(latent_dim, action_dim)
        
        if self.use_sde:
            log_std = None
        elif self.full_std:
            log_std = nn.Parameter(th.ones(action_dim) * self.log_std_init, requires_grad=True)
        else:
            log_std = nn.Parameter(th.tensor(self.log_std_init), requires_grad=True)
        
        return mean_actions_net, log_std
    
    def _get_constructor_parameters(self) -> Dict[str, Any]:
        """
        Get the constructor parameters for saving/loading.
        """
        return dict(
            observation_space=self.observation_space,
            action_space=self.action_space,
            net_arch=self.net_arch,
            features_extractor=self.features_extractor,
            features_dim=self.features_dim,
            activation_fn=self.activation_fn,
            use_sde=self.use_sde,
            log_std_init=self.log_std_init,
            full_std=self.full_std,
            use_expln=self.use_expln,
            clip_mean=self.clip_mean,
            normalize_images=self.normalize_images,
        )


class SacMultiInputActorCriticPolicyTanhActions(SacActorCriticPolicyTanhActions):
    """
    Multi-input version of the SAC policy with tanh actions.
    Used for Dict observation spaces.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        action_space: gym.spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        features_extractor_class: Type[BaseFeaturesExtractor] = CombinedExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = True,
        wandb_id: str = None,
        sr_rivalry: bool = False,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            use_sde,
            log_std_init,
            use_expln,
            clip_mean,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            n_critics,
            share_features_extractor,
        )

#################################################################################################################################################################

############################ TD3 ################################################################################################################################

class Td3ActorCriticPolicyTanhActions(TD3Policy):
    """
    Policy class for TD3 algorithm with tanh actions.
    Adapted from SAC policy but with deterministic actor.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = True,
        wandb_id: str = None,
    ):
        print("DEBUG: Initializing Td3ActorCriticPolicyTanhActions")
        
        # Initialize parent with exact parameters
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            n_critics,
            share_features_extractor,
        )
        print("DEBUG: Parent initialization complete")

    def make_actor(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> nn.Module:
        """
        Create a deterministic TanhActor for TD3.
        """
        print("DEBUG: Creating TD3 TanhActor")
        
        # Get the standard actor kwargs
        actor_kwargs = self._update_features_extractor(
            self.actor_kwargs, features_extractor
        )
        
        print(f"DEBUG: Actor kwargs keys: {list(actor_kwargs.keys())}")
        
        # Create TD3 TanhActor (deterministic)
        td3_actor = TD3TanhActor(**actor_kwargs).to(self.device)
        
        print("DEBUG: TD3 TanhActor created successfully")
        return td3_actor


class TD3TanhActor(nn.Module):
    """
    Deterministic Actor network for TD3 with tanh activation.
    Unlike SAC, this outputs actions directly (no distribution parameters).
    """
    
    def __init__(
        self,
        observation_space,
        action_space,
        net_arch: List[int],
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        activation_fn: Type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
    ):
        super().__init__()
        
        self.observation_space = observation_space
        self.action_space = action_space
        self.net_arch = net_arch
        self.features_dim = features_dim
        self.activation_fn = activation_fn
        self.normalize_images = normalize_images
        
        # Action dimension
        action_dim = action_space.shape[0]
        
        # Features extractor
        self.features_extractor = features_extractor
        
        # Policy network (latent_pi_net)
        if len(net_arch) > 0:
            from stable_baselines3.common.torch_layers import create_mlp
            mlp_layers = create_mlp(features_dim, -1, net_arch, activation_fn)
            self.latent_pi_net = nn.Sequential(*mlp_layers)
            latent_pi_dim = net_arch[-1]
        else:
            self.latent_pi_net = nn.Identity()
            latent_pi_dim = features_dim
        
        # Action output layer (deterministic)
        self.mu = nn.Linear(latent_pi_dim, action_dim)
        
        print(f"TD3 TanhActor initialized with:")
        print(f"  - latent_pi_net: {self.latent_pi_net}")
        print(f"  - mu: {self.mu}")
        print(f"  - action_dim: {action_dim}")
    
    def extract_features(self, obs: th.Tensor, features_extractor: BaseFeaturesExtractor) -> th.Tensor:
        """
        Extract features from observations with type conversion.
        """
        # Convert observations to float32 if they're float64
        if isinstance(obs, dict):
            converted_obs = {}
            for key, value in obs.items():
                if isinstance(value, th.Tensor) and value.dtype == th.float64:
                    converted_obs[key] = value.float()
                else:
                    converted_obs[key] = value
            obs = converted_obs
        elif isinstance(obs, th.Tensor) and obs.dtype == th.float64:
            obs = obs.float()
        
        return features_extractor(obs)
    
    def forward(self, obs: th.Tensor) -> th.Tensor:
        """
        Forward pass to get deterministic actions.
        TD3 uses deterministic policies with action noise added externally.
        
        :param obs: Observation
        :return: Deterministic actions bounded by tanh
        """
        features = self.extract_features(obs, self.features_extractor)
        latent_pi = self.latent_pi_net(features)
        
        # Get raw actions and apply tanh
        raw_actions = self.mu(latent_pi)
        actions = th.tanh(raw_actions)
        
        return actions
    
    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        """
        Predict method compatible with SB3 policy interface.
        Note: deterministic parameter is ignored since TD3 actor is always deterministic.
        """
        return self.forward(observation)
    
    def set_training_mode(self, mode: bool) -> None:
        """
        Set the training mode for the actor network.
        """
        self.train(mode)
        if hasattr(self.features_extractor, 'set_training_mode'):
            self.features_extractor.set_training_mode(mode)
    
    def _get_constructor_parameters(self) -> Dict[str, Any]:
        """
        Get the constructor parameters for saving/loading.
        """
        return dict(
            observation_space=self.observation_space,
            action_space=self.action_space,
            net_arch=self.net_arch,
            features_extractor=self.features_extractor,
            features_dim=self.features_dim,
            activation_fn=self.activation_fn,
            normalize_images=self.normalize_images,
        )


class Td3MultiInputActorCriticPolicyTanhActions(Td3ActorCriticPolicyTanhActions):
    """
    Multi-input version of the TD3 policy with tanh actions.
    Used for Dict observation spaces.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        action_space: gym.spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        features_extractor_class: Type[BaseFeaturesExtractor] = CombinedExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = True,
        wandb_id: str = None,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            n_critics,
            share_features_extractor,
            wandb_id,
        )
