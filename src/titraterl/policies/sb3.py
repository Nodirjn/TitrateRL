"""Adapter that exposes a trained Stable-Baselines3 model as a :class:`Policy`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from titraterl.policies.base import Policy


class SB3Policy(Policy):
    """A trained PPO or DQN agent.

    Args:
        model: A loaded SB3 model (``PPO`` or ``DQN``).
        policy_id: Identifier, e.g. ``"ppo_r3_shield_s2"``.
        obs_mode: Observation mode the model was trained with.
        shield: Whether the safety shield is applied during evaluation.
        deterministic: Use the greedy action.
    """

    action_mode = "discrete"

    def __init__(
        self,
        model: Any,
        policy_id: str,
        obs_mode: str = "full",
        shield: bool = False,
        deterministic: bool = True,
    ) -> None:
        self.model = model
        self.policy_id = policy_id
        self.obs_mode = obs_mode
        self.shield = shield
        self.deterministic = deterministic

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> int:
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(np.asarray(action).item())

    @classmethod
    def load(cls, path: str | Path, algo: str = "ppo", **kwargs: Any) -> SB3Policy:
        from stable_baselines3 import DQN, PPO

        algo_cls = {"ppo": PPO, "dqn": DQN}[algo.lower()]
        try:
            model = algo_cls.load(str(path), device="cpu")
        except (ImportError, ModuleNotFoundError):
            # The checkpoints were saved with NumPy 2. On platforms limited to NumPy 1.x (e.g. Intel
            # Macs, where the newest PyTorch is 2.2) the pickled spaces and schedules cannot be read,
            # so rebuild them from the environment; the network weights load unchanged.
            from titraterl.envs.titration_env import T2DTitrationEnv

            env = T2DTitrationEnv(obs_mode=kwargs.get("obs_mode", "full"), action_mode=cls.action_mode)
            custom = {
                "observation_space": env.observation_space,
                "action_space": env.action_space,
                "learning_rate": 0.0,
                "lr_schedule": lambda _: 0.0,
                "clip_range": lambda _: 0.0,
                "exploration_schedule": lambda _: 0.0,
                "_last_obs": None,
                "_last_episode_starts": None,
                "ep_info_buffer": None,
                "ep_success_buffer": None,
            }
            model = algo_cls.load(str(path), device="cpu", custom_objects=custom)
        kwargs.setdefault("policy_id", Path(path).stem)
        return cls(model, **kwargs)
