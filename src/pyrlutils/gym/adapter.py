from typing import Any, Optional, Union

import gymnasium as gym
import numpy as np

from ..env import TabularMDP, TransitionOutcome
from ..spaces import BoxSpace, DiscreteSpace, Space


def _convert_gym_space(gym_space: gym.Space) -> Space:
    if isinstance(gym_space, gym.spaces.Discrete):
        return DiscreteSpace(range(int(gym_space.start), int(gym_space.start) + int(gym_space.n)))
    if isinstance(gym_space, gym.spaces.Box):
        return BoxSpace(gym_space.low, gym_space.high, dtype=gym_space.dtype)
    raise TypeError(f"Unsupported Gymnasium space type: {type(gym_space).__name__}.")


class GymnasiumEnvAdapter:
    """Wraps any discrete or continuous Gymnasium environment into the pyrlutils Environment protocol."""

    def __init__(self, env_or_name: Union[str, gym.Env], **make_kwargs: Any):
        if isinstance(env_or_name, str):
            self._gym_env = gym.make(env_or_name, **make_kwargs)
            self._owns_env = True
        else:
            self._gym_env = env_or_name
            self._owns_env = False

        self._state_space = _convert_gym_space(self._gym_env.observation_space)
        self._action_space = _convert_gym_space(self._gym_env.action_space)

    @property
    def gym_env(self) -> gym.Env:
        return self._gym_env

    @property
    def state_space(self) -> Space:
        return self._state_space

    @property
    def action_space(self) -> Space:
        return self._action_space

    def _normalize_obs(self, obs: Any) -> Any:
        if isinstance(self._state_space, BoxSpace):
            arr = np.asarray(obs, dtype=self._state_space.dtype)
            return arr.reshape(self._state_space.shape)
        if isinstance(obs, np.integer):
            return int(obs)
        return obs

    def reset(self, seed: Optional[int] = None) -> Any:
        obs, _ = self._gym_env.reset(seed=seed)
        return self._normalize_obs(obs)

    def step(self, action: Any) -> tuple[Any, float, bool]:
        obs, reward, terminated, truncated, _ = self._gym_env.step(action)
        return self._normalize_obs(obs), float(reward), bool(terminated or truncated)

    def close(self) -> None:
        if self._owns_env:
            self._gym_env.close()


def tabular_mdp_from_gymnasium(env_or_name: Union[str, gym.Env], **make_kwargs: Any) -> TabularMDP:
    """Extract a TabularMDP from a Gymnasium environment that exposes a transition table `unwrapped.P`."""
    owns_env = isinstance(env_or_name, str)
    gym_env = gym.make(env_or_name, **make_kwargs) if owns_env else env_or_name
    try:
        unwrapped = gym_env.unwrapped
        if not hasattr(unwrapped, "P"):
            raise AttributeError(
                f"Gymnasium environment {type(unwrapped).__name__} does not expose a tabular transition table `P`."
            )
        mdp = TabularMDP()
        for state_value, trans_dict in unwrapped.P.items():
            converted = {
                action_value: [
                    TransitionOutcome(
                        next_state=next_state,
                        probability=float(prob),
                        reward=float(reward),
                        terminated=bool(terminated),
                    )
                    for prob, next_state, reward, terminated in outcomes
                ]
                for action_value, outcomes in trans_dict.items()
            }
            mdp.add_state_transitions(state_value, converted)
        return mdp
    finally:
        if owns_env:
            gym_env.close()
