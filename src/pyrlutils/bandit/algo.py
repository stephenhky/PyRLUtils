from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Sequence

import numpy as np
from numpy.typing import NDArray


BanditRewardFunction = Callable[[Any], float]


class BanditAlgorithm(ABC):
    """Base class for multi-armed bandit algorithms accepting any callable reward function."""

    def __init__(
        self,
        action_values: Sequence[Any],
        reward_function: BanditRewardFunction,
        rng: Optional[np.random.Generator] = None,
    ):
        self.action_values = list(action_values)
        if not self.action_values:
            raise ValueError("BanditAlgorithm requires at least one action.")
        self.reward_function = reward_function
        self._rng = rng or np.random.default_rng()

    @abstractmethod
    def step(self) -> float:
        raise NotImplementedError

    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            self.step()

    def reward(self, action_value: Any) -> float:
        return float(self.reward_function(action_value))

    @abstractmethod
    def best_action(self) -> Any:
        raise NotImplementedError


class EpsilonGreedyBandit(BanditAlgorithm):
    """Sample-average epsilon-greedy multi-armed bandit."""

    def __init__(
        self,
        action_values: Sequence[Any],
        reward_function: BanditRewardFunction,
        epsilon: float = 0.05,
        rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(action_values, reward_function, rng=rng)
        self.epsilon = epsilon
        self.q_estimates = np.zeros(len(self.action_values), dtype=np.float64)
        self.action_counts = np.zeros(len(self.action_values), dtype=np.int64)

    def step(self) -> float:
        if float(self._rng.random()) < self.epsilon:
            idx = int(self._rng.integers(0, len(self.action_values)))
        else:
            idx = int(np.argmax(self.q_estimates))
        reward = self.reward(self.action_values[idx])
        self.action_counts[idx] += 1
        self.q_estimates[idx] += (reward - self.q_estimates[idx]) / self.action_counts[idx]
        return reward

    def best_action(self) -> Any:
        return self.action_values[int(np.argmax(self.q_estimates))]


class GradientBandit(BanditAlgorithm):
    """Softmax preference gradient bandit with incremental mean-reward baseline."""

    def __init__(
        self,
        action_values: Sequence[Any],
        reward_function: BanditRewardFunction,
        temperature: float = 1.0,
        alpha: float = 0.1,
        rng: Optional[np.random.Generator] = None,
    ):
        if temperature <= 0.0:
            raise ValueError("`temperature` must be strictly positive.")
        super().__init__(action_values, reward_function, rng=rng)
        self.temperature = temperature
        self.alpha = alpha
        self.preferences = np.zeros(len(self.action_values), dtype=np.float64)
        self._steps = 0
        self._avg_reward = 0.0

    def action_probabilities(self) -> NDArray[np.float64]:
        scaled = self.preferences / self.temperature
        shifted = scaled - np.max(scaled)
        exp_prefs = np.exp(shifted)
        return exp_prefs / np.sum(exp_prefs)

    def best_action(self) -> Any:
        return self.action_values[int(np.argmax(self.preferences))]

    def step(self) -> float:
        probs = self.action_probabilities()
        idx = int(self._rng.choice(len(self.action_values), p=probs))
        reward = self.reward(self.action_values[idx])
        self._steps += 1
        self._avg_reward += (reward - self._avg_reward) / self._steps

        advantage = reward - self._avg_reward
        one_hot = np.zeros_like(probs)
        one_hot[idx] = 1.0
        self.preferences += self.alpha * advantage * (one_hot - probs)
        return reward
