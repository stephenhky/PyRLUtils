from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from ..critic import ActionValueCritic, TabularActionCritic, TabularStateCritic
from ..env import Environment
from ..policy import EpsilonGreedyPolicy, TabularPolicy
from ..spaces import DiscreteSpace
from ..trajectory import decay_schedule


@dataclass
class ControlLearningResult:
    """Standard return bundle for TD control learners (SARSA, Q-Learning, Double Q-Learning)."""

    q_critic: ActionValueCritic
    v_critic: Optional[TabularStateCritic]
    policy: Any
    q_track: Optional[NDArray[np.float64]]
    policy_track: list[Any]


class BaseTDLearner(ABC):
    """Shared base class for Temporal Difference prediction and control learners."""

    def __init__(
        self,
        env: Environment,
        gamma: float = 1.0,
        init_alpha: float = 0.5,
        min_alpha: float = 0.01,
        alpha_decay_ratio: float = 0.3,
        max_steps_per_episode: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        if not (0.0 <= gamma <= 1.0):
            raise ValueError("`gamma` must be between 0.0 and 1.0.")
        if not (0.0 <= alpha_decay_ratio <= 1.0):
            raise ValueError("`alpha_decay_ratio` must be between 0.0 and 1.0.")

        self.env = env
        self.gamma = gamma
        self.init_alpha = init_alpha
        self.min_alpha = min_alpha
        self.alpha_decay_ratio = alpha_decay_ratio
        self.max_steps_per_episode = max_steps_per_episode
        self._rng = rng or np.random.default_rng()

    def _make_alpha_schedule(self, episodes: int) -> NDArray[np.float64]:
        return decay_schedule(self.init_alpha, self.min_alpha, self.alpha_decay_ratio, episodes)

    @abstractmethod
    def learn(self, episodes: int, **kwargs: Any) -> Any:
        raise NotImplementedError


class BaseControlTDLearner(BaseTDLearner):
    """Shared base class for epsilon-greedy TD control learners with pluggable ActionValueCritics."""

    def __init__(
        self,
        env: Environment,
        gamma: float = 1.0,
        init_alpha: float = 0.5,
        min_alpha: float = 0.01,
        alpha_decay_ratio: float = 0.3,
        init_epsilon: float = 1.0,
        min_epsilon: float = 0.1,
        epsilon_decay_ratio: float = 0.9,
        q_critic: Optional[ActionValueCritic] = None,
        max_steps_per_episode: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(
            env=env,
            gamma=gamma,
            init_alpha=init_alpha,
            min_alpha=min_alpha,
            alpha_decay_ratio=alpha_decay_ratio,
            max_steps_per_episode=max_steps_per_episode,
            rng=rng,
        )
        if not (0.0 <= epsilon_decay_ratio <= 1.0):
            raise ValueError("`epsilon_decay_ratio` must be between 0.0 and 1.0.")
        if not isinstance(env.action_space, DiscreteSpace):
            raise TypeError("Control TD learners require an environment with a DiscreteSpace action_space.")

        self.init_epsilon = init_epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay_ratio = epsilon_decay_ratio
        self._action_space: DiscreteSpace = env.action_space
        self._initial_q_critic = q_critic

    def _make_default_critic(self) -> ActionValueCritic:
        if self._initial_q_critic is not None:
            return self._initial_q_critic
        if not isinstance(self.env.state_space, DiscreteSpace):
            raise TypeError(
                "A custom `q_critic` must be provided when `env.state_space` is not a DiscreteSpace."
            )
        return TabularActionCritic(self.env.state_space, self._action_space)

    def _make_epsilon_schedule(self, episodes: int) -> NDArray[np.float64]:
        return decay_schedule(self.init_epsilon, self.min_epsilon, self.epsilon_decay_ratio, episodes)

    @abstractmethod
    def _run_episode(
        self,
        q_critic: ActionValueCritic,
        behavior_policy: EpsilonGreedyPolicy,
        alpha: float,
        epsilon: float,
    ) -> None:
        raise NotImplementedError

    def _snapshot_q(self, q_critic: ActionValueCritic) -> Optional[NDArray[np.float64]]:
        if isinstance(q_critic, TabularActionCritic):
            return q_critic.values.copy()
        return None

    def _extract_policy(self, q_critic: ActionValueCritic) -> Any:
        if isinstance(q_critic, TabularActionCritic):
            return q_critic.greedy_policy()
        return EpsilonGreedyPolicy(q_critic, self._action_space, epsilon=0.0, rng=self._rng)

    def learn(self, episodes: int, track: bool = True) -> ControlLearningResult:
        q_critic = self._make_default_critic()
        behavior_policy = EpsilonGreedyPolicy(q_critic, self._action_space, epsilon=self.init_epsilon, rng=self._rng)

        alphas = self._make_alpha_schedule(episodes)
        epsilons = self._make_epsilon_schedule(episodes)

        is_tabular = isinstance(q_critic, TabularActionCritic)
        q_track: Optional[NDArray[np.float64]] = (
            np.zeros((episodes, *q_critic.values.shape), dtype=np.float64) if (track and is_tabular) else None
        )
        policy_track: list[Any] = []

        for ep in range(episodes):
            self._run_episode(q_critic, behavior_policy, float(alphas[ep]), float(epsilons[ep]))
            if track:
                if q_track is not None:
                    snap = self._snapshot_q(q_critic)
                    if snap is not None:
                        q_track[ep] = snap
                policy_track.append(self._extract_policy(q_critic))

        v_critic = q_critic.state_values() if isinstance(q_critic, TabularActionCritic) else None
        final_policy = self._extract_policy(q_critic)

        return ControlLearningResult(
            q_critic=q_critic,
            v_critic=v_critic,
            policy=final_policy,
            q_track=q_track,
            policy_track=policy_track,
        )
