from collections import deque
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from ..critic import StateValueCritic, TabularStateCritic
from ..env import Environment
from ..policy import Policy
from ..spaces import DiscreteSpace
from ..trajectory import Transition
from .base import BaseTDLearner


class TD0Learner(BaseTDLearner):
    """Single-step TD(0) state-value prediction learner with pluggable StateValueCritic."""

    def __init__(
        self,
        env: Environment,
        policy: Policy,
        gamma: float = 1.0,
        init_alpha: float = 0.5,
        min_alpha: float = 0.01,
        alpha_decay_ratio: float = 0.3,
        v_critic: Optional[StateValueCritic] = None,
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
        self.policy = policy
        self._initial_v_critic = v_critic

    def _make_critic(self) -> StateValueCritic:
        if self._initial_v_critic is not None:
            return self._initial_v_critic
        if not isinstance(self.env.state_space, DiscreteSpace):
            raise TypeError(
                "A custom `v_critic` must be provided when `env.state_space` is not a DiscreteSpace."
            )
        return TabularStateCritic(self.env.state_space)

    def learn(
        self,
        episodes: int,
        track: bool = True,
    ) -> tuple[StateValueCritic, Optional[NDArray[np.float64]]]:
        v_critic = self._make_critic()
        alphas = self._make_alpha_schedule(episodes)
        is_tabular = isinstance(v_critic, TabularStateCritic)
        v_track = (
            np.zeros((episodes, len(v_critic.values)), dtype=np.float64) if (track and is_tabular) else None
        )

        for ep in range(episodes):
            state = self.env.reset()
            alpha = float(alphas[ep])
            steps = 0

            while self.max_steps_per_episode is None or steps < self.max_steps_per_episode:
                action = self.policy.sample(state)
                next_state, reward, terminated = self.env.step(action)
                bootstrap = 0.0 if terminated else self.gamma * float(v_critic.predict(next_state))
                td_target = float(reward) + bootstrap
                v_critic.update(state, td_target, alpha=alpha)

                state = next_state
                steps += 1
                if terminated:
                    break

            if v_track is not None and isinstance(v_critic, TabularStateCritic):
                v_track[ep] = v_critic.values

        return v_critic, v_track


class NStepTDLearner(TD0Learner):
    """N-step Temporal Difference state-value prediction learner."""

    def __init__(
        self,
        env: Environment,
        policy: Policy,
        n_steps: int = 3,
        gamma: float = 1.0,
        init_alpha: float = 0.5,
        min_alpha: float = 0.01,
        alpha_decay_ratio: float = 0.3,
        v_critic: Optional[StateValueCritic] = None,
        max_steps_per_episode: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        if n_steps < 1:
            raise ValueError("`n_steps` must be >= 1.")
        super().__init__(
            env=env,
            policy=policy,
            gamma=gamma,
            init_alpha=init_alpha,
            min_alpha=min_alpha,
            alpha_decay_ratio=alpha_decay_ratio,
            v_critic=v_critic,
            max_steps_per_episode=max_steps_per_episode,
            rng=rng,
        )
        self.n_steps = n_steps

    def _update_from_buffer(
        self,
        buffer: deque[Transition],
        v_critic: StateValueCritic,
        discounts: NDArray[np.float64],
        alpha: float,
    ) -> None:
        k = len(buffer)
        rewards = np.array([t.reward for t in buffer], dtype=np.float64)
        last = buffer[-1]
        bootstrap = 0.0 if last.terminated else (self.gamma ** k) * float(v_critic.predict(last.next_state))
        target = float(np.dot(discounts[:k], rewards)) + bootstrap
        v_critic.update(buffer[0].state, target, alpha=alpha)

    def learn(
        self,
        episodes: int,
        track: bool = True,
    ) -> tuple[StateValueCritic, Optional[NDArray[np.float64]]]:
        v_critic = self._make_critic()
        alphas = self._make_alpha_schedule(episodes)
        discounts = self.gamma ** np.arange(self.n_steps, dtype=np.float64)
        is_tabular = isinstance(v_critic, TabularStateCritic)
        v_track = (
            np.zeros((episodes, len(v_critic.values)), dtype=np.float64) if (track and is_tabular) else None
        )

        for ep in range(episodes):
            state = self.env.reset()
            alpha = float(alphas[ep])
            buffer: deque[Transition] = deque()
            steps = 0

            while self.max_steps_per_episode is None or steps < self.max_steps_per_episode:
                action = self.policy.sample(state)
                next_state, reward, terminated = self.env.step(action)
                buffer.append(
                    Transition(
                        state=state,
                        action=action,
                        reward=float(reward),
                        next_state=next_state,
                        terminated=bool(terminated),
                    )
                )
                state = next_state
                steps += 1

                if len(buffer) == self.n_steps:
                    self._update_from_buffer(buffer, v_critic, discounts, alpha)
                    buffer.popleft()

                if terminated:
                    break

            while buffer:
                self._update_from_buffer(buffer, v_critic, discounts, alpha)
                buffer.popleft()

            if v_track is not None and isinstance(v_critic, TabularStateCritic):
                v_track[ep] = v_critic.values

        return v_critic, v_track
