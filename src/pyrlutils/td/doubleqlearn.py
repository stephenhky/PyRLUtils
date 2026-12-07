from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from ..critic import ActionValueCritic, TabularActionCritic
from ..env import Environment
from ..policy import EpsilonGreedyPolicy
from .base import BaseControlTDLearner, ControlLearningResult


class _AveragedActionValueCritic:
    """Internal read-only view averaging two ActionValueCritics for Double Q action selection."""

    def __init__(self, q1: ActionValueCritic, q2: ActionValueCritic):
        self.q1 = q1
        self.q2 = q2

    def predict(self, state: Any, action: Optional[Any] = None) -> Any:
        v1 = np.asarray(self.q1.predict(state, action), dtype=np.float64)
        v2 = np.asarray(self.q2.predict(state, action), dtype=np.float64)
        res = 0.5 * (v1 + v2)
        return float(res) if action is not None else res

    def update(self, state: Any, action: Any, target: float, alpha: Optional[float] = None) -> Optional[float]:
        raise NotImplementedError("Update q1 or q2 directly in DoubleQLearner.")


class DoubleQLearner(BaseControlTDLearner):
    """Off-policy Double Q-Learning TD control learner."""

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
        q1_critic: Optional[ActionValueCritic] = None,
        q2_critic: Optional[ActionValueCritic] = None,
        max_steps_per_episode: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(
            env=env,
            gamma=gamma,
            init_alpha=init_alpha,
            min_alpha=min_alpha,
            alpha_decay_ratio=alpha_decay_ratio,
            init_epsilon=init_epsilon,
            min_epsilon=min_epsilon,
            epsilon_decay_ratio=epsilon_decay_ratio,
            q_critic=q1_critic,
            max_steps_per_episode=max_steps_per_episode,
            rng=rng,
        )
        self._initial_q2_critic = q2_critic

    def _run_episode(
        self,
        q_critic: ActionValueCritic,
        behavior_policy: EpsilonGreedyPolicy,
        alpha: float,
        epsilon: float,
    ) -> None:
        assert isinstance(q_critic, _AveragedActionValueCritic)
        q1, q2 = q_critic.q1, q_critic.q2

        state = self.env.reset()
        steps = 0

        while self.max_steps_per_episode is None or steps < self.max_steps_per_episode:
            action = behavior_policy.sample(state, epsilon=epsilon)
            next_state, reward, terminated = self.env.step(action)

            if int(self._rng.integers(0, 2)) == 0:
                primary, secondary = q1, q2
            else:
                primary, secondary = q2, q1

            if terminated:
                bootstrap = 0.0
            else:
                next_q_primary = np.asarray(primary.predict(next_state), dtype=np.float64)
                best_next_action = self._action_space.value_at(int(np.argmax(next_q_primary)))
                bootstrap = self.gamma * float(secondary.predict(next_state, best_next_action))

            td_target = float(reward) + bootstrap
            primary.update(state, action, td_target, alpha=alpha)

            state = next_state
            steps += 1
            if terminated:
                break

    def learn(self, episodes: int, track: bool = True) -> ControlLearningResult:
        q1 = self._make_default_critic()
        q2 = self._initial_q2_critic if self._initial_q2_critic is not None else self._make_default_critic()
        avg_view = _AveragedActionValueCritic(q1, q2)
        behavior_policy = EpsilonGreedyPolicy(avg_view, self._action_space, epsilon=self.init_epsilon, rng=self._rng)

        alphas = self._make_alpha_schedule(episodes)
        epsilons = self._make_epsilon_schedule(episodes)

        is_tabular = isinstance(q1, TabularActionCritic) and isinstance(q2, TabularActionCritic)
        q_track: Optional[NDArray[np.float64]] = (
            np.zeros((episodes, *q1.values.shape), dtype=np.float64) if (track and is_tabular) else None
        )
        policy_track: list[Any] = []

        for ep in range(episodes):
            self._run_episode(avg_view, behavior_policy, float(alphas[ep]), float(epsilons[ep]))
            if track:
                if is_tabular:
                    assert isinstance(q1, TabularActionCritic) and isinstance(q2, TabularActionCritic)
                    avg_values = 0.5 * (q1.values + q2.values)
                    if q_track is not None:
                        q_track[ep] = avg_values
                    avg_critic = TabularActionCritic(q1.state_space, q1.action_space, values=avg_values)
                    policy_track.append(avg_critic.greedy_policy())
                else:
                    policy_track.append(EpsilonGreedyPolicy(avg_view, self._action_space, epsilon=0.0, rng=self._rng))

        if is_tabular:
            assert isinstance(q1, TabularActionCritic) and isinstance(q2, TabularActionCritic)
            final_q: ActionValueCritic = TabularActionCritic(
                q1.state_space, q1.action_space, values=0.5 * (q1.values + q2.values)
            )
            v_critic = final_q.state_values()
            final_policy: Any = final_q.greedy_policy()
        else:
            final_q = avg_view
            v_critic = None
            final_policy = EpsilonGreedyPolicy(avg_view, self._action_space, epsilon=0.0, rng=self._rng)

        return ControlLearningResult(
            q_critic=final_q,
            v_critic=v_critic,
            policy=final_policy,
            q_track=q_track,
            policy_track=policy_track,
        )
