import numpy as np

from ..critic import ActionValueCritic
from ..policy import EpsilonGreedyPolicy
from .base import BaseControlTDLearner


class QLearner(BaseControlTDLearner):
    """Off-policy Q-Learning TD control learner."""

    def _run_episode(
        self,
        q_critic: ActionValueCritic,
        behavior_policy: EpsilonGreedyPolicy,
        alpha: float,
        epsilon: float,
    ) -> None:
        state = self.env.reset()
        steps = 0

        while self.max_steps_per_episode is None or steps < self.max_steps_per_episode:
            action = behavior_policy.sample(state, epsilon=epsilon)
            next_state, reward, terminated = self.env.step(action)

            if terminated:
                bootstrap = 0.0
            else:
                next_q = np.asarray(q_critic.predict(next_state), dtype=np.float64)
                bootstrap = self.gamma * float(np.max(next_q))

            td_target = float(reward) + bootstrap
            q_critic.update(state, action, td_target, alpha=alpha)

            state = next_state
            steps += 1
            if terminated:
                break
