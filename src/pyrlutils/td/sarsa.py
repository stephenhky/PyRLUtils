from ..critic import ActionValueCritic
from ..policy import EpsilonGreedyPolicy
from .base import BaseControlTDLearner


class SARSALearner(BaseControlTDLearner):
    """On-policy SARSA TD control learner."""

    def _run_episode(
        self,
        q_critic: ActionValueCritic,
        behavior_policy: EpsilonGreedyPolicy,
        alpha: float,
        epsilon: float,
    ) -> None:
        state = self.env.reset()
        action = behavior_policy.sample(state, epsilon=epsilon)
        steps = 0

        while self.max_steps_per_episode is None or steps < self.max_steps_per_episode:
            next_state, reward, terminated = self.env.step(action)
            next_action = behavior_policy.sample(next_state, epsilon=epsilon)

            bootstrap = 0.0 if terminated else self.gamma * float(q_critic.predict(next_state, next_action))
            td_target = float(reward) + bootstrap
            q_critic.update(state, action, td_target, alpha=alpha)

            state = next_state
            action = next_action
            steps += 1
            if terminated:
                break
