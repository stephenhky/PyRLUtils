import unittest

import numpy as np

from pyrlutils import TabularActionCritic, TabularPolicy, TabularStateCritic
from pyrlutils.gym import GymnasiumEnvAdapter, tabular_mdp_from_gymnasium
from pyrlutils.td import (
    DoubleQLearner,
    NStepTDLearner,
    QLearner,
    SARSALearner,
    TD0Learner,
)


class _LinearStateCritic:
    """Custom continuous-state StateValueCritic mimicking an external PyTorch critic."""

    def __init__(self, dim: int):
        self.weights = np.zeros(dim, dtype=np.float64)
        self.updates = 0

    def predict(self, state) -> float:
        return float(np.dot(self.weights, np.asarray(state, dtype=np.float64)))

    def update(self, state, target: float, alpha=None) -> float:
        lr = 0.01 if alpha is None else alpha
        x = np.asarray(state, dtype=np.float64)
        td_error = float(target) - float(np.dot(self.weights, x))
        self.weights += lr * td_error * x
        self.updates += 1
        return td_error


class TestTD(unittest.TestCase):
    def setUp(self):
        self.mdp = tabular_mdp_from_gymnasium("FrozenLake-v1")
        self.policy = TabularPolicy.from_deterministic(
            {s: s % 4 for s in self.mdp.state_space.values}
        )

    def test_td0_learn(self):
        learner = TD0Learner(self.mdp, self.policy, rng=np.random.default_rng(0))
        v_critic, v_track = learner.learn(10)

        assert isinstance(v_critic, TabularStateCritic)
        assert v_critic.values.shape == (16,)
        assert v_track is not None
        assert v_track.shape == (10, 16)

    def test_nstep_td_learn(self):
        learner = NStepTDLearner(self.mdp, self.policy, n_steps=3, rng=np.random.default_rng(0))
        v_critic, v_track = learner.learn(10)

        assert isinstance(v_critic, TabularStateCritic)
        assert v_critic.values.shape == (16,)
        assert v_track is not None
        assert v_track.shape == (10, 16)

    def test_sarsa_learn(self):
        learner = SARSALearner(self.mdp, rng=np.random.default_rng(0))
        res = learner.learn(200)

        assert isinstance(res.q_critic, TabularActionCritic)
        assert res.q_critic.values.shape == (16, 4)
        assert res.v_critic is not None and res.v_critic.values.shape == (16,)
        assert res.q_track is not None and res.q_track.shape == (200, 16, 4)
        assert len(res.policy_track) == 200
        assert isinstance(res.policy, TabularPolicy)
        assert res.policy.greedy(0) in self.mdp.action_space

    def test_q_learn(self):
        learner = QLearner(self.mdp, rng=np.random.default_rng(0))
        res = learner.learn(150)

        assert isinstance(res.q_critic, TabularActionCritic)
        assert res.q_critic.values.shape == (16, 4)
        assert res.v_critic is not None and res.v_critic.values.shape == (16,)
        assert res.q_track is not None and res.q_track.shape == (150, 16, 4)
        assert len(res.policy_track) == 150
        assert res.policy.greedy(0) in self.mdp.action_space

    def test_double_q_learn(self):
        learner = DoubleQLearner(self.mdp, rng=np.random.default_rng(0))
        res = learner.learn(150)

        assert isinstance(res.q_critic, TabularActionCritic)
        assert res.q_critic.values.shape == (16, 4)
        assert res.v_critic is not None and res.v_critic.values.shape == (16,)
        assert res.q_track is not None and res.q_track.shape == (150, 16, 4)
        assert len(res.policy_track) == 150
        assert res.policy.greedy(0) in self.mdp.action_space

    def test_pluggable_continuous_critic_on_cartpole(self):
        env = GymnasiumEnvAdapter("CartPole-v1")
        try:
            critic = _LinearStateCritic(dim=4)

            class FixedActionPolicy:
                def sample(self, state):
                    return 1 if state[2] > 0 else 0

                def greedy(self, state):
                    return self.sample(state)

            learner = TD0Learner(
                env,
                FixedActionPolicy(),
                gamma=0.99,
                init_alpha=0.01,
                min_alpha=0.001,
                v_critic=critic,
                max_steps_per_episode=50,
            )
            returned_critic, v_track = learner.learn(5)
            assert returned_critic is critic
            assert v_track is None
            assert critic.updates > 0
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
