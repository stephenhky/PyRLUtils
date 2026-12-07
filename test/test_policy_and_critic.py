import unittest

import numpy as np
import numpy.testing as npt

from pyrlutils import (
    ActionValueCritic,
    DiscreteSpace,
    EpsilonGreedyPolicy,
    Policy,
    StateValueCritic,
    TabularActionCritic,
    TabularPolicy,
    TabularStateCritic,
    TrainablePolicy,
)


class _DummyExternalPolicy:
    """Mimics an external PyTorch policy wrapper implementing TrainablePolicy."""

    def __init__(self):
        self.update_calls = 0

    def sample(self, state):
        return 0

    def greedy(self, state):
        return 0

    def update(self, states, actions, weights):
        self.update_calls += 1
        return float(np.mean(weights))


class TestPolicyAndCritic(unittest.TestCase):
    def test_tabular_policy_stochastic_and_deterministic(self):
        policy = TabularPolicy(rng=np.random.default_rng(0))
        policy.set_distribution(0, ["left", "right"], probs=[0.5, 0.5])
        policy.set_deterministic(1, "right")
        policy.set_distribution(2, ["left", "right"], probs=[0.4, 0.6])

        assert isinstance(policy, Policy)
        assert policy.is_stochastic
        assert policy.sample(1) == "right"
        assert policy.greedy(2) == "right"
        self.assertAlmostEqual(policy.get_probability(1, "right"), 1.0)
        self.assertAlmostEqual(policy.get_probability(1, "left"), 0.0)
        self.assertAlmostEqual(policy.get_probability(0, "right"), 0.5)
        self.assertAlmostEqual(policy.get_probability(2, "left"), 0.4)
        for _ in range(10):
            assert policy.sample(0) in ("left", "right")
            assert policy.sample(2) in ("left", "right")

        det_policy = TabularPolicy.from_deterministic({0: "left", 1: "right"})
        assert not det_policy.is_stochastic
        assert det_policy == TabularPolicy.from_deterministic({0: "left", 1: "right"})
        assert det_policy != policy

    def test_tabular_critics_and_epsilon_greedy(self):
        state_space = DiscreteSpace(["cat", "dog", "fox"])
        action_space = DiscreteSpace(["north", "east", "south", "west"])
        q_values = np.array(
            [
                [1.2, 3.3, 2.1, -0.2],
                [9.7, 0.4, 2.2, 10.9],
                [0.1, -2.3, -10.9, 0.5],
            ]
        )
        q_critic = TabularActionCritic(state_space, action_space, values=q_values)
        assert isinstance(q_critic, ActionValueCritic)

        policy = EpsilonGreedyPolicy(q_critic, action_space, epsilon=0.0, rng=np.random.default_rng(0))
        assert policy.sample("cat") == "east"
        assert policy.sample("dog") == "west"
        assert policy.sample("fox") == "west"

        greedy_pi = q_critic.greedy_policy()
        assert greedy_pi.greedy("cat") == "east"
        assert greedy_pi.greedy("dog") == "west"

        v_critic = q_critic.state_values()
        assert isinstance(v_critic, StateValueCritic)
        assert isinstance(v_critic, TabularStateCritic)
        npt.assert_allclose(v_critic.values, [3.3, 10.9, 0.5])

        td_err = v_critic.update("cat", target=5.3, alpha=0.5)
        self.assertAlmostEqual(td_err, 2.0)
        self.assertAlmostEqual(v_critic["cat"], 4.3)

    def test_trainable_policy_protocol(self):
        ext = _DummyExternalPolicy()
        assert isinstance(ext, Policy)
        assert isinstance(ext, TrainablePolicy)
        loss = ext.update([0, 1], [0, 0], np.array([1.0, 2.0]))
        self.assertAlmostEqual(loss, 1.5)
        assert ext.update_calls == 1


if __name__ == "__main__":
    unittest.main()
