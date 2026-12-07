from enum import Enum
import unittest

import numpy as np

from pyrlutils.bandit import EpsilonGreedyBandit, GradientBandit


class BanditWalk(Enum):
    LEFT = 0
    RIGHT = 1


def bandit_walk_reward(action_value: BanditWalk) -> float:
    return 0.0 if action_value == BanditWalk.LEFT else 1.0


def make_slippery_walk_reward(seed: int = 0):
    rng = np.random.default_rng(seed)

    def _reward(action_value: BanditWalk) -> float:
        r = float(rng.random())
        if action_value == BanditWalk.LEFT:
            return 0.0 if r <= 0.8 else 1.0
        return 0.0 if r <= 0.2 else 1.0

    return _reward


class TestBandits(unittest.TestCase):
    def test_epsilon_greedy_bandit_deterministic(self):
        bandit = EpsilonGreedyBandit(list(BanditWalk), bandit_walk_reward, rng=np.random.default_rng(0))
        assert bandit.q_estimates.shape == (2,)
        bandit.run(100)
        assert bandit.best_action() == BanditWalk.RIGHT

    def test_epsilon_greedy_bandit_slippery(self):
        bandit = EpsilonGreedyBandit(
            list(BanditWalk), make_slippery_walk_reward(1), rng=np.random.default_rng(1)
        )
        bandit.run(100)
        assert bandit.best_action() == BanditWalk.RIGHT

    def test_gradient_bandit_deterministic(self):
        bandit = GradientBandit(list(BanditWalk), bandit_walk_reward, rng=np.random.default_rng(0))
        probs = bandit.action_probabilities()
        self.assertAlmostEqual(probs[0], 0.5)
        self.assertAlmostEqual(probs[1], 0.5)
        bandit.run(100)
        assert bandit.best_action() == BanditWalk.RIGHT

    def test_gradient_bandit_slippery(self):
        bandit = GradientBandit(
            list(BanditWalk), make_slippery_walk_reward(2), rng=np.random.default_rng(2)
        )
        probs = bandit.action_probabilities()
        self.assertAlmostEqual(probs[0], 0.5)
        self.assertAlmostEqual(probs[1], 0.5)
        bandit.run(100)
        assert bandit.best_action() == BanditWalk.RIGHT


if __name__ == "__main__":
    unittest.main()
