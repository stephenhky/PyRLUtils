import unittest

import numpy as np
import numpy.testing as npt

from pyrlutils import (
    BoxSpace,
    DiscreteSpace,
    Environment,
    TabularMDP,
    TabularPolicy,
    TransitionOutcome,
    collect_episode,
    compute_discounted_returns,
    decay_schedule,
)


class _ContinuousLineEnv:
    """Minimal custom continuous-state Environment to verify BoxSpace + Environment protocol."""

    def __init__(self):
        self._state_space = BoxSpace(-1.5, 1.5)
        self._action_space = DiscreteSpace(["decrease", "increase"])
        self._state = np.array([0.0], dtype=np.float64)

    @property
    def state_space(self):
        return self._state_space

    @property
    def action_space(self):
        return self._action_space

    def reset(self, seed=None):
        self._state = np.array([0.0], dtype=np.float64)
        return self._state.copy()

    def step(self, action):
        delta = 0.5 if action == "increase" else -0.5
        self._state = self._state_space.clip(self._state + delta)
        terminated = bool(self._state[0] >= 1.5)
        reward = 1.0 if terminated else 0.0
        return self._state.copy(), reward, terminated


class TestEnvAndTrajectory(unittest.TestCase):
    def test_slippery_walk_tabular_mdp(self):
        mdp = TabularMDP(rng=np.random.default_rng(0))
        mdp.add_state_transitions(
            0,
            {
                "left": [TransitionOutcome(0, 1.0, 0.0, True)],
                "right": [TransitionOutcome(0, 1.0, 0.0, True)],
            },
        )
        mdp.add_state_transitions(
            1,
            {
                "left": [TransitionOutcome(0, 0.8, 0.0, True), TransitionOutcome(2, 0.2, 1.0, True)],
                "right": [TransitionOutcome(2, 0.8, 1.0, True), TransitionOutcome(0, 0.2, 0.0, True)],
            },
        )
        mdp.add_state_transitions(
            2,
            {
                "left": [TransitionOutcome(2, 1.0, 1.0, True)],
                "right": [TransitionOutcome(2, 1.0, 1.0, True)],
            },
        )

        assert isinstance(mdp, Environment)
        assert len(mdp.state_space) == 3
        assert len(mdp.action_space) == 2

        state = mdp.reset(state=0)
        assert state == 0
        ns, r, done = mdp.step("left")
        assert (ns, r, done) == (0, 0.0, True)

        mdp.reset(state=1)
        assert not mdp.is_terminal(1)
        ns, r, done = mdp.step("right")
        assert ns in (0, 2)
        assert done
        assert r == (1.0 if ns == 2 else 0.0)

        assert mdp.get_expected_reward(1, "left", 0) == 0.0
        assert mdp.get_expected_reward(1, "left", 2) == 1.0
        assert mdp.get_probability(1, "right", 2) == 0.8

    def test_continuous_env_and_trajectory(self):
        env = _ContinuousLineEnv()
        assert isinstance(env, Environment)

        class AlwaysIncreasePolicy:
            def sample(self, state):
                return "increase"

            def greedy(self, state):
                return "increase"

        traj = collect_episode(env, AlwaysIncreasePolicy(), max_steps=10)
        assert len(traj) == 3
        assert traj.total_reward == 1.0
        npt.assert_allclose(np.stack(traj.states), np.array([[0.0], [0.5], [1.0]]))
        npt.assert_allclose(np.stack(traj.next_states), np.array([[0.5], [1.0], [1.5]]))
        npt.assert_allclose(traj.discounted_returns(gamma=0.5), np.array([0.25, 0.5, 1.0]))

    def test_compute_discounted_returns_and_decay_schedule(self):
        npt.assert_allclose(compute_discounted_returns([1.0, 2.0, 4.0], gamma=0.5), [3.0, 4.0, 4.0])

        alphas = decay_schedule(1.0, 0.2, 0.8, 100)
        self.assertAlmostEqual(alphas[0], 1.0)
        self.assertAlmostEqual(alphas[80], 0.2)
        npt.assert_almost_equal(alphas[80:], np.repeat(0.2, 20))

        # Edge case: decay_steps == 1 should not produce NaN or warnings
        short = decay_schedule(0.5, 0.01, 0.3, 5)
        assert len(short) == 5
        assert not np.any(np.isnan(short))


if __name__ == "__main__":
    unittest.main()
