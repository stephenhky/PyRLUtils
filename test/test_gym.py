import unittest

import numpy as np

from pyrlutils import BoxSpace, DiscreteSpace, Environment
from pyrlutils.gym import GymnasiumEnvAdapter, tabular_mdp_from_gymnasium


class TestGymAdapter(unittest.TestCase):
    def test_frozenlake_tabular_mdp(self):
        mdp = tabular_mdp_from_gymnasium("FrozenLake-v1")

        assert len(mdp.state_space) == 16
        assert len(mdp.action_space) == 4
        assert mdp.reset() == 0

        next_state, reward, terminated = mdp.step(0)
        assert next_state in {0, 4}

        mdp.reset(state=15)
        next_state, _, _ = mdp.step(2)
        assert next_state == 15

        assert mdp.get_expected_reward(0, 0, 0) == 0.0
        assert mdp.get_expected_reward(14, 3, 15) == 1.0
        assert abs(mdp.get_probability(0, 0, 0) - 2.0 / 3.0) < 1e-4
        assert abs(mdp.get_probability(14, 3, 15) - 1.0 / 3.0) < 1e-4

    def test_cartpole_continuous_adapter(self):
        env = GymnasiumEnvAdapter("CartPole-v1")
        try:
            assert isinstance(env, Environment)
            assert isinstance(env.state_space, BoxSpace)
            assert env.state_space.shape == (4,)
            assert isinstance(env.action_space, DiscreteSpace)
            assert len(env.action_space) == 2

            obs = env.reset(seed=0)
            assert isinstance(obs, np.ndarray)
            assert obs.shape == (4,)
            assert obs in env.state_space

            next_obs, reward, done = env.step(env.action_space.sample(np.random.default_rng(0)))
            assert next_obs.shape == (4,)
            assert isinstance(reward, float)
            assert isinstance(done, bool)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
