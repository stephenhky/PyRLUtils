from typing import Optional

import numpy as np
from numpy.typing import NDArray

from ..env import TabularMDP
from ..policy import TabularPolicy
from ..spaces import DiscreteValue


class DynamicProgrammingSolver:
    """Exact tabular Dynamic Programming (Policy Iteration and Value Iteration) over a TabularMDP."""

    def __init__(
        self,
        mdp: TabularMDP,
        gamma: float = 0.99,
        theta: float = 1e-10,
        max_iter: int = 10_000,
        rng: Optional[np.random.Generator] = None,
    ):
        if not (0.0 <= gamma <= 1.0):
            raise ValueError("Discount factor `gamma` must be between 0.0 and 1.0.")
        self.mdp = mdp
        self.gamma = gamma
        self.theta = theta
        self.max_iter = max_iter
        self._rng = rng or np.random.default_rng()

        self._state_space = mdp.state_space
        self._action_space = mdp.action_space
        self._expected_rewards, self._continuation_probs = mdp.to_arrays()

    def _compute_q(self, V: NDArray[np.float64]) -> NDArray[np.float64]:
        """Vectorized Bellman expectation backup: Q(s, a) = E[r + gamma * V(s') * (1 - done)]."""
        return self._expected_rewards + self.gamma * (self._continuation_probs @ V)

    def _evaluate_action_indices(self, action_indices: NDArray[np.int64]) -> NDArray[np.float64]:
        n_states = len(self._state_space)
        state_idx = np.arange(n_states)
        r_pi = self._expected_rewards[state_idx, action_indices]
        p_pi = self._continuation_probs[state_idx, action_indices, :]

        V = np.zeros(n_states, dtype=np.float64)
        for _ in range(self.max_iter):
            new_V = r_pi + self.gamma * (p_pi @ V)
            if float(np.max(np.abs(new_V - V))) < self.theta:
                return new_V
            V = new_V
        return V

    def _action_indices_to_policy(self, action_indices: NDArray[np.int64]) -> TabularPolicy:
        return TabularPolicy.from_deterministic(
            {
                state: self._action_space.value_at(int(a_idx))
                for state, a_idx in zip(self._state_space.values, action_indices)
            }
        )

    def _values_to_dict(self, V: NDArray[np.float64]) -> dict[DiscreteValue, float]:
        return {state: float(val) for state, val in zip(self._state_space.values, V)}

    def policy_evaluation(self, policy: TabularPolicy) -> dict[DiscreteValue, float]:
        """Evaluate an arbitrary (deterministic or stochastic) TabularPolicy."""
        n_states = len(self._state_space)
        n_actions = len(self._action_space)
        pi_matrix = np.zeros((n_states, n_actions), dtype=np.float64)
        for s_idx, state in enumerate(self._state_space.values):
            for a_idx, action in enumerate(self._action_space.values):
                pi_matrix[s_idx, a_idx] = policy.get_probability(state, action)

        V = np.zeros(n_states, dtype=np.float64)
        for _ in range(self.max_iter):
            Q = self._compute_q(V)
            new_V = np.sum(pi_matrix * Q, axis=1)
            if float(np.max(np.abs(new_V - V))) < self.theta:
                V = new_V
                break
            V = new_V
        return self._values_to_dict(V)

    def policy_iteration(self) -> tuple[dict[DiscreteValue, float], TabularPolicy]:
        n_states = len(self._state_space)
        n_actions = len(self._action_space)
        action_indices = self._rng.integers(0, n_actions, size=n_states, dtype=np.int64)
        V = np.zeros(n_states, dtype=np.float64)

        for _ in range(self.max_iter):
            V = self._evaluate_action_indices(action_indices)
            Q = self._compute_q(V)
            new_action_indices = np.argmax(Q, axis=1).astype(np.int64)
            if np.array_equal(new_action_indices, action_indices):
                break
            action_indices = new_action_indices

        return self._values_to_dict(V), self._action_indices_to_policy(action_indices)

    def value_iteration(self) -> tuple[dict[DiscreteValue, float], TabularPolicy]:
        n_states = len(self._state_space)
        V = np.zeros(n_states, dtype=np.float64)
        Q = np.zeros((n_states, len(self._action_space)), dtype=np.float64)

        for _ in range(self.max_iter):
            Q = self._compute_q(V)
            new_V = np.max(Q, axis=1)
            if float(np.max(np.abs(new_V - V))) < self.theta:
                V = new_V
                break
            V = new_V

        best_actions = np.argmax(Q, axis=1).astype(np.int64)
        return self._values_to_dict(V), self._action_indices_to_policy(best_actions)
