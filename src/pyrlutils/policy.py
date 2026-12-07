from typing import Any, Mapping, Optional, Protocol, Sequence, TypeVar, Union, runtime_checkable, TYPE_CHECKING
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .spaces import DiscreteSpace, DiscreteValue

if TYPE_CHECKING:
    from .critic import ActionValueCritic


S = TypeVar("S")
A = TypeVar("A")


@runtime_checkable
class Policy(Protocol[S, A]):
    """Inference-only policy protocol mapping states to action values."""

    def sample(self, state: S) -> A:
        ...

    def greedy(self, state: S) -> A:
        ...


@runtime_checkable
class TrainablePolicy(Policy[S, A], Protocol[S, A]):
    """Policy protocol supporting gradient/score-function updates (e.g. REINFORCE, Actor-Critic).

    External frameworks (such as PyTorch) can implement `sample`, `greedy`, and `update`
    without requiring `pyrlutils` to depend on that framework.
    """

    def update(
        self,
        states: Sequence[S],
        actions: Sequence[A],
        weights: NDArray[np.float64],
    ) -> Optional[float]:
        ...


class TabularPolicy:
    """Discrete policy supporting both deterministic and stochastic action distributions.

    Decoupled from environment transition closures: maps state values directly to action values.
    """

    def __init__(
        self,
        distributions: Optional[Mapping[DiscreteValue, Mapping[DiscreteValue, float]]] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        self._distributions: dict[DiscreteValue, dict[DiscreteValue, float]] = {}
        self._rng = rng or np.random.default_rng()
        if distributions is not None:
            for state, action_probs in distributions.items():
                actions = list(action_probs.keys())
                probs = list(action_probs.values())
                self.set_distribution(state, actions, probs)

    @classmethod
    def from_deterministic(
        cls,
        state_to_action: Mapping[DiscreteValue, DiscreteValue],
        rng: Optional[np.random.Generator] = None,
    ) -> "TabularPolicy":
        policy = cls(rng=rng)
        for state, action in state_to_action.items():
            policy.set_deterministic(state, action)
        return policy

    @classmethod
    def uniform(
        cls,
        state_space: DiscreteSpace,
        action_space: DiscreteSpace,
        rng: Optional[np.random.Generator] = None,
    ) -> "TabularPolicy":
        policy = cls(rng=rng)
        actions = list(action_space.values)
        for state in state_space.values:
            policy.set_distribution(state, actions)
        return policy

    def set_deterministic(self, state: DiscreteValue, action: DiscreteValue, warn_overwrite: bool = False) -> None:
        if warn_overwrite and state in self._distributions:
            warn(f"State value {state!r} exists in policy; it will be replaced.")
        self._distributions[state] = {action: 1.0}

    def set_distribution(
        self,
        state: DiscreteValue,
        actions: Sequence[DiscreteValue],
        probs: Optional[ArrayLike] = None,
        warn_overwrite: bool = False,
    ) -> None:
        if len(actions) == 0:
            raise ValueError("At least one action must be provided.")
        if probs is None:
            prob_arr = np.full(len(actions), 1.0 / len(actions), dtype=np.float64)
        else:
            prob_arr = np.asarray(probs, dtype=np.float64)
            if prob_arr.ndim != 1 or len(prob_arr) != len(actions):
                raise ValueError("`probs` must be a 1D sequence matching the length of `actions`.")
            if np.any(prob_arr < 0.0):
                raise ValueError("Action probabilities must be non-negative.")
            total = float(prob_arr.sum())
            if total <= 0.0:
                raise ValueError("Action probabilities must sum to a positive number.")
            prob_arr = prob_arr / total

        if warn_overwrite and state in self._distributions:
            warn(f"State value {state!r} exists in policy; it will be replaced.")
        self._distributions[state] = {action: float(p) for action, p in zip(actions, prob_arr)}

    @property
    def is_stochastic(self) -> bool:
        return any(sum(1 for p in dist.values() if p > 0.0) > 1 for dist in self._distributions.values())

    @property
    def distributions(self) -> dict[DiscreteValue, dict[DiscreteValue, float]]:
        return self._distributions

    def get_probability(self, state: DiscreteValue, action: DiscreteValue) -> float:
        return self._distributions.get(state, {}).get(action, 0.0)

    def sample(self, state: DiscreteValue) -> DiscreteValue:
        dist = self._distributions[state]
        actions = list(dist.keys())
        if len(actions) == 1:
            return actions[0]
        probs = np.array(list(dist.values()), dtype=np.float64)
        probs /= probs.sum()
        idx = int(self._rng.choice(len(actions), p=probs))
        return actions[idx]

    def greedy(self, state: DiscreteValue) -> DiscreteValue:
        dist = self._distributions[state]
        return max(dist.items(), key=lambda kv: kv[1])[0]

    def __call__(self, state: DiscreteValue) -> DiscreteValue:
        return self.sample(state)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TabularPolicy):
            return False
        if set(self._distributions.keys()) != set(other._distributions.keys()):
            return False
        for state, dist in self._distributions.items():
            other_dist = other._distributions[state]
            all_actions = set(dist.keys()) | set(other_dist.keys())
            for action in all_actions:
                if not np.isclose(dist.get(action, 0.0), other_dist.get(action, 0.0)):
                    return False
        return True


class EpsilonGreedyPolicy:
    """Epsilon-greedy behavior policy backed by any ActionValueCritic."""

    def __init__(
        self,
        q_critic: "ActionValueCritic",
        action_space: DiscreteSpace,
        epsilon: float = 0.1,
        rng: Optional[np.random.Generator] = None,
    ):
        self.q_critic = q_critic
        self.action_space = action_space
        self.epsilon = epsilon
        self._rng = rng or np.random.default_rng()

    def greedy(self, state: Any) -> DiscreteValue:
        q_values = np.asarray(self.q_critic.predict(state), dtype=np.float64)
        best_idx = int(np.argmax(q_values))
        return self.action_space.value_at(best_idx)

    def sample(self, state: Any, epsilon: Optional[float] = None) -> DiscreteValue:
        eps = self.epsilon if epsilon is None else epsilon
        if float(self._rng.random()) <= eps:
            return self.action_space.sample(self._rng)
        return self.greedy(state)

    def __call__(self, state: Any) -> DiscreteValue:
        return self.sample(state)
