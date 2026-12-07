from dataclasses import dataclass
from typing import Any, Generic, Mapping, Optional, Protocol, Sequence, TypeVar, Union, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from .spaces import DiscreteSpace, DiscreteValue, Space


S = TypeVar("S")
A = TypeVar("A")


@dataclass(frozen=True)
class TransitionOutcome:
    """Single stochastic outcome for a (state, action) pair in a tabular MDP."""

    next_state: DiscreteValue
    probability: float
    reward: float
    terminated: bool = False


@runtime_checkable
class Environment(Protocol[S, A]):
    """Minimal Gymnasium-style environment protocol shared across tabular and continuous RL."""

    @property
    def state_space(self) -> Space:
        ...

    @property
    def action_space(self) -> Space:
        ...

    def reset(self, seed: Optional[int] = None) -> S:
        ...

    def step(self, action: A) -> tuple[S, float, bool]:
        ...


class TabularMDP:
    """Finite discrete Markov Decision Process that acts as both a transition model (for DP)
    and a steppable Environment (for TD and Policy Gradient algorithms).
    """

    def __init__(
        self,
        transitions: Optional[
            Mapping[DiscreteValue, Mapping[DiscreteValue, Sequence[Union[TransitionOutcome, Mapping[str, Any]]]]]
        ] = None,
        initial_state: Optional[DiscreteValue] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        self._transitions: dict[DiscreteValue, dict[DiscreteValue, list[TransitionOutcome]]] = {}
        self._state_list: list[DiscreteValue] = []
        self._state_set: set[DiscreteValue] = set()
        self._action_list: list[DiscreteValue] = []
        self._action_set: set[DiscreteValue] = set()
        self._terminal_states: set[DiscreteValue] = set()

        self._initial_state = initial_state
        self._current_state: Optional[DiscreteValue] = None
        self._rng = rng or np.random.default_rng()

        self._state_space_cache: Optional[DiscreteSpace] = None
        self._action_space_cache: Optional[DiscreteSpace] = None

        if transitions is not None:
            for state, action_map in transitions.items():
                self.add_state_transitions(state, action_map)

    def _register_state(self, state: DiscreteValue) -> None:
        if state not in self._state_set:
            self._state_set.add(state)
            self._state_list.append(state)
            self._state_space_cache = None

    def _register_action(self, action: DiscreteValue) -> None:
        if action not in self._action_set:
            self._action_set.add(action)
            self._action_list.append(action)
            self._action_space_cache = None

    @staticmethod
    def _coerce_outcome(item: Union[TransitionOutcome, Mapping[str, Any]]) -> TransitionOutcome:
        if isinstance(item, TransitionOutcome):
            return item
        if isinstance(item, Mapping):
            next_state = item["next_state"] if "next_state" in item else item["next_state_value"]
            terminated = item["terminated"] if "terminated" in item else item.get("terminal", False)
            return TransitionOutcome(
                next_state=next_state,
                probability=float(item["probability"]),
                reward=float(item["reward"]),
                terminated=bool(terminated),
            )
        raise TypeError("Each transition outcome must be a TransitionOutcome or mapping.")

    def add_state_transitions(
        self,
        state: DiscreteValue,
        action_transitions: Mapping[DiscreteValue, Sequence[Union[TransitionOutcome, Mapping[str, Any]]]],
    ) -> None:
        self._register_state(state)
        state_entry = self._transitions.setdefault(state, {})
        for action, outcomes in action_transitions.items():
            self._register_action(action)
            coerced = [self._coerce_outcome(o) for o in outcomes]
            for outcome in coerced:
                self._register_state(outcome.next_state)
                if outcome.terminated:
                    self._terminal_states.add(outcome.next_state)
            state_entry[action] = coerced

    @property
    def state_space(self) -> DiscreteSpace:
        if self._state_space_cache is None:
            self._state_space_cache = DiscreteSpace(self._state_list)
        return self._state_space_cache

    @property
    def action_space(self) -> DiscreteSpace:
        if self._action_space_cache is None:
            self._action_space_cache = DiscreteSpace(self._action_list)
        return self._action_space_cache

    @property
    def transitions(self) -> dict[DiscreteValue, dict[DiscreteValue, list[TransitionOutcome]]]:
        return self._transitions

    @property
    def current_state(self) -> DiscreteValue:
        if self._current_state is None:
            raise RuntimeError("Environment has not been reset yet. Call reset() first.")
        return self._current_state

    def is_terminal(self, state: DiscreteValue) -> bool:
        return state in self._terminal_states

    def get_probability(
        self,
        state: DiscreteValue,
        action: DiscreteValue,
        next_state: DiscreteValue,
    ) -> float:
        outcomes = self._transitions.get(state, {}).get(action, ())
        return float(sum(o.probability for o in outcomes if o.next_state == next_state))

    def get_expected_reward(
        self,
        state: DiscreteValue,
        action: DiscreteValue,
        next_state: Optional[DiscreteValue] = None,
    ) -> float:
        outcomes = self._transitions.get(state, {}).get(action, ())
        if next_state is None:
            return float(sum(o.probability * o.reward for o in outcomes))
        matching = [o for o in outcomes if o.next_state == next_state]
        total_prob = sum(o.probability for o in matching)
        if total_prob == 0.0:
            return 0.0
        return float(sum(o.probability * o.reward for o in matching) / total_prob)

    def reset(
        self,
        seed: Optional[int] = None,
        state: Optional[DiscreteValue] = None,
    ) -> DiscreteValue:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if state is not None:
            if state not in self._state_set:
                raise ValueError(f"Unknown state {state!r}.")
            self._current_state = state
        elif self._initial_state is not None:
            self._current_state = self._initial_state
        else:
            if not self._state_list:
                raise RuntimeError("Cannot reset an empty TabularMDP.")
            self._current_state = self._state_list[0]
        return self._current_state

    def step(self, action: DiscreteValue) -> tuple[DiscreteValue, float, bool]:
        if self._current_state is None:
            self.reset()
        assert self._current_state is not None
        outcomes = self._transitions.get(self._current_state, {}).get(action)
        if not outcomes:
            raise KeyError(
                f"No transitions defined for state={self._current_state!r}, action={action!r}."
            )
        probs = np.array([o.probability for o in outcomes], dtype=np.float64)
        prob_sum = probs.sum()
        if prob_sum <= 0.0:
            raise ValueError(f"Transition probabilities for ({self._current_state!r}, {action!r}) sum to {prob_sum}.")
        probs /= prob_sum
        idx = int(self._rng.choice(len(outcomes), p=probs))
        chosen = outcomes[idx]
        self._current_state = chosen.next_state
        return chosen.next_state, chosen.reward, chosen.terminated

    def to_arrays(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compile transitions into dense NumPy arrays for vectorized Bellman backups.

        Returns:
            expected_rewards: shape (S, A) where entry (s, a) = sum_k p_k * r_k
            continuation_probs: shape (S, A, S) where entry (s, a, s') = sum_{k: s'_k=s', not term_k} p_k
        """
        n_states = len(self.state_space)
        n_actions = len(self.action_space)
        expected_rewards = np.zeros((n_states, n_actions), dtype=np.float64)
        continuation_probs = np.zeros((n_states, n_actions, n_states), dtype=np.float64)

        for s, action_map in self._transitions.items():
            s_idx = self.state_space.index_of(s)
            for a, outcomes in action_map.items():
                a_idx = self.action_space.index_of(a)
                for outcome in outcomes:
                    expected_rewards[s_idx, a_idx] += outcome.probability * outcome.reward
                    if not outcome.terminated:
                        ns_idx = self.state_space.index_of(outcome.next_state)
                        continuation_probs[s_idx, a_idx, ns_idx] += outcome.probability

        return expected_rewards, continuation_probs
