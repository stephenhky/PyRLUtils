from typing import Any, Optional, Protocol, Sequence, TypeVar, Union, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from .policy import TabularPolicy
from .spaces import DiscreteSpace, DiscreteValue


S = TypeVar("S")
A = TypeVar("A")


@runtime_checkable
class StateValueCritic(Protocol[S]):
    """Protocol for state-value functions V(s) (tabular or external neural critics like PyTorch)."""

    def predict(self, state: S) -> float:
        ...

    def update(self, state: S, target: float, alpha: Optional[float] = None) -> Optional[float]:
        ...


@runtime_checkable
class ActionValueCritic(Protocol[S, A]):
    """Protocol for action-value functions Q(s, a) (tabular or external neural critics like PyTorch)."""

    def predict(self, state: S, action: Optional[A] = None) -> Union[float, NDArray[np.float64]]:
        ...

    def update(
        self,
        state: S,
        action: A,
        target: float,
        alpha: Optional[float] = None,
    ) -> Optional[float]:
        ...


class TabularStateCritic:
    """Fast NumPy-backed tabular state-value critic V(s) indexed by a DiscreteSpace."""

    def __init__(
        self,
        state_space: DiscreteSpace,
        initial_value: float = 0.0,
        values: Optional[NDArray[np.float64]] = None,
    ):
        self.state_space = state_space
        if values is not None:
            arr = np.asarray(values, dtype=np.float64)
            if arr.shape != (len(state_space),):
                raise ValueError(f"Expected values of shape {(len(state_space),)}, got {arr.shape}.")
            self.values = arr.copy()
        else:
            self.values = np.full(len(state_space), initial_value, dtype=np.float64)

    def __getitem__(self, state: DiscreteValue) -> float:
        return float(self.values[self.state_space.index_of(state)])

    def __setitem__(self, state: DiscreteValue, value: float) -> None:
        self.values[self.state_space.index_of(state)] = float(value)

    def predict(self, state: DiscreteValue) -> float:
        return float(self.values[self.state_space.index_of(state)])

    def predict_batch(self, states: Sequence[DiscreteValue]) -> NDArray[np.float64]:
        indices = [self.state_space.index_of(s) for s in states]
        return self.values[indices]

    def update(
        self,
        state: DiscreteValue,
        target: float,
        alpha: Optional[float] = None,
    ) -> float:
        lr = 0.1 if alpha is None else alpha
        idx = self.state_space.index_of(state)
        td_error = float(target) - float(self.values[idx])
        self.values[idx] += lr * td_error
        return td_error

    def to_dict(self) -> dict[DiscreteValue, float]:
        return {state: float(val) for state, val in zip(self.state_space.values, self.values)}

    def copy(self) -> "TabularStateCritic":
        return TabularStateCritic(self.state_space, values=self.values)


class TabularActionCritic:
    """Fast NumPy-backed tabular action-value critic Q(s, a) indexed by DiscreteSpaces."""

    def __init__(
        self,
        state_space: DiscreteSpace,
        action_space: DiscreteSpace,
        initial_value: float = 0.0,
        values: Optional[NDArray[np.float64]] = None,
    ):
        self.state_space = state_space
        self.action_space = action_space
        expected_shape = (len(state_space), len(action_space))
        if values is not None:
            arr = np.asarray(values, dtype=np.float64)
            if arr.shape != expected_shape:
                raise ValueError(f"Expected values of shape {expected_shape}, got {arr.shape}.")
            self.values = arr.copy()
        else:
            self.values = np.full(expected_shape, initial_value, dtype=np.float64)

    def __getitem__(self, key: tuple[DiscreteValue, DiscreteValue]) -> float:
        state, action = key
        return float(self.values[self.state_space.index_of(state), self.action_space.index_of(action)])

    def __setitem__(self, key: tuple[DiscreteValue, DiscreteValue], value: float) -> None:
        state, action = key
        self.values[self.state_space.index_of(state), self.action_space.index_of(action)] = float(value)

    def predict(
        self,
        state: DiscreteValue,
        action: Optional[DiscreteValue] = None,
    ) -> Union[float, NDArray[np.float64]]:
        s_idx = self.state_space.index_of(state)
        if action is None:
            return self.values[s_idx]
        a_idx = self.action_space.index_of(action)
        return float(self.values[s_idx, a_idx])

    def max_value(self, state: DiscreteValue) -> float:
        s_idx = self.state_space.index_of(state)
        return float(np.max(self.values[s_idx]))

    def best_action(self, state: DiscreteValue) -> DiscreteValue:
        s_idx = self.state_space.index_of(state)
        best_a_idx = int(np.argmax(self.values[s_idx]))
        return self.action_space.value_at(best_a_idx)

    def update(
        self,
        state: DiscreteValue,
        action: DiscreteValue,
        target: float,
        alpha: Optional[float] = None,
    ) -> float:
        lr = 0.1 if alpha is None else alpha
        s_idx = self.state_space.index_of(state)
        a_idx = self.action_space.index_of(action)
        td_error = float(target) - float(self.values[s_idx, a_idx])
        self.values[s_idx, a_idx] += lr * td_error
        return td_error

    def greedy_policy(self) -> TabularPolicy:
        best_indices = np.argmax(self.values, axis=1)
        return TabularPolicy.from_deterministic(
            {
                state: self.action_space.value_at(int(a_idx))
                for state, a_idx in zip(self.state_space.values, best_indices)
            }
        )

    def state_values(self) -> TabularStateCritic:
        return TabularStateCritic(self.state_space, values=np.max(self.values, axis=1))

    def copy(self) -> "TabularActionCritic":
        return TabularActionCritic(self.state_space, self.action_space, values=self.values)
