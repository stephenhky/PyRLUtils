from dataclasses import dataclass, field
from typing import Any, Iterator, Optional, Sequence, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .env import Environment

if TYPE_CHECKING:
    from .policy import Policy


@dataclass(frozen=True)
class Transition:
    """Single environment interaction step (s, a, r, s', terminated)."""

    state: Any
    action: Any
    reward: float
    next_state: Any
    terminated: bool


@dataclass
class Trajectory:
    """Ordered sequence of Transitions collected over an episode or rollout segment."""

    transitions: list[Transition] = field(default_factory=list)

    def append(self, transition: Transition) -> None:
        self.transitions.append(transition)

    def __len__(self) -> int:
        return len(self.transitions)

    def __iter__(self) -> Iterator[Transition]:
        return iter(self.transitions)

    def __getitem__(self, index: Any) -> Any:
        return self.transitions[index]

    @property
    def states(self) -> list[Any]:
        return [t.state for t in self.transitions]

    @property
    def actions(self) -> list[Any]:
        return [t.action for t in self.transitions]

    @property
    def rewards(self) -> NDArray[np.float64]:
        return np.array([t.reward for t in self.transitions], dtype=np.float64)

    @property
    def next_states(self) -> list[Any]:
        return [t.next_state for t in self.transitions]

    @property
    def terminated(self) -> NDArray[np.bool_]:
        return np.array([t.terminated for t in self.transitions], dtype=np.bool_)

    @property
    def total_reward(self) -> float:
        return float(sum(t.reward for t in self.transitions))

    def discounted_returns(self, gamma: float) -> NDArray[np.float64]:
        return compute_discounted_returns([t.reward for t in self.transitions], gamma)


def compute_discounted_returns(rewards: Sequence[float], gamma: float) -> NDArray[np.float64]:
    """Compute discounted returns G_t = sum_{k=t}^{T-1} gamma^{k-t} r_k in O(T)."""
    n = len(rewards)
    returns = np.empty(n, dtype=np.float64)
    running = 0.0
    for t in range(n - 1, -1, -1):
        running = float(rewards[t]) + gamma * running
        returns[t] = running
    return returns


def collect_episode(
    env: Environment,
    policy: "Policy",
    max_steps: Optional[int] = None,
    seed: Optional[int] = None,
    greedy: bool = False,
) -> Trajectory:
    """Roll out a single episode in `env` following `policy`."""
    state = env.reset(seed=seed)
    trajectory = Trajectory()
    steps = 0

    while max_steps is None or steps < max_steps:
        action = policy.greedy(state) if greedy else policy.sample(state)
        next_state, reward, terminated = env.step(action)
        trajectory.append(
            Transition(
                state=state,
                action=action,
                reward=float(reward),
                next_state=next_state,
                terminated=bool(terminated),
            )
        )
        state = next_state
        steps += 1
        if terminated:
            break

    return trajectory


def decay_schedule(
    init_value: float,
    min_value: float,
    decay_ratio: float,
    max_steps: int,
    log_start: int = -2,
    log_base: int = 10,
) -> NDArray[np.float64]:
    """Exponentially decaying schedule from `init_value` down to `min_value`."""
    if max_steps <= 0:
        return np.empty(0, dtype=np.float64)
    if not (0.0 <= decay_ratio <= 1.0):
        raise ValueError("decay_ratio must be between 0.0 and 1.0.")

    decay_steps = int(max_steps * decay_ratio)
    rem_steps = max_steps - decay_steps

    if decay_steps == 0:
        return np.full(max_steps, min_value, dtype=np.float64)
    if decay_steps == 1:
        values = np.array([init_value], dtype=np.float64)
        return np.pad(values, (0, rem_steps), constant_values=min_value)

    values = np.logspace(log_start, 0, decay_steps, base=log_base, endpoint=True)[::-1]
    span = values.max() - values.min()
    if span == 0.0:
        values = np.zeros_like(values)
    else:
        values = (values - values.min()) / span
    values = (init_value - min_value) * values + min_value
    return np.pad(values, (0, rem_steps), mode="edge")
