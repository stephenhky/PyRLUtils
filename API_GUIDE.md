# PyRLUtils API Guide

`pyrlutils` provides lightweight, NumPy-based building blocks for tabular and continuous reinforcement learning: immutable spaces, a Gymnasium-compatible `Environment` protocol, framework-agnostic `Policy` and `Critic` protocols (ready for external PyTorch models), trajectory helpers, Dynamic Programming, Temporal Difference learning, and Multi-Armed Bandits.

---

## 1. Top-Level Imports

Core primitives are re-exported from `pyrlutils`, while algorithm families live in focused subpackages:

```python
import pyrlutils as rl

# Algorithm subpackages
from pyrlutils.dp import DynamicProgrammingSolver
from pyrlutils.td import (
    TD0Learner,
    NStepTDLearner,
    SARSALearner,
    QLearner,
    DoubleQLearner,
    ControlLearningResult,
)
from pyrlutils.bandit import EpsilonGreedyBandit, GradientBandit
from pyrlutils.gym import GymnasiumEnvAdapter, tabular_mdp_from_gymnasium
```

---

## 2. Spaces (`pyrlutils.spaces`)

Spaces describe valid state and action sets independently of any mutable environment state.

### `DiscreteSpace`
Maps any sequence of unique hashable labels (`int`, `str`, `tuple[int, ...]`, `Enum`) to integer indices `0..N-1`:

```python
from pyrlutils import DiscreteSpace

actions = DiscreteSpace(["up", "down", "left", "right"])
len(actions)            # 4
"up" in actions         # True
actions.index_of("left")# 2
actions.value_at(0)     # "up"
actions.sample()        # random action (accepts optional rng: np.random.Generator)
```

### `Grid2DSpace`
A `DiscreteSpace` subclass that encodes/decodes 2D integer Cartesian coordinates `(x, y)` into flat integer IDs:

```python
from pyrlutils import Grid2DSpace

grid = Grid2DSpace(x_low=0, x_high=5, y_low=0, y_high=4)
code = grid.encode([2, 3])   # int
x, y = grid.decode(code)     # (2, 3)
```

### `BoxSpace`
Continuous bounded or unbounded space of any array shape (1D scalar/vector, N-D vector, or tensor shapes like `(C, H, W)`):

```python
import numpy as np
from pyrlutils import BoxSpace

# 1D continuous space -> normalized to shape (1,)
line = BoxSpace(-1.5, 1.5)
line.contains(0.5)              # True
line.clip(3.0)                  # array([1.5])
line.sample()                   # array([...]) of shape (1,)

# N-D continuous vector space
vec = BoxSpace([-1.0, -2.0], [1.0, 2.0])
vec.shape                       # (2,)

# Multi-dimensional tensor space (e.g., images)
img = BoxSpace(np.zeros((3, 64, 64), dtype=np.float32), np.ones((3, 64, 64), dtype=np.float32), dtype=np.float32)
```

---

## 3. Environments & MDPs (`pyrlutils.env`, `pyrlutils.gym`)

### `Environment` Protocol
Any object implementing the following interface works with `collect_episode` and all `td` learners:

```python
class Environment(Protocol[S, A]):
    @property
    def state_space(self) -> Space: ...
    @property
    def action_space(self) -> Space: ...
    def reset(self, seed: Optional[int] = None) -> S: ...
    def step(self, action: A) -> tuple[S, float, bool]: ...
```

### `TabularMDP`
Defines a finite discrete MDP that serves both as a transition model (for Dynamic Programming) and as a steppable `Environment` (for TD and Policy Gradient):

```python
from pyrlutils import TabularMDP, TransitionOutcome

mdp = TabularMDP(initial_state=1)
mdp.add_state_transitions(
    0,
    {
        "left": [TransitionOutcome(next_state=0, probability=1.0, reward=0.0, terminated=True)],
        "right": [TransitionOutcome(next_state=0, probability=1.0, reward=0.0, terminated=True)],
    },
)
mdp.add_state_transitions(
    1,
    {
        "left": [
            TransitionOutcome(0, 0.8, 0.0, True),
            TransitionOutcome(2, 0.2, 1.0, True),
        ],
        "right": [
            TransitionOutcome(2, 0.8, 1.0, True),
            TransitionOutcome(0, 0.2, 0.0, True),
        ],
    },
)
mdp.add_state_transitions(
    2,
    {
        "left": [TransitionOutcome(2, 1.0, 1.0, True)],
        "right": [TransitionOutcome(2, 1.0, 1.0, True)],
    },
)

state = mdp.reset()
next_state, reward, terminated = mdp.step("right")
```

### Gymnasium Integration (`pyrlutils.gym`)
- **`tabular_mdp_from_gymnasium(env_or_name)`**: extracts a `TabularMDP` from discrete Gymnasium environments that expose `unwrapped.P` (e.g., `"FrozenLake-v1"`, `"Taxi-v3"`).
- **`GymnasiumEnvAdapter(env_or_name)`**: wraps any discrete or continuous Gymnasium environment (e.g., `"CartPole-v1"`) into the `Environment` protocol, merging `terminated or truncated` into `done`.

```python
from pyrlutils.gym import GymnasiumEnvAdapter, tabular_mdp_from_gymnasium

frozen_lake = tabular_mdp_from_gymnasium("FrozenLake-v1")
cartpole = GymnasiumEnvAdapter("CartPole-v1")
obs = cartpole.reset(seed=0)
next_obs, reward, done = cartpole.step(1)
cartpole.close()
```

---

## 4. Policies (`pyrlutils.policy`)

Policies map states directly to action values—without owning environment transition closures.

### Protocols
- **`Policy[S, A]`**: `sample(state) -> A`, `greedy(state) -> A`.
- **`TrainablePolicy[S, A]`**: extends `Policy` with `update(states, actions, weights) -> Optional[float]` for policy-gradient methods (e.g., REINFORCE, Actor-Critic).

### Built-in Policies
- **`TabularPolicy`**: handles both deterministic and stochastic discrete policies.
  ```python
  from pyrlutils import TabularPolicy

  pi = TabularPolicy()
  pi.set_deterministic(state=0, action="right")
  pi.set_distribution(state=1, actions=["left", "right"], probs=[0.3, 0.7])

  pi.sample(1)                 # samples according to [0.3, 0.7]
  pi.greedy(1)                 # "right"
  pi.get_probability(1, "left")# 0.3

  # Convenience constructors
  det_pi = TabularPolicy.from_deterministic({0: "right", 1: "left"})
  uni_pi = TabularPolicy.uniform(mdp.state_space, mdp.action_space)
  ```
- **`EpsilonGreedyPolicy(q_critic, action_space, epsilon=0.1)`**: selects `action_space.sample()` with probability `epsilon`, otherwise `argmax` over `q_critic.predict(state)`.

---

## 5. Value Critics (`pyrlutils.critic`)

Critics decouple value estimation from learning algorithms so tabular arrays and external neural networks share the same interface.

### Protocols
- **`StateValueCritic[S]`**: `predict(state) -> float` and `update(state, target, alpha=None) -> Optional[float]`.
- **`ActionValueCritic[S, A]`**: `predict(state, action=None) -> float | NDArray` and `update(state, action, target, alpha=None) -> Optional[float]`.

### Built-in Tabular Critics
- **`TabularStateCritic(state_space, initial_value=0.0)`**: `np.ndarray`-backed $V(s)$. Supports `v[state]`, `v.predict(state)`, `v.update(state, target, alpha)`, and `v.to_dict()`.
- **`TabularActionCritic(state_space, action_space, initial_value=0.0)`**: `np.ndarray`-backed $Q(s, a)$. Supports `q[state, action]`, `q.predict(state, action=None)`, `q.update(state, action, target, alpha)`, `q.greedy_policy()`, and `q.state_values()`.

---

## 6. Trajectories & Schedules (`pyrlutils.trajectory`)

Shared utilities for rollouts, discounted returns, and learning-rate / exploration schedules:

```python
from pyrlutils import collect_episode, compute_discounted_returns, decay_schedule

traj = collect_episode(mdp, policy, max_steps=100, greedy=False)
traj.states
traj.actions
traj.rewards
traj.total_reward
returns = traj.discounted_returns(gamma=0.99)

# Standalone helpers
g = compute_discounted_returns([1.0, 0.0, 2.0], gamma=0.9)
alphas = decay_schedule(init_value=0.5, min_value=0.01, decay_ratio=0.3, max_steps=500)
```

---

## 7. Dynamic Programming (`pyrlutils.dp`)

`DynamicProgrammingSolver` performs vectorized Policy Evaluation, Policy Iteration, and Value Iteration over a `TabularMDP`:

```python
from pyrlutils.dp import DynamicProgrammingSolver

solver = DynamicProgrammingSolver(mdp, gamma=0.85, theta=1e-10)
values_dict, optimal_policy = solver.policy_iteration()
values_dict, optimal_policy = solver.value_iteration()
eval_dict = solver.policy_evaluation(optimal_policy)
```

---

## 8. Temporal Difference Learning (`pyrlutils.td`)

All TD learners operate on any `Environment` and accept optional custom `StateValueCritic` / `ActionValueCritic` instances (defaulting to tabular critics when `env.state_space` is a `DiscreteSpace`).

### Prediction (`TD0Learner`, `NStepTDLearner`)
```python
from pyrlutils.td import TD0Learner, NStepTDLearner

td0 = TD0Learner(mdp, policy, gamma=0.99, init_alpha=0.5, min_alpha=0.01, alpha_decay_ratio=0.3)
v_critic, v_track = td0.learn(episodes=500)

nstep = NStepTDLearner(mdp, policy, n_steps=3, gamma=0.99)
v_critic, v_track = nstep.learn(episodes=500)
```

### Control (`SARSALearner`, `QLearner`, `DoubleQLearner`)
All control learners return a `ControlLearningResult(q_critic, v_critic, policy, q_track, policy_track)`:

```python
from pyrlutils.td import SARSALearner, QLearner, DoubleQLearner

res = QLearner(mdp, gamma=0.99, init_epsilon=1.0, min_epsilon=0.05).learn(episodes=1000)
res.policy          # TabularPolicy (or greedy EpsilonGreedyPolicy for custom critics)
res.q_critic        # ActionValueCritic
res.v_critic        # TabularStateCritic (when tabular)
res.q_track         # NDArray of shape (episodes, S, A) when track=True and tabular
res.policy_track    # list of policies per episode when track=True
```

---

## 9. Multi-Armed Bandits (`pyrlutils.bandit`)

Bandit algorithms take a sequence of actions and any callable `reward_function(action) -> float`:

```python
from pyrlutils.bandit import EpsilonGreedyBandit, GradientBandit

def reward_fn(action):
    return 1.0 if action == "right" else 0.0

bandit = EpsilonGreedyBandit(["left", "right"], reward_fn, epsilon=0.05)
bandit.run(200)
bandit.best_action()        # "right"

grad_bandit = GradientBandit(["left", "right"], reward_fn, temperature=1.0, alpha=0.1)
grad_bandit.run(200)
grad_bandit.action_probabilities()
```

---

## 10. Plugging in External PyTorch Models

`pyrlutils` has **no PyTorch dependency**. To use a PyTorch neural network as a policy or critic, wrap your `torch.nn.Module` + `torch.optim.Optimizer` in a small adapter matching `TrainablePolicy` or `StateValueCritic` / `ActionValueCritic`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class TorchPolicyAdapter:
    """Implements TrainablePolicy for a discrete-action PyTorch actor network."""

    def __init__(self, net: nn.Module, lr: float = 1e-3):
        self.net = net
        self.optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    @torch.no_grad()
    def sample(self, state) -> int:
        logits = self.net(torch.as_tensor(state, dtype=torch.float32))
        return int(Categorical(logits=logits).sample().item())

    @torch.no_grad()
    def greedy(self, state) -> int:
        logits = self.net(torch.as_tensor(state, dtype=torch.float32))
        return int(torch.argmax(logits).item())

    def update(self, states, actions, weights) -> float:
        s_t = torch.as_tensor(states, dtype=torch.float32)
        a_t = torch.as_tensor(actions, dtype=torch.int64)
        w_t = torch.as_tensor(weights, dtype=torch.float32)

        dist = Categorical(logits=self.net(s_t))
        loss = -(dist.log_prob(a_t) * w_t).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())


class TorchStateCriticAdapter:
    """Implements StateValueCritic for a PyTorch value network."""

    def __init__(self, net: nn.Module, lr: float = 1e-3):
        self.net = net
        self.optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    @torch.no_grad()
    def predict(self, state) -> float:
        x = torch.as_tensor(state, dtype=torch.float32)
        return float(self.net(x).squeeze(-1).item())

    def update(self, state, target: float, alpha=None) -> float:
        x = torch.as_tensor(state, dtype=torch.float32)
        pred = self.net(x).squeeze(-1)
        target_t = torch.tensor(target, dtype=torch.float32)
        loss = F.mse_loss(pred, target_t)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float((target_t - pred).item())
```

You can pass `TorchStateCriticAdapter` directly into `TD0Learner(cartpole, policy, v_critic=critic)` or combine `TorchPolicyAdapter` with `collect_episode` and `compute_discounted_returns` for Policy Gradient / Actor-Critic loops.
