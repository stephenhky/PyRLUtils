import unittest

from pyrlutils import Grid2DSpace, TabularMDP, TransitionOutcome, collect_episode
from pyrlutils.dp import DynamicProgrammingSolver


class Test2DMaze(unittest.TestCase):
    def setUp(self):
        grid = Grid2DSpace(0, 5, 0, 4)
        self.grid = grid

        # (x, y) -> (up, down, left, right) destination coordinates
        maze_moves = {
            (0, 0): ((0, 0), (0, 0), (0, 0), (0, 1)),
            (0, 1): ((0, 1), (1, 1), (0, 0), (0, 2)),
            (0, 2): ((0, 2), (0, 2), (0, 1), (0, 3)),
            (0, 3): ((0, 3), (1, 3), (0, 2), (0, 4)),
            (0, 4): ((0, 4), (1, 4), (0, 3), (0, 4)),
            (1, 0): ((1, 0), (2, 0), (1, 0), (1, 1)),
            (1, 1): ((0, 1), (1, 1), (1, 0), (1, 1)),
            (1, 2): ((1, 2), (2, 2), (1, 2), (1, 3)),
            (1, 3): ((0, 3), (1, 3), (1, 2), (1, 4)),
            (1, 4): ((0, 4), (1, 4), (1, 4), (1, 4)),
            (2, 0): ((1, 0), (3, 0), (2, 0), (2, 1)),
            (2, 1): ((2, 1), (2, 1), (2, 0), (2, 2)),
            (2, 2): ((1, 2), (2, 2), (2, 1), (2, 3)),
            (2, 3): ((2, 3), (3, 3), (2, 2), (2, 3)),
            (2, 4): ((2, 4), (3, 4), (2, 4), (2, 4)),
            (3, 0): ((2, 0), (4, 0), (3, 0), (3, 1)),
            (3, 1): ((3, 1), (3, 1), (3, 0), (3, 2)),
            (3, 2): ((3, 2), (4, 2), (3, 1), (3, 3)),
            (3, 3): ((2, 3), (4, 3), (3, 3), (3, 4)),
            (3, 4): ((2, 4), (3, 4), (3, 3), (3, 4)),
            (4, 0): ((3, 0), (5, 0), (4, 0), (4, 0)),
            (4, 1): ((4, 1), (5, 1), (4, 1), (4, 1)),
            (4, 2): ((3, 2), (4, 2), (4, 2), (4, 3)),
            (4, 3): ((3, 3), (4, 3), (4, 2), (4, 4)),
            (4, 4): ((4, 4), (5, 4), (4, 3), (4, 4)),
            (5, 0): ((4, 0), (5, 0), (5, 0), (5, 1)),
            (5, 1): ((4, 1), (5, 1), (5, 0), (5, 1)),
            (5, 2): ((5, 2), (5, 2), (5, 2), (5, 3)),
            (5, 3): ((5, 3), (5, 3), (5, 2), (5, 4)),
            (5, 4): ((4, 4), (5, 4), (5, 3), (5, 4)),
        }

        goal = (5, 4)
        mdp = TabularMDP(initial_state=grid.encode([0, 0]))
        for coord, (up, down, left, right) in maze_moves.items():
            actions = {}
            for name, dest in zip(("up", "down", "left", "right"), (up, down, left, right)):
                is_goal = dest == goal
                actions[name] = [
                    TransitionOutcome(
                        next_state=grid.encode(dest),
                        probability=1.0,
                        reward=1.0 if is_goal else 0.0,
                        terminated=is_goal,
                    )
                ]
            mdp.add_state_transitions(grid.encode(coord), actions)

        self.mdp = mdp
        self.goal_code = grid.encode(goal)

    def test_terminal_detection(self):
        for state in self.grid.values:
            if state == self.goal_code:
                assert self.mdp.is_terminal(state)
            else:
                assert not self.mdp.is_terminal(state)

    def test_policy_iteration(self):
        solver = DynamicProgrammingSolver(self.mdp, gamma=0.85)
        values, policy = solver.policy_iteration()

        assert values[self.grid.encode([0, 0])] > 0.0
        traj = collect_episode(self.mdp, policy, max_steps=self.grid.size * 2, greedy=True)
        assert traj.transitions[-1].next_state == self.goal_code
        assert traj.transitions[-1].terminated

    def test_value_iteration(self):
        solver = DynamicProgrammingSolver(self.mdp, gamma=0.85)
        values, policy = solver.value_iteration()

        assert values[self.grid.encode([0, 0])] > 0.0
        traj = collect_episode(self.mdp, policy, max_steps=self.grid.size * 2, greedy=True)
        assert traj.transitions[-1].next_state == self.goal_code
        assert traj.transitions[-1].terminated


if __name__ == "__main__":
    unittest.main()
