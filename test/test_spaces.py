import unittest

import numpy as np
import numpy.testing as npt

from pyrlutils import BoxSpace, DiscreteSpace, Grid2DSpace, InvalidRangeError


class TestSpaces(unittest.TestCase):
    def test_discrete_space(self):
        space = DiscreteSpace(["a", "b", "c", "d"])
        assert len(space) == 4
        assert space.size == 4
        assert "b" in space
        assert "e" not in space
        assert space.index_of("c") == 2
        assert space.value_at(3) == "d"
        assert space.sample(np.random.default_rng(0)) in space

        self.assertRaises(ValueError, space.index_of, "e")
        self.assertRaises(IndexError, space.value_at, 4)
        self.assertRaises(ValueError, DiscreteSpace, [])
        self.assertRaises(ValueError, DiscreteSpace, ["a", "a"])

    def test_grid2d_space(self):
        grid = Grid2DSpace(-5, 5, -3, 3)
        assert grid.size == 11 * 7
        assert grid.encode([-5, -3]) == 0
        assert grid.decode(0) == (-5, -3)
        assert grid.encode([-4, -3]) == 1
        assert grid.encode([-5, -2]) == 11
        assert grid.encode([-5, -1]) == 22
        assert grid.encode([-5, 0]) == 33
        assert grid.encode([-5, 1]) == 44
        assert grid.encode([0, 1]) == 49
        assert grid.decode(38) == (0, 0)

        self.assertRaises(InvalidRangeError, grid.encode, [6, 0])
        self.assertRaises(InvalidRangeError, Grid2DSpace, 5, 1, 0, 2)

        small = Grid2DSpace(0, 1, 0, 2)
        assert small.size == 6
        assert small.decode(5) == (1, 2)

    def test_box_space_1d_nd_and_tensor(self):
        # 1D scalar bounds normalized to shape (1,)
        box1d = BoxSpace(-1.5, 1.5)
        assert box1d.shape == (1,)
        assert 0.5 in box1d
        assert np.array([0.5]) in box1d
        assert 2.0 not in box1d
        npt.assert_allclose(box1d.clip(5.0), np.array([1.5]))
        sample1d = box1d.sample(np.random.default_rng(42))
        assert sample1d.shape == (1,)
        assert sample1d in box1d

        # 2D vector space
        box2d = BoxSpace([0.0, -1.0], [1.0, 1.0])
        assert box2d.shape == (2,)
        assert np.array([0.5, -0.5]) in box2d
        assert np.array([0.5, -1.3]) not in box2d
        assert np.array([1.5, -0.9]) not in box2d
        sample2d = box2d.sample(np.random.default_rng(42))
        assert sample2d.shape == (2,)
        assert sample2d in box2d

        # 3D image-like tensor space (C, H, W)
        low_img = np.zeros((3, 4, 4), dtype=np.float32)
        high_img = np.ones((3, 4, 4), dtype=np.float32)
        box_img = BoxSpace(low_img, high_img, dtype=np.float32)
        assert box_img.shape == (3, 4, 4)
        sample_img = box_img.sample(np.random.default_rng(0))
        assert sample_img.shape == (3, 4, 4)
        assert sample_img.dtype == np.float32
        assert sample_img in box_img

        # Invalid bounds
        self.assertRaises(InvalidRangeError, BoxSpace, [1.0, 0.0], [0.5, 1.0])
        self.assertRaises(ValueError, BoxSpace, [0.0], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
