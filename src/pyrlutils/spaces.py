from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Iterator, Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from .helpers.exceptions import InvalidRangeError


DiscreteValue = Union[str, int, tuple[int, ...], Enum]


class Space(ABC):
    """Abstract base class describing a valid set of states or actions."""

    @abstractmethod
    def contains(self, value: Any) -> bool:
        raise NotImplementedError

    @abstractmethod
    def sample(self, rng: Optional[np.random.Generator] = None) -> Any:
        raise NotImplementedError

    def __contains__(self, value: Any) -> bool:
        return self.contains(value)


class DiscreteSpace(Space):
    """Immutable finite discrete space mapping arbitrary hashable labels to integer indices."""

    def __init__(self, values: Sequence[DiscreteValue]):
        values_tuple = tuple(values)
        if len(values_tuple) == 0:
            raise ValueError("DiscreteSpace requires at least one value.")
        value_to_index: dict[DiscreteValue, int] = {}
        for idx, val in enumerate(values_tuple):
            if val in value_to_index:
                raise ValueError(f"Duplicate value {val!r} in DiscreteSpace.")
            value_to_index[val] = idx
        self._values = values_tuple
        self._value_to_index = value_to_index

    @property
    def values(self) -> tuple[DiscreteValue, ...]:
        return self._values

    @property
    def size(self) -> int:
        return len(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[DiscreteValue]:
        return iter(self._values)

    def index_of(self, value: DiscreteValue) -> int:
        if value not in self._value_to_index:
            raise ValueError(f"Value {value!r} is not in DiscreteSpace.")
        return self._value_to_index[value]

    def value_at(self, index: int) -> DiscreteValue:
        if not (0 <= index < len(self._values)):
            raise IndexError(f"Index {index} out of bounds for DiscreteSpace of size {len(self._values)}.")
        return self._values[index]

    def contains(self, value: Any) -> bool:
        return value in self._value_to_index

    def sample(self, rng: Optional[np.random.Generator] = None) -> DiscreteValue:
        rng = rng or np.random.default_rng()
        idx = int(rng.integers(0, len(self._values)))
        return self._values[idx]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DiscreteSpace) and self._values == other._values

    def __repr__(self) -> str:
        return f"DiscreteSpace(size={len(self._values)})"


class Grid2DSpace(DiscreteSpace):
    """Finite 2D integer Cartesian grid encoded as flat integer state IDs."""

    def __init__(self, x_low: int, x_high: int, y_low: int, y_high: int):
        if x_low > x_high or y_low > y_high:
            raise InvalidRangeError(
                f"Invalid grid bounds: x=[{x_low}, {x_high}], y=[{y_low}, {y_high}]."
            )
        self._x_low = x_low
        self._x_high = x_high
        self._y_low = y_low
        self._y_high = y_high
        self._width = x_high - x_low + 1
        self._height = y_high - y_low + 1
        super().__init__(range(self._width * self._height))

    @property
    def x_low(self) -> int:
        return self._x_low

    @property
    def x_high(self) -> int:
        return self._x_high

    @property
    def y_low(self) -> int:
        return self._y_low

    @property
    def y_high(self) -> int:
        return self._y_high

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def encode(self, coordinates: Sequence[int]) -> int:
        if len(coordinates) != 2:
            raise ValueError(f"Expected 2D coordinates, got length {len(coordinates)}.")
        x, y = int(coordinates[0]), int(coordinates[1])
        if not (self._x_low <= x <= self._x_high and self._y_low <= y <= self._y_high):
            raise InvalidRangeError(
                f"Coordinates ({x}, {y}) out of bounds x=[{self._x_low}, {self._x_high}], "
                f"y=[{self._y_low}, {self._y_high}]."
            )
        return (y - self._y_low) * self._width + (x - self._x_low)

    def decode(self, code: int) -> tuple[int, int]:
        if not (0 <= code < len(self)):
            raise ValueError(f"Encoded state {code} out of bounds [0, {len(self)}).")
        return (code % self._width + self._x_low, code // self._width + self._y_low)


class BoxSpace(Space):
    """Continuous N-dimensional bounded (or unbounded) box space of arbitrary array shape."""

    def __init__(
        self,
        low: Union[float, ArrayLike],
        high: Union[float, ArrayLike],
        dtype: DTypeLike = np.float64,
    ):
        low_arr = np.asarray(low, dtype=dtype)
        high_arr = np.asarray(high, dtype=dtype)

        if not np.issubdtype(low_arr.dtype, np.floating):
            raise TypeError("BoxSpace requires a floating-point dtype.")

        if low_arr.ndim == 0 and high_arr.ndim == 0:
            low_arr = low_arr.reshape(1)
            high_arr = high_arr.reshape(1)

        if low_arr.shape != high_arr.shape:
            raise ValueError(
                f"low and high must have the same shape; got {low_arr.shape} vs {high_arr.shape}."
            )

        if low_arr.size == 0:
            raise ValueError("BoxSpace cannot be empty.")

        if not np.all(low_arr <= high_arr):
            raise InvalidRangeError("Every element of `low` must be <= the corresponding element of `high`.")

        self._low = low_arr.copy()
        self._high = high_arr.copy()
        self._low.setflags(write=False)
        self._high.setflags(write=False)

    @property
    def low(self) -> NDArray[np.floating]:
        return self._low

    @property
    def high(self) -> NDArray[np.floating]:
        return self._high

    @property
    def shape(self) -> tuple[int, ...]:
        return self._low.shape

    @property
    def size(self) -> int:
        return int(self._low.size)

    @property
    def dtype(self) -> np.dtype:
        return self._low.dtype

    def contains(self, value: Any) -> bool:
        arr = np.asarray(value)
        if arr.ndim == 0 and self.shape == (1,):
            arr = arr.reshape(1)
        if arr.shape != self.shape:
            return False
        return bool(np.all((self._low <= arr) & (arr <= self._high)))

    def clip(self, value: Union[float, ArrayLike]) -> NDArray[np.floating]:
        arr = np.asarray(value, dtype=self.dtype)
        if arr.ndim == 0 and self.shape == (1,):
            arr = arr.reshape(1)
        if arr.shape != self.shape:
            raise ValueError(f"Expected shape {self.shape}, got {arr.shape}.")
        return np.clip(arr, self._low, self._high)

    def sample(self, rng: Optional[np.random.Generator] = None) -> NDArray[np.floating]:
        if not (np.all(np.isfinite(self._low)) and np.all(np.isfinite(self._high))):
            raise InvalidRangeError("Cannot uniformly sample from a BoxSpace with infinite bounds.")
        rng = rng or np.random.default_rng()
        return rng.uniform(self._low, self._high).astype(self.dtype, copy=False)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, BoxSpace)
            and self.shape == other.shape
            and np.array_equal(self._low, other._low)
            and np.array_equal(self._high, other._high)
        )

    def __repr__(self) -> str:
        return f"BoxSpace(shape={self.shape}, dtype={self.dtype})"
