"""Grid road network for ground vehicle mobility."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class RoadSegment:
    """A straight road segment between two intersection points."""
    x1: float
    y1: float
    x2: float
    y2: float
    horizontal: bool  # True = east-west, False = north-south

    @property
    def start(self) -> np.ndarray:
        return np.array([self.x1, self.y1], dtype=np.float64)

    @property
    def end(self) -> np.ndarray:
        return np.array([self.x2, self.y2], dtype=np.float64)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def direction(self) -> np.ndarray:
        d = self.end - self.start
        mag = float(np.linalg.norm(d))
        if mag < 1e-9:
            return d
        return d / mag


@dataclass
class RoadNetwork:
    """Grid road network for urban scenarios.

    Generates evenly-spaced horizontal and vertical roads forming a grid,
    intersections are the points where roads cross.
    """

    area_width: float = 1000.0
    area_height: float = 1000.0
    block_size: float = 200.0  # distance between parallel roads
    segments: list[RoadSegment] = field(default_factory=list)
    intersections: list[np.ndarray] = field(default_factory=list)
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng())

    def __post_init__(self) -> None:
        self._generate()

    def _generate(self) -> None:
        xs = list(np.arange(0, self.area_width + 1, self.block_size))
        ys = list(np.arange(0, self.area_height + 1, self.block_size))

        for x in xs:
            seg = RoadSegment(x1=x, y1=0, x2=x, y2=self.area_height, horizontal=False)
            self.segments.append(seg)
        for y in ys:
            seg = RoadSegment(x1=0, y1=y, x2=self.area_width, y2=y, horizontal=True)
            self.segments.append(seg)

        for x in xs:
            for y in ys:
                self.intersections.append(np.array([x, y], dtype=np.float64))

    def random_position(self) -> np.ndarray:
        """Return a random point on one of the road segments."""
        seg = self._rng.choice(self.segments)
        t = self._rng.random()
        return seg.start + t * (seg.end - seg.start)

    def random_heading(self, position: np.ndarray) -> np.ndarray:
        """Return a forward direction along the nearest road segment from position."""
        seg = self.nearest_segment(position)
        if seg is None:
            return np.array([1.0, 0.0], dtype=np.float64)
        return seg.direction if self._rng.random() < 0.5 else -seg.direction

    def nearest_segment(self, position: np.ndarray) -> Optional[RoadSegment]:
        """Find the road segment closest to the given position."""
        best_seg = None
        best_dist = float("inf")
        pos_2d = position[:2]
        for seg in self.segments:
            d = self._point_to_segment_distance(pos_2d, seg)
            if d < best_dist:
                best_dist = d
                best_seg = seg
        return best_seg

    def nearest_intersection(self, position: np.ndarray) -> np.ndarray:
        best = None
        best_dist = float("inf")
        pos_2d = position[:2]
        for inter in self.intersections:
            d = float(np.linalg.norm(pos_2d - inter))
            if d < best_dist:
                best_dist = d
                best = inter
        return best

    @staticmethod
    def _point_to_segment_distance(p: np.ndarray, seg: RoadSegment) -> float:
        a, b = seg.start, seg.end
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-9:
            return float(np.linalg.norm(p - a))
        t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / ab2))
        proj = a + t * ab
        return float(np.linalg.norm(p - proj))
