"""Vehicle mobility model constrained to road grid."""

from __future__ import annotations

import numpy as np

from .mobility import MobilityModel
from .node import Node, Position
from .roads import RoadNetwork, RoadSegment


class VehicleMobility(MobilityModel):
    """Vehicles move along road segments, turn at intersections."""

    def __init__(self, area_size: tuple[float, float, float] = (1000, 1000, 0),
                 road_network: RoadNetwork | None = None,
                 speed_range: tuple[float, float] = (5.0, 15.0),
                 turn_probability: float = 0.3):
        super().__init__(area_size)
        self.road_network = road_network or RoadNetwork(area_size[0], area_size[1])
        self.speed_range = speed_range
        self.turn_probability = turn_probability
        self._rng = np.random.default_rng()

        self._segments: dict[int, RoadSegment] = {}  # node_id -> current road
        self._speeds: dict[int, float] = {}  # node_id -> speed m/s
        self._offsets: dict[int, float] = {}  # node_id -> distance along current segment

    def init_node(self, node: Node) -> None:
        """Bind node to a nearby road segment. Call once on setup."""
        pos_2d = node.position.to_array()[:2]
        seg = self.road_network.nearest_segment(pos_2d)
        if seg is None:
            seg = self.road_network.segments[0]
        self._segments[node.node_id] = seg
        self._speeds[node.node_id] = self._rng.uniform(*self.speed_range)
        self._offsets[node.node_id] = self._project_to_segment(pos_2d, seg)

    def update(self, node: Node, dt: float) -> None:
        nid = node.node_id
        if nid not in self._segments:
            self.init_node(node)

        seg = self._segments[nid]
        speed = self._speeds[nid]
        offset = self._offsets[nid] + speed * dt

        # Check if we've passed the end of this segment
        if offset >= seg.length:
            # Arrived at intersection — pick next road
            inter = seg.end
            node.position = Position(x=float(inter[0]), y=float(inter[1]), z=0.0)

            # Find candidate segments starting at this intersection
            candidates = [
                s for s in self.road_network.segments
                if s != seg and self._intersection_close(s.start, inter, tol=1.0)
            ]
            if not candidates:
                candidates = [
                    s for s in self.road_network.segments
                    if s != seg and self._intersection_close(s.end, inter, tol=1.0)
                ]

            if not candidates or self._rng.random() < self.turn_probability:
                # Turn — pick a different direction
                candidates = [
                    s for s in candidates
                    if s.horizontal != seg.horizontal
                ]
            if not candidates:
                candidates = [s for s in self.road_network.segments if s != seg]

            if candidates:
                next_seg = self._rng.choice(candidates)
                # Align direction: if next_seg starts at the intersection, go forward; else reverse
                direction = next_seg.direction
                if not self._intersection_close(next_seg.start, inter, tol=1.0):
                    direction = -direction
                node.velocity = np.array([direction[0] * speed, direction[1] * speed, 0.0])

                self._segments[nid] = next_seg
                self._offsets[nid] = 0.0
            else:
                # Dead end — turn around
                node.velocity = np.array([-node.velocity[0], -node.velocity[1], 0.0])
                self._offsets[nid] = 0.0
        else:
            # Normal movement along current road
            self._offsets[nid] = offset
            t = offset / max(seg.length, 1e-9)
            t = max(0.0, min(1.0, t))
            pos_2d = seg.start + t * (seg.end - seg.start)
            node.position = Position(x=float(pos_2d[0]), y=float(pos_2d[1]), z=0.0)
            node.velocity = np.array([
                seg.direction[0] * speed,
                seg.direction[1] * speed,
                0.0,
            ])

    @staticmethod
    def _project_to_segment(p: np.ndarray, seg: RoadSegment) -> float:
        """Project a 2D point onto segment, return param t * length."""
        a, b = seg.start, seg.end
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-9:
            return 0.0
        t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / ab2))
        return t * seg.length

    @staticmethod
    def _intersection_close(a: np.ndarray, b: np.ndarray, tol: float = 1.0) -> bool:
        return float(np.linalg.norm(a - b)) < tol
