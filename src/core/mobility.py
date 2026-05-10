from abc import ABC, abstractmethod

import numpy as np

from .node import Node, Position


class MobilityModel(ABC):
    """Base class for mobility models."""

    def __init__(self, area_size: tuple[float, float, float] = (1000, 1000, 100)):
        self.area_size = area_size  # (x_max, y_max, z_max)

    @abstractmethod
    def update(self, node: Node, dt: float) -> None:
        ...


class RandomWaypoint(MobilityModel):
    """Random Waypoint mobility model for UAVs."""

    def __init__(self, area_size: tuple[float, float, float] = (1000, 1000, 100),
                 speed_range: tuple[float, float] = (5, 20), pause_range: tuple[float, float] = (0, 2)):
        super().__init__(area_size)
        self.speed_range = speed_range
        self.pause_range = pause_range
        self._destinations: dict[int, Position] = {}
        self._speeds: dict[int, float] = {}
        self._pauses: dict[int, float] = {}

    def update(self, node: Node, dt: float) -> None:
        nid = node.node_id
        if nid not in self._destinations:
            self._pick_new_destination(node)

        if self._pauses.get(nid, 0) > 0:
            self._pauses[nid] -= dt
            node.velocity = np.zeros(3)
            return

        dest = self._destinations[nid]
        direction = dest.to_array() - node.position.to_array()
        dist = float(np.linalg.norm(direction))

        if dist < 1.0:
            node.position = Position(dest.x, dest.y, dest.z)
            self._pick_new_destination(node)
            self._pauses[nid] = np.random.uniform(*self.pause_range)
        else:
            speed = self._speeds[nid]
            node.velocity = direction / dist * speed
            node.move(dt)

    def _pick_new_destination(self, node: Node) -> None:
        nid = node.node_id
        self._destinations[nid] = Position(
            x=np.random.uniform(0, self.area_size[0]),
            y=np.random.uniform(0, self.area_size[1]),
            z=np.random.uniform(0, self.area_size[2]),
        )
        self._speeds[nid] = np.random.uniform(*self.speed_range)
        self._pauses[nid] = 0.0


class GaussMarkov(MobilityModel):
    """Gauss-Markov mobility model — smoother UAV trajectories."""

    def __init__(self, area_size: tuple[float, float, float] = (1000, 1000, 100),
                 alpha: float = 0.75, mean_velocity: float = 15.0, variance: float = 5.0):
        super().__init__(area_size)
        self.alpha = alpha
        self.mean_velocity = mean_velocity
        self.variance = variance

    def update(self, node: Node, dt: float) -> None:
        gauss = np.random.normal(0, np.sqrt(self.variance), 3)
        mean_vel = np.ones(3) * self.mean_velocity
        node.velocity = (self.alpha * node.velocity + (1 - self.alpha) * mean_vel
                         + np.sqrt(1 - self.alpha ** 2) * gauss)

        node.move(dt)
        border = np.array(self.area_size)
        pos = node.position.to_array()
        node.velocity = np.where((pos <= 0) | (pos >= border), -node.velocity, node.velocity)
