from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RoutingState:
    """State representation for RL-based routing decisions."""
    node_id: int
    queue_length: int
    neighbor_count: int
    neighbor_qualities: dict[int, float]  # neighbor_id -> link quality
    position: tuple[float, float, float]
    dest_position: tuple[float, float, float]


class RoutingEnvironment(ABC):
    """RL environment interface for routing optimization."""

    @abstractmethod
    def get_state(self, node_id: int, dest_id: int) -> RoutingState:
        ...

    @abstractmethod
    def step(self, node_id: int, action: int) -> tuple[RoutingState, float, bool]:
        """Execute action, returning (next_state, reward, done)."""
        ...

    @abstractmethod
    def reset(self) -> RoutingState:
        ...


class FANETRoutingEnv(RoutingEnvironment):
    """
    FANET routing environment wrapping the simulator.
    Converts network state into RL observations.
    """

    def __init__(self):
        self._state_cache: dict[int, RoutingState] = {}
        self.packets_delivered: int = 0
        self.packets_dropped: int = 0

    def get_state(self, node_id: int, dest_id: int) -> RoutingState:
        return self._state_cache.get(
            node_id,
            RoutingState(
                node_id=node_id,
                queue_length=0,
                neighbor_count=0,
                neighbor_qualities={},
                position=(0, 0, 0),
                dest_position=(0, 0, 0),
            ),
        )

    def step(self, node_id: int, action: int) -> tuple[RoutingState, float, bool]:
        # Stub: validate action (choice of next hop) via simulation
        return self.get_state(node_id, -1), 0.0, False

    def reset(self) -> RoutingState:
        self._state_cache.clear()
        self.packets_delivered = 0
        self.packets_dropped = 0
        return RoutingState(
            node_id=0, queue_length=0, neighbor_count=0,
            neighbor_qualities={}, position=(0, 0, 0), dest_position=(0, 0, 0),
        )
