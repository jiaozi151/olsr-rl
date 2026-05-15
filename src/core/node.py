from dataclasses import dataclass, field

import numpy as np

from .node_types import NodeType


@dataclass
class Position:
    x: float
    y: float
    z: float = 0.0

    def distance_to(self, other: "Position") -> float:
        return float(np.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2))

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])


@dataclass
class Node:
    node_id: int
    position: Position
    node_type: NodeType = NodeType.UAV
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tx_power: float = 20.0  # dBm
    rx_sensitivity: float = -90.0  # dBm
    max_range: float = 250.0  # meters
    buffer: list = field(default_factory=list)  # packet buffer

    routing_table: dict = field(default_factory=dict)  # dest -> next_hop
    neighbor_set: set = field(default_factory=set)  # 1-hop neighbors
    two_hop_neighbors: dict = field(default_factory=dict)  # neighbor -> set of two-hop nodes
    mpr_set: set = field(default_factory=set)  # selected MPRs
    mpr_selector_set: set = field(default_factory=set)

    def move(self, dt: float) -> None:
        self.position.x += self.velocity[0] * dt
        self.position.y += self.velocity[1] * dt
        if self.node_type == NodeType.UAV:
            self.position.z += self.velocity[2] * dt

    def is_neighbor(self, other: "Node") -> bool:
        return self.position.distance_to(other.position) <= min(self.max_range, other.max_range)
