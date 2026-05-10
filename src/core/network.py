from typing import Optional

import numpy as np

from .channel import WirelessChannel
from .mobility import MobilityModel
from .node import Node, Position


class Network:
    """FANET network topology manager."""

    def __init__(self, channel: Optional[WirelessChannel] = None,
                 mobility: Optional[MobilityModel] = None):
        self.nodes: dict[int, Node] = {}
        self.channel = channel or WirelessChannel()
        self.mobility = mobility
        self.time: float = 0.0

    def add_node(self, node_id: int, position: Position) -> Node:
        node = Node(node_id=node_id, position=position)
        self.nodes[node_id] = node
        return node

    def generate_nodes(self, n: int, area_size: tuple[float, float, float] = (1000, 1000, 100)) -> None:
        for i in range(n):
            pos = Position(
                x=np.random.uniform(0, area_size[0]),
                y=np.random.uniform(0, area_size[1]),
                z=np.random.uniform(10, area_size[2]),
            )
            self.add_node(i, pos)

    def update_topology(self) -> None:
        """Re-compute neighbor relationships for all nodes."""
        for node in self.nodes.values():
            node.neighbor_set.clear()
            for other in self.nodes.values():
                if node.node_id != other.node_id and node.is_neighbor(other):
                    node.neighbor_set.add(other.node_id)

    def step(self, dt: float = 0.1) -> None:
        """Advance simulation by dt seconds."""
        self.time += dt
        if self.mobility:
            for node in self.nodes.values():
                self.mobility.update(node, dt)
        self.update_topology()

    def get_neighbors(self, node_id: int) -> set[int]:
        return self.nodes[node_id].neighbor_set

    def link_quality(self, src: int, dst: int) -> float:
        """PDR between two nodes."""
        n1, n2 = self.nodes[src], self.nodes[dst]
        dist = n1.position.distance_to(n2.position)
        return self.channel.packet_delivery_ratio(n1.tx_power, dist)
