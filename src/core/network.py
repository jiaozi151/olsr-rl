"""FANET network topology manager with heterogeneous nodes."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .channel import WirelessChannel
from .mobility import MobilityModel
from .mobility_vehicle import VehicleMobility
from .node import Node, Position
from .node_types import NodeType, NodeConfig, UAV_CONFIG, VEHICLE_CONFIG
from .roads import RoadNetwork


class Network:
    """FANET network topology manager — supports UAV + vehicle mixed deployment."""

    def __init__(self, channel: Optional[WirelessChannel] = None,
                 mobility: Optional[MobilityModel] = None):
        self.nodes: dict[int, Node] = {}
        self.channel = channel or WirelessChannel()
        self.mobility = mobility  # used for UAVs
        self.vehicle_mobility: Optional[VehicleMobility] = None
        self.road_network: Optional[RoadNetwork] = None
        self.time: float = 0.0

    def set_road_network(self, road_network: RoadNetwork, vehicle_mobility: VehicleMobility) -> None:
        self.road_network = road_network
        self.vehicle_mobility = vehicle_mobility

    def add_node(self, node_id: int, position: Position,
                 node_type: NodeType = NodeType.UAV,
                 node_config: Optional[NodeConfig] = None) -> Node:
        config = node_config or (UAV_CONFIG if node_type == NodeType.UAV else VEHICLE_CONFIG)
        node = Node(
            node_id=node_id,
            position=position,
            node_type=node_type,
            tx_power=config.tx_power,
            max_range=config.max_range,
        )
        self.nodes[node_id] = node

        if node_type == NodeType.VEHICLE and self.vehicle_mobility is not None:
            self.vehicle_mobility.init_node(node)

        return node

    def generate_nodes(self, n: int, area_size: tuple[float, float, float] = (1000, 1000, 100),
                       uav_ratio: float = 0.4) -> tuple[list[int], list[int]]:
        """Generate mixture of UAVs and vehicles.

        Returns (uav_ids, vehicle_ids).
        """
        n_uav = max(1, int(n * uav_ratio))
        n_vehicle = n - n_uav
        uav_ids: list[int] = []
        vehicle_ids: list[int] = []

        rng = np.random.default_rng()

        for i in range(n_uav):
            pos = Position(
                x=rng.uniform(0, area_size[0]),
                y=rng.uniform(0, area_size[1]),
                z=rng.uniform(UAV_CONFIG.altitude_range[0], UAV_CONFIG.altitude_range[1]),
            )
            self.add_node(i, pos, NodeType.UAV, UAV_CONFIG)
            uav_ids.append(i)

        offset = n_uav
        for j in range(n_vehicle):
            nid = offset + j
            if self.road_network is not None:
                rp = self.road_network.random_position()
                pos = Position(x=float(rp[0]), y=float(rp[1]), z=0.0)
            else:
                pos = Position(
                    x=rng.uniform(0, area_size[0]),
                    y=rng.uniform(0, area_size[1]),
                    z=0.0,
                )
            self.add_node(nid, pos, NodeType.VEHICLE, VEHICLE_CONFIG)
            vehicle_ids.append(nid)

        return uav_ids, vehicle_ids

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

        for node in self.nodes.values():
            if node.node_type == NodeType.VEHICLE and self.vehicle_mobility is not None:
                self.vehicle_mobility.update(node, dt)
            elif self.mobility is not None:
                self.mobility.update(node, dt)

        self.update_topology()

    def get_neighbors(self, node_id: int) -> set[int]:
        return self.nodes[node_id].neighbor_set

    def link_quality(self, src: int, dst: int) -> float:
        """PDR between two nodes, considering link type and channel."""
        n1, n2 = self.nodes[src], self.nodes[dst]
        dist = n1.position.distance_to(n2.position)
        return self.channel.packet_delivery_ratio(n1.tx_power, dist, src=n1, dst=n2)
