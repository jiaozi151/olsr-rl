from dataclasses import dataclass
from enum import Enum

import numpy as np


class NodeType(Enum):
    """Heterogeneous node types for air-ground cooperative networks."""
    UAV = "uav"
    VEHICLE = "vehicle"


@dataclass
class NodeConfig:
    """Per-type node configuration."""
    node_type: NodeType
    speed_range: tuple[float, float]  # m/s
    altitude_range: tuple[float, float]  # m, UAV only
    tx_power: float  # dBm
    max_range: float  # meters
    count: int = 0  # resolved at build time

    def random_speed(self, rng: np.random.Generator) -> float:
        return rng.uniform(*self.speed_range)

    def random_altitude(self, rng: np.random.Generator) -> float:
        return rng.uniform(*self.altitude_range)


UAV_CONFIG = NodeConfig(
    node_type=NodeType.UAV,
    speed_range=(10.0, 30.0),
    altitude_range=(50.0, 150.0),
    tx_power=20.0,
    max_range=300.0,
)

VEHICLE_CONFIG = NodeConfig(
    node_type=NodeType.VEHICLE,
    speed_range=(5.0, 15.0),
    altitude_range=(0.0, 0.0),
    tx_power=18.0,
    max_range=200.0,
)
