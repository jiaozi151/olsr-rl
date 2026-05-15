"""Simulation configuration loaded from YAML."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SimConfig:
    """Simulation configuration."""
    num_nodes: int = 50
    area_size: tuple[float, float, float] = (1000, 1000, 100)
    duration: float = 600.0
    dt: float = 1.0
    seed: int = 42
    mobility_model: str = "random_waypoint"
    routing_protocol: str = "olsr"

    # Wireless channel
    freq_ghz: float = 2.4
    tx_power_dbm: float = 20.0
    noise_figure: float = 5.0

    # Heterogeneous deployment
    uav_ratio: float = 0.4
    block_size: float = 200.0
    uav_altitude_min: float = 50.0
    uav_altitude_max: float = 150.0
    uav_speed_range: tuple[float, float] = (10.0, 30.0)
    vehicle_speed_range: tuple[float, float] = (5.0, 15.0)
    turn_probability: float = 0.3

    # RL
    rl_enabled: bool = False
    rl_algorithm: str = "q_learning"
    learning_rate: float = 0.01
    discount: float = 0.95
    epsilon: float = 0.1

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SimConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in field_names})

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}
