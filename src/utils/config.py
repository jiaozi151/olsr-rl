from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SimConfig:
    """Simulation configuration."""
    num_nodes: int = 50
    area_size: tuple[float, float, float] = (1000, 1000, 100)
    duration: float = 600.0  # seconds
    dt: float = 1.0
    seed: int = 42
    mobility_model: str = "random_waypoint"
    routing_protocol: str = "olsr"

    # Wireless channel
    freq_ghz: float = 2.4
    tx_power_dbm: float = 20.0
    noise_figure: float = 5.0

    # RL
    rl_enabled: bool = False
    rl_algorithm: str = "q_learning"  # "q_learning" or "dqn"
    learning_rate: float = 0.01
    discount: float = 0.95
    epsilon: float = 0.1

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SimConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}
