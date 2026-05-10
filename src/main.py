"""FANET RL-Routing Simulator — Main Entry Point.

Usage:
    python src/main.py --config config/default.yaml
    python src/main.py --nodes 50 --duration 600 --protocol olsr
"""

import sys
from pathlib import Path

# Add project root to path so internal imports work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.network import Network
from src.core.channel import WirelessChannel
from src.core.mobility import RandomWaypoint, GaussMarkov
from src.core.simulator import Simulator
from src.routing.olsr.protocol import OLSR
from src.routing.aodv.protocol import AODV
from src.utils.config import SimConfig
from src.utils.logger import setup_logger
from src.utils.metrics import MetricsCollector


def build_sim(config: SimConfig) -> Simulator:
    channel = WirelessChannel(freq_ghz=config.freq_ghz, noise_figure=config.noise_figure)
    mobility = (
        GaussMarkov(config.area_size) if config.mobility_model == "gauss_markov"
        else RandomWaypoint(config.area_size)
    )
    network = Network(channel=channel, mobility=mobility)
    network.generate_nodes(config.num_nodes, config.area_size)

    metrics = MetricsCollector()
    sim = Simulator(network, metrics)

    proto_cls = AODV if config.routing_protocol == "aodv" else OLSR
    for nid in network.nodes:
        sim.register_protocol(nid, proto_cls())

    return sim


def main():
    config = SimConfig.from_yaml("config/default.yaml")
    log = setup_logger("fanet", log_file="outputs/simulation.log")
    log.info(f"Starting simulation: {config.num_nodes} nodes, "
             f"{config.duration}s, protocol={config.routing_protocol}")

    sim = build_sim(config)
    results = sim.run(config.duration, config.dt)

    log.info("Simulation complete. Results:")
    for metric, stats in results.items():
        log.info(f"  {metric}: {stats}")

    print("\n=== Simulation Results ===")
    for metric, stats in results.items():
        print(f"{metric:20s}  mean={stats['mean']:.4f}  std={stats['std']:.4f}")

    return results


if __name__ == "__main__":
    main()
