"""FANET RL-Routing Simulator — Main Entry Point.

Usage:
    python src/main.py --config config/default.yaml
    python src/main.py --nodes 50 --duration 600 --protocol olsr
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.network import Network
from src.core.channel import WirelessChannel
from src.core.mobility import RandomWaypoint, GaussMarkov
from src.core.mobility_vehicle import VehicleMobility
from src.core.roads import RoadNetwork
from src.core.node_types import NodeType, UAV_CONFIG, VEHICLE_CONFIG
from src.core.simulator import Simulator
from src.routing.olsr.protocol import OLSR
from src.routing.aodv.protocol import AODV
from src.utils.config import SimConfig
from src.utils.logger import setup_logger
from src.utils.metrics import MetricsCollector


def build_sim(config: SimConfig) -> Simulator:
    channel = WirelessChannel(freq_ghz=config.freq_ghz, noise_figure=config.noise_figure)

    # UAV mobility (3D)
    uav_mobility = (
        GaussMarkov(config.area_size) if config.mobility_model == "gauss_markov"
        else RandomWaypoint(config.area_size)
    )

    # Road network and vehicle mobility (2D)
    road_network = RoadNetwork(
        area_width=config.area_size[0],
        area_height=config.area_size[1],
        block_size=config.block_size,
    )
    vehicle_mobility = VehicleMobility(
        area_size=config.area_size,
        road_network=road_network,
        speed_range=config.vehicle_speed_range,
        turn_probability=config.turn_probability,
    )

    # Update per-type configs from global config
    UAV_CONFIG.altitude_range = (config.uav_altitude_min, config.uav_altitude_max)
    UAV_CONFIG.speed_range = config.uav_speed_range
    VEHICLE_CONFIG.speed_range = config.vehicle_speed_range

    network = Network(channel=channel, mobility=uav_mobility)
    network.set_road_network(road_network, vehicle_mobility)

    _uav_ids, _vehicle_ids = network.generate_nodes(
        config.num_nodes, config.area_size, config.uav_ratio,
    )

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
    n_uav = sum(1 for n in sim.network.nodes.values() if n.node_type == NodeType.UAV)
    n_veh = sum(1 for n in sim.network.nodes.values() if n.node_type == NodeType.VEHICLE)
    log.info(f"Deployed: {n_uav} UAVs + {n_veh} vehicles, "
             f"block_size={config.block_size}m, road_segments={len(sim.network.road_network.segments)}")

    results = sim.run(config.duration, config.dt)

    log.info("Simulation complete. Results:")
    for metric, stats in results.items():
        log.info(f"  {metric}: {stats}")

    print("\n=== Simulation Results ===")
    print(f"{'Metric':20s}  {'mean':>8s}  {'std':>8s}  {'min':>8s}  {'max':>8s}")
    print("-" * 60)
    for metric, stats in results.items():
        print(f"{metric:20s}  {stats['mean']:8.4f}  {stats['std']:8.4f}  "
              f"{stats['min']:8.4f}  {stats['max']:8.4f}")

    # Quick sanity: check vehicle Z
    vehicle_zs = [n.position.z for n in sim.network.nodes.values()
                  if n.node_type == NodeType.VEHICLE]
    if vehicle_zs:
        print(f"\nVehicle z-range: min={min(vehicle_zs):.2f}, max={max(vehicle_zs):.2f}")
    uav_zs = [n.position.z for n in sim.network.nodes.values()
              if n.node_type == NodeType.UAV]
    if uav_zs:
        print(f"UAV z-range:    min={min(uav_zs):.2f}, max={max(uav_zs):.2f}")

    return results


if __name__ == "__main__":
    main()
