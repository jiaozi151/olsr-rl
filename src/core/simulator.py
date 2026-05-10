from collections import defaultdict
from typing import Callable, Optional

from .network import Network
from ..routing.base import RoutingProtocol
from ..utils.metrics import MetricsCollector


class Simulator:
    """Discrete-event network simulator."""

    def __init__(self, network: Network, metrics: Optional[MetricsCollector] = None):
        self.network = network
        self.metrics = metrics or MetricsCollector()
        self.protocols: dict[int, RoutingProtocol] = {}
        self._event_queue: list[tuple[float, Callable]] = []
        self.time: float = 0.0

    def register_protocol(self, node_id: int, protocol: RoutingProtocol) -> None:
        protocol.node_id = node_id
        protocol.network = self.network
        self.protocols[node_id] = protocol

    def schedule(self, delay: float, callback: Callable) -> None:
        self._event_queue.append((self.time + delay, callback))
        self._event_queue.sort(key=lambda x: x[0])

    def _process_routing(self) -> None:
        for nid, proto in self.protocols.items():
            proto.update()

    def run(self, duration: float, dt: float = 1.0) -> dict:
        """Run simulation for `duration` seconds."""
        steps = int(duration / dt)
        for _ in range(steps):
            self.network.step(dt)
            self.time = self.network.time

            # Process scheduled events
            while self._event_queue and self._event_queue[0][0] <= self.time:
                _, callback = self._event_queue.pop(0)
                callback()

            self._process_routing()
            self._collect_metrics()

        return self.metrics.summary()

    def _collect_metrics(self) -> None:
        self.metrics.record("time", self.time)
        self.metrics.record("topology_size", len(self.network.nodes))

        # Average neighbor count
        total_neighbors = sum(len(n.neighbor_set) for n in self.network.nodes.values())
        avg_neighbors = total_neighbors / max(len(self.network.nodes), 1)
        self.metrics.record("avg_neighbors", avg_neighbors)

        # Routing table coverage
        total_routes = sum(len(p.get_routing_table()) for p in self.protocols.values())
        self.metrics.record("total_routes", total_routes)
