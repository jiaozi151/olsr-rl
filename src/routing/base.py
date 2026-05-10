from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.network import Network


class RoutingProtocol(ABC):
    """Base class for all routing protocols."""

    def __init__(self):
        self.node_id: int = -1
        self.network: "Network" = None
        self.routing_table: dict[int, int] = {}  # dest -> next_hop

    @abstractmethod
    def update(self) -> None:
        """Called each simulation step — process packets and update state."""
        ...

    @abstractmethod
    def send_packet(self, dest: int, data: bytes) -> bool:
        """Attempt to route a packet to dest. Returns True if a route exists."""
        ...

    def get_routing_table(self) -> dict[int, int]:
        return self.routing_table

    def next_hop(self, dest: int) -> int | None:
        return self.routing_table.get(dest)
