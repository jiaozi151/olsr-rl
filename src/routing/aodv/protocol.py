from ..base import RoutingProtocol

if False:  # TYPE_CHECKING
    from ...core.network import Network


class AODV(RoutingProtocol):
    """
    Ad hoc On-Demand Distance Vector routing.

    Placeholder for comparison baseline.
    RREQ/RREP-based reactive routing.
    """

    def __init__(self):
        super().__init__()
        self._seq: int = 0
        self._pending: dict[int, list[bytes]] = {}  # dest -> queued packets

    def update(self) -> None:
        pass  # Reactive — no periodic updates (until route discovery is implemented)

    def send_packet(self, dest: int, data: bytes) -> bool:
        if dest not in self.routing_table:
            self._pending.setdefault(dest, []).append(data)
            self._route_discovery(dest)
            return False
        return True

    def _route_discovery(self, dest: int) -> None:
        """RREQ flood — stub."""
        pass
