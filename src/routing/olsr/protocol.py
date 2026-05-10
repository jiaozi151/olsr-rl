import heapq
from collections import defaultdict

from ..base import RoutingProtocol
from .messages import HelloMessage, TCMessage
from .mpr import greedy_mpr

if False:  # TYPE_CHECKING
    from ...core.network import Network


class OLSR(RoutingProtocol):
    """
    Optimized Link State Routing protocol.

    Core mechanisms:
    - HELLO messages: periodic 1-hop neighbor discovery
    - MPR (MultiPoint Relay): reduce flooding overhead
    - TC messages: topology dissemination via MPRs
    - Dijkstra shortest-path routing
    """

    HELLO_INTERVAL = 2.0
    TC_INTERVAL = 5.0

    def __init__(self):
        super().__init__()
        self._hello_timer: float = 0.0
        self._tc_timer: float = 0.0
        self._seq: int = 0

        # Topology graph: {node: {neighbor: cost}}
        self.topology: dict[int, dict[int, float]] = defaultdict(dict)
        # Known two-hop neighbors: {neighbor_id: {two_hop_node_ids}}
        self.two_hop: dict[int, set[int]] = {}
        # Duplicate detection for TC forwarding: (originator, seq) set
        self._seen_tcs: set[tuple[int, int]] = set()

    # ── Protocol interface ──────────────────────────────────────────

    def update(self) -> None:
        self._hello_timer += 1
        self._tc_timer += 1

        if self._hello_timer >= self.HELLO_INTERVAL:
            self._send_hello()
            self._hello_timer = 0

        if self._tc_timer >= self.TC_INTERVAL and self.network.nodes[self.node_id].mpr_selector_set:
            self._send_tc()
            self._tc_timer = 0

        self._process_incoming()

    def send_packet(self, dest: int, data: bytes) -> bool:
        if dest not in self.routing_table:
            return False
        # Packet would be forwarded to next_hop; stub for now
        return True

    # ── HELLO / neighbor discovery ──────────────────────────────────

    def _send_hello(self) -> None:
        node = self.network.nodes[self.node_id]
        hello = HelloMessage(
            originator=self.node_id,
            neighbors=node.neighbor_set.copy(),
            mpr_neighbors=node.mpr_set.copy(),
        )
        self._broadcast_hello(hello)

    def _process_hello(self, hello: HelloMessage) -> None:
        node = self.network.nodes[self.node_id]

        # Symmetric link detection: we are in their neighbor list
        if self.node_id in hello.neighbors:
            node.neighbor_set.add(hello.originator)
            if hello.originator in self.two_hop:
                del self.two_hop[hello.originator]

        # MPR selector detection: sender selected us as MPR
        if self.node_id in hello.mpr_neighbors:
            node.mpr_selector_set.add(hello.originator)

        # Update two-hop knowledge
        for nb in hello.neighbors:
            if nb != self.node_id and nb not in node.neighbor_set:
                if hello.originator not in self.two_hop:
                    self.two_hop[hello.originator] = set()
                self.two_hop[hello.originator].add(nb)

        self._update_mpr()

    def _update_mpr(self) -> None:
        node = self.network.nodes[self.node_id]
        neighbors_with_two_hop: dict[int, set[int]] = {}
        for nb in node.neighbor_set:
            if nb in self.two_hop:
                neighbors_with_two_hop[nb] = self.two_hop[nb]
        node.mpr_set = greedy_mpr(neighbors_with_two_hop)

    # ── TC / topology dissemination ─────────────────────────────────

    def _send_tc(self) -> None:
        node = self.network.nodes[self.node_id]
        self._seq += 1
        tc = TCMessage(
            originator=self.node_id,
            mpr_selectors=node.mpr_selector_set.copy(),
            sequence_number=self._seq,
            forwarder=self.node_id,
        )
        self._forward_to_mpr(tc)

    def _process_tc(self, tc: TCMessage) -> None:
        # Duplicate detection: skip if we've already seen this TC
        tc_key = (tc.originator, tc.sequence_number)
        if tc_key in self._seen_tcs:
            return
        self._seen_tcs.add(tc_key)

        # Update topology graph with bidirectional edges
        self.topology[tc.originator] = {
            ms: 1.0 for ms in tc.mpr_selectors
        }
        for ms in tc.mpr_selectors:
            self.topology[ms][tc.originator] = 1.0

        # Track if we are selected as MPR by this originator
        node = self.network.nodes[self.node_id]
        if self.node_id in tc.mpr_selectors:
            node.mpr_selector_set.add(tc.originator)

        self._recompute_routes()

        # MPR flooding: forward if the sender selected us as MPR
        if tc.forwarder in node.mpr_selector_set:
            tc.forwarder = self.node_id
            self._forward_to_mpr(tc)

    # ── Routing ─────────────────────────────────────────────────────

    def _recompute_routes(self) -> None:
        """Dijkstra shortest-path on self.topology."""
        distances: dict[int, float] = {self.node_id: 0.0}
        prev: dict[int, int] = {}
        pq = [(0.0, self.node_id)]

        while pq:
            dist, u = heapq.heappop(pq)
            if dist > distances.get(u, float("inf")):
                continue
            for v, cost in self.topology.get(u, {}).items():
                new_dist = dist + cost
                if v not in self.network.nodes:
                    continue
                if new_dist < distances.get(v, float("inf")):
                    distances[v] = new_dist
                    prev[v] = u
                    heapq.heappush(pq, (new_dist, v))

        self.routing_table.clear()
        for dest in distances:
            if dest == self.node_id:
                continue
            # Backtrack to find next hop
            hop = dest
            while prev.get(hop, self.node_id) != self.node_id:
                hop = prev[hop]
            self.routing_table[dest] = hop

    # ── Internal helpers ────────────────────────────────────────────

    def _process_incoming(self) -> None:
        """Stub: process buffered incoming messages."""
        node = self.network.nodes[self.node_id]
        msgs = node.buffer[:]
        node.buffer.clear()
        for msg in msgs:
            if isinstance(msg, HelloMessage):
                self._process_hello(msg)
            elif isinstance(msg, TCMessage):
                self._process_tc(msg)

    def _broadcast_hello(self, hello: HelloMessage) -> None:
        for nb in self.network.nodes[self.node_id].neighbor_set:
            self.network.nodes[nb].buffer.append(hello)

    def _forward_to_mpr(self, tc: TCMessage) -> None:
        for nb in self.network.nodes[self.node_id].neighbor_set:
            if nb in self.network.nodes[self.node_id].mpr_set:
                self.network.nodes[nb].buffer.append(tc)
