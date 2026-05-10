from dataclasses import dataclass, field


@dataclass
class HelloMessage:
    """OLSR HELLO message — periodic 1-hop neighbor discovery."""
    originator: int
    neighbors: set[int] = field(default_factory=set)
    mpr_neighbors: set[int] = field(default_factory=set)
    htime: float = 2.0  # emission interval
    validity_time: float = 6.0


@dataclass
class TCMessage:
    """OLSR Topology Control message — disseminates MPR selector info."""
    originator: int
    mpr_selectors: set[int] = field(default_factory=set)
    sequence_number: int =  1
    forwarder: int = -1  # node that forwarded this TC (used for MPR flood decisions)
    validity_time: float = 30.0


@dataclass
class DataPacket:
    """User data packet."""
    src: int
    dest: int
    size: int
    payload: bytes = b""
    ttl: int = 32
    next_hop: int = -1
