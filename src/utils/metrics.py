from collections import defaultdict
from typing import Any

import numpy as np


class MetricsCollector:
    """Collect and summarize simulation metrics."""

    def __init__(self):
        self._records: dict[str, list[float]] = defaultdict(list)

    def record(self, name: str, value: float) -> None:
        self._records[name].append(value)

    def get(self, name: str) -> list[float]:
        return self._records.get(name, [])

    def summary(self) -> dict[str, dict[str, float]]:
        result = {}
        for name, values in self._records.items():
            arr = np.array(values)
            result[name] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }
        return result

    def reset(self) -> None:
        self._records.clear()

    # ── Routing-specific metrics ─────────────────────────────────

    def record_pdr(self, sent: int, received: int) -> None:
        pdr = received / sent if sent > 0 else 0.0
        self.record("pdr", pdr)

    def record_delay(self, delay: float) -> None:
        self.record("end_to_end_delay", delay)

    def record_overhead(self, control_packets: int, data_packets: int) -> None:
        overhead = control_packets / max(data_packets, 1)
        self.record("routing_overhead", overhead)

    def record_throughput(self, bytes_received: int, duration: float) -> None:
        tput = (bytes_received * 8) / max(duration, 1e-6)  # bps
        self.record("throughput", tput)
