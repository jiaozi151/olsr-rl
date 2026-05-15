"""Wireless channel model supporting A2A / A2G / G2G link types."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .node import Node


class LinkType(Enum):
    A2A = "air_to_air"
    A2G = "air_to_ground"
    G2G = "ground_to_ground"


def classify_link(src: "Node", dst: "Node") -> LinkType:
    """Determine link category between two nodes."""
    from .node_types import NodeType
    if src.node_type == NodeType.UAV and dst.node_type == NodeType.UAV:
        return LinkType.A2A
    elif src.node_type == NodeType.VEHICLE and dst.node_type == NodeType.VEHICLE:
        return LinkType.G2G
    else:
        return LinkType.A2G


class WirelessChannel:
    """Air-to-ground / ground-to-ground wireless channel model."""

    def __init__(self, freq_ghz: float = 2.4, noise_figure: float = 5.0):
        self.freq_ghz = freq_ghz
        self.noise_figure = noise_figure
        self._rng = np.random.default_rng()

        self.path_loss_exponent = {
            LinkType.A2A: 2.0,   # free-space
            LinkType.A2G: 2.5,   # near free-space with ground reflection
            LinkType.G2G: 3.5,   # urban, NLOS dominant
        }
        self.shadowing_std = {
            LinkType.A2A: 2.0,
            LinkType.A2G: 4.0,
            LinkType.G2G: 6.0,
        }

    def path_loss(self, distance: float, link_type: LinkType) -> float:
        """Log-distance path loss (dB)."""
        if distance < 1e-3:
            return 0.0
        ref = 20 * np.log10(self.freq_ghz) + 32.45
        n = self.path_loss_exponent[link_type]
        return ref + 10 * n * np.log10(max(distance, 1.0))

    def _los_probability(self, src: "Node", dst: "Node") -> float:
        """Probability of line-of-sight, altitude-dependent for A2G links."""
        link = classify_link(src, dst)
        if link == LinkType.A2A:
            return 0.95
        elif link == LinkType.G2G:
            return 0.1
        else:
            # A2G: altitude-dependent LoS probability (simplified ITU model)
            uav_h = max(src.position.z, dst.position.z)
            dist = src.position.distance_to(dst.position)
            if dist < 1.0:
                return 0.95
            theta = np.degrees(np.arctan(uav_h / dist))
            return 1.0 / (1.0 + 30.0 * np.exp(-0.15 * (theta - 15.0)))

    def snr(self, tx_power_dbm: float, distance: float, link_type: LinkType,
            los: bool | None = None, src: "Node | None" = None, dst: "Node | None" = None) -> float:
        """Compute SNR in dB."""
        if los is None and src is not None and dst is not None:
            los = self._rng.random() < self._los_probability(src, dst)
        elif los is None:
            los = True

        pl = self.path_loss(distance, link_type)
        noise = -174 + 10 * np.log10(10e6) + self.noise_figure
        sigma = self.shadowing_std[link_type]
        shadowing = self._rng.normal(0, sigma) if sigma > 0 else 0.0

        return tx_power_dbm - pl - shadowing - noise

    def packet_delivery_ratio(self, tx_power_dbm: float, distance: float,
                              src: "Node | None" = None, dst: "Node | None" = None) -> float:
        """Simplified PDR based on SNR threshold, aware of link type."""
        if src is not None and dst is not None:
            link_type = classify_link(src, dst)
            los = self._rng.random() < self._los_probability(src, dst)
        else:
            link_type = LinkType.A2A
            los = True

        snr_val = self.snr(tx_power_dbm, distance, link_type, los=los)
        if snr_val < -5:
            return 0.0
        elif snr_val > 10:
            return 1.0
        else:
            return (snr_val + 5) / 15.0
