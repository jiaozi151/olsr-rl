import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from ..core.network import Network


def plot_topology(network: Network, save_path: str | None = None) -> None:
    """Plot 2D node positions and neighbor links."""
    fig, ax = plt.subplots(figsize=(8, 8))

    for node in network.nodes.values():
        x, y = node.position.x, node.position.y
        ax.scatter(x, y, c="blue", s=30, zorder=3)
        ax.annotate(str(node.node_id), (x, y), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")

        for nb in node.neighbor_set:
            nx, ny = network.nodes[nb].position.x, network.nodes[nb].position.y
            ax.plot([x, nx], [y, ny], "gray", alpha=0.3, linewidth=0.5, zorder=1)

    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1000)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"FANET Topology (t={network.time:.1f}s, n={len(network.nodes)})")
    ax.set_aspect("equal")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_metrics(metrics: dict[str, list[float]], save_path: str | None = None) -> None:
    """Plot time-series metrics."""
    n = len(metrics)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n), squeeze=False)

    for i, (name, values) in enumerate(metrics.items()):
        ax = axes[i][0]
        ax.plot(values, linewidth=0.8)
        ax.set_ylabel(name)
        ax.set_xlabel("Step")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
