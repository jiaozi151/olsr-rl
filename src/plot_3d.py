"""Single high-quality 3D topology snapshot of the air-ground cooperative network."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.network import Network
from src.core.channel import WirelessChannel
from src.core.mobility import GaussMarkov
from src.core.mobility_vehicle import VehicleMobility
from src.core.roads import RoadNetwork
from src.core.node_types import NodeType, UAV_CONFIG, VEHICLE_CONFIG

plt.rcParams.update({
    "figure.dpi": 200, "font.size": 11,
    "axes.titlesize": 14, "axes.labelsize": 11,
})

OUT = Path("outputs/figures/3d_snapshot.png")

# ── Build & warm up simulation ──────────────────────────────────
np.random.seed(42)
channel = WirelessChannel(freq_ghz=2.4, noise_figure=5.0)
uav_mob = GaussMarkov((1000, 1000, 100))
rn = RoadNetwork(1000, 1000, 200)
veh_mob = VehicleMobility((1000, 1000, 0), rn, speed_range=(5, 15), turn_probability=0.3)
UAV_CONFIG.altitude_range = (50, 150)
UAV_CONFIG.speed_range = (10, 30)
VEHICLE_CONFIG.speed_range = (5, 15)

net = Network(channel=channel, mobility=uav_mob)
net.set_road_network(rn, veh_mob)
net.generate_nodes(50, (1000, 1000, 100), uav_ratio=0.4)

# Run 100s warmup
for _ in range(200):
    net.step(0.5)

# ── Plot ─────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 11))
ax = fig.add_subplot(111, projection="3d")

ax.view_init(elev=28, azim=-55)
ax.dist = 9.5

UAV_COLOR = "#2979FF"
VEH_COLOR = "#FF6D00"
LINK_COLOR = "#78909C"

uav_ids = [n.node_id for n in net.nodes.values() if n.node_type == NodeType.UAV]
veh_ids = [n.node_id for n in net.nodes.values() if n.node_type == NodeType.VEHICLE]

# Draw road grid on z=0
for seg in rn.segments:
    ax.plot([seg.x1, seg.x2], [seg.y1, seg.y2], [0, 0],
            color="#B0BEC5", linewidth=0.8, linestyle=":", alpha=0.7)
# Intersections
for inter in rn.intersections:
    ax.scatter(*inter, 0, c="#90A4AE", s=6, alpha=0.6)

# Draw links (sample — keep it clean)
link_count = 0
for n in net.nodes.values():
    for nb_id in list(n.neighbor_set)[:2]:
        nb = net.nodes[nb_id]
        if n.node_id < nb_id:
            ax.plot([n.position.x, nb.position.x],
                    [n.position.y, nb.position.y],
                    [n.position.z, nb.position.z],
                    color=LINK_COLOR, alpha=0.2, linewidth=0.5, zorder=1)
            link_count += 1

# Draw UAVs
for nid in uav_ids:
    n = net.nodes[nid]
    ax.scatter(n.position.x, n.position.y, n.position.z,
               c=UAV_COLOR, marker="^", s=55, edgecolors="white",
               linewidth=0.4, alpha=0.92, zorder=5)

# Draw vehicles
for nid in veh_ids:
    n = net.nodes[nid]
    ax.scatter(n.position.x, n.position.y, 0.0,
               c=VEH_COLOR, marker="s", s=45, edgecolors="white",
               linewidth=0.4, alpha=0.92, zorder=5)

ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_zlim(0, 160)
ax.set_xlabel("X (m)", labelpad=8)
ax.set_ylabel("Y (m)", labelpad=8)
ax.set_zlabel("Altitude (m)", labelpad=8)

ax.set_title(f"Air-Ground Cooperative Network Topology\n"
             f"{len(uav_ids)} UAVs (▲)  |  {len(veh_ids)} Vehicles (■)  |  "
             f"t = {net.time:.0f}s",
             fontweight="bold", pad=20)

legend = ax.legend(handles=[
    plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=UAV_COLOR,
               markersize=11, label=f"UAV ({len(uav_ids)} nodes, 50–150m)"),
    plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=VEH_COLOR,
               markersize=10, label=f"Vehicle ({len(veh_ids)} nodes, z=0)"),
    plt.Line2D([0], [0], color=LINK_COLOR, linewidth=1, alpha=0.5,
               label=f"Neighbor links"),
    plt.Line2D([0], [0], color="#B0BEC5", linewidth=0.8, linestyle=":",
               label=f"Road grid (200m blocks)"),
], loc="upper left", fontsize=9, framealpha=0.85)

fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved to {OUT.resolve()}")
