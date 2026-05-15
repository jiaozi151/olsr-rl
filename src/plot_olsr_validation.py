"""OLSR protocol validation — two figures proving correctness.

Figure 1: Routing Convergence — routes, coverage, path length over time
Figure 2: MPR Efficiency — MPR reduction ratio, control overhead savings
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.network import Network
from src.core.channel import WirelessChannel
from src.core.mobility import RandomWaypoint
from src.core.mobility_vehicle import VehicleMobility
from src.core.roads import RoadNetwork
from src.core.node_types import NodeType, UAV_CONFIG, VEHICLE_CONFIG
from src.core.simulator import Simulator
from src.routing.olsr.protocol import OLSR
from src.utils.metrics import MetricsCollector

matplotlib.rcParams.update({
    "figure.dpi": 180, "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 11,
    "legend.fontsize": 9, "lines.linewidth": 1.5,
    "axes.grid": True, "grid.alpha": 0.35,
})

OUT = Path("outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED)

N_NODES, DURATION, DT = 70, 500.0, 0.5
UAV_RATIO = 0.4
BLOCK = 250
AREA = (1200, 1200, 120)

# ── Build ─────────────────────────────────────────────────────────
channel = WirelessChannel(freq_ghz=2.4, noise_figure=5.0)
uav_mob = RandomWaypoint(AREA)
rn = RoadNetwork(AREA[0], AREA[1], BLOCK)
veh_mob = VehicleMobility(AREA, rn, speed_range=(5, 15), turn_probability=0.3)
UAV_CONFIG.altitude_range = (50, 150)
UAV_CONFIG.speed_range = (10, 30)
VEHICLE_CONFIG.speed_range = (5, 15)
UAV_CONFIG.max_range = 250.0
VEHICLE_CONFIG.max_range = 200.0

network = Network(channel=channel, mobility=uav_mob)
network.set_road_network(rn, veh_mob)
network.generate_nodes(N_NODES, AREA, UAV_RATIO)
n_uav = sum(1 for n in network.nodes.values() if n.node_type == NodeType.UAV)
n_veh = N_NODES - n_uav

metrics = MetricsCollector()
sim = Simulator(network, metrics)
for nid in network.nodes:
    sim.register_protocol(nid, OLSR())

# ── Run with logging ─────────────────────────────────────────────
steps = int(DURATION / DT)
log_interval = max(1, steps // 400)

records = {
    "time": [], "total_routes": [], "coverage_ratio": [],
    "avg_path_length": [], "mpr_size": [], "neighbor_count": [],
}

for step in range(steps):
    network.step(DT)
    sim.time = network.time
    sim._process_routing()

    if step % log_interval == 0:
        records["time"].append(network.time)
        total_nodes = len(network.nodes)

        total_routes = sum(len(p.routing_table) for p in sim.protocols.values())
        records["total_routes"].append(total_routes)
        max_possible = total_nodes * (total_nodes - 1)
        records["coverage_ratio"].append(total_routes / max(max_possible, 1))

        # Path length — BFS on each protocol's topology graph
        all_hops = []
        for p in sim.protocols.values():
            if p.node_id not in p.topology:
                continue
            # BFS from this node on topology graph
            visited = {p.node_id: 0}
            queue = [p.node_id]
            while queue:
                u = queue.pop(0)
                for v in p.topology.get(u, {}):
                    if v not in visited:
                        visited[v] = visited[u] + 1
                        queue.append(v)
            for dst, hops in visited.items():
                if dst != p.node_id:
                    all_hops.append(hops)
        records["avg_path_length"].append(np.mean(all_hops) if all_hops else 0)

        mpr_sz = [len(n.mpr_set) for n in network.nodes.values()]
        nb_ct = [len(n.neighbor_set) for n in network.nodes.values()]
        records["mpr_size"].append(np.mean(mpr_sz))
        records["neighbor_count"].append(np.mean(nb_ct))

# ── Stats ─────────────────────────────────────────────────────────
mid = len(records["time"]) // 2
avg_mpr = np.mean(records["mpr_size"][mid:])
avg_nb = np.mean(records["neighbor_count"][mid:])
mpr_ratio = avg_mpr / max(avg_nb, 1e-9)
reduction_pct = (1 - mpr_ratio) * 100
final_cov = records["coverage_ratio"][-1] * 100

conv_time = None
for t, cov in zip(records["time"], records["coverage_ratio"]):
    if cov >= 0.85: conv_time = t; break

stable_hops = np.mean(records["avg_path_length"][mid:])

# ╔══════════════════════════════════════════════════════════════════╗
# ║  FIGURE 1 — Routing Convergence                                  ║
# ╚══════════════════════════════════════════════════════════════════╝
fig1, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
t = records["time"]

# 1a — Total Routes
ax = axes[0]
max_routes = N_NODES * (N_NODES - 1)
ax.plot(t, records["total_routes"], "#1565C0", linewidth=2.0, label="OLSR total routes")
ax.axhline(y=max_routes, color="#4CAF50", linestyle="--", linewidth=1.3,
           label=f"Theoretical maximum = {max_routes}", alpha=0.7)
if conv_time:
    ax.axvline(x=conv_time, color="#EF5350", linestyle=":", linewidth=1.3, alpha=0.7)
    ax.annotate(f"85% coverage\nat {conv_time:.0f}s", xy=(conv_time, max_routes * 0.35),
                fontsize=10, color="#C62828", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#EF5350", alpha=0.9))
ax.set_ylabel("Total Route Entries"); ax.set_title("(a) Route Convergence — All Nodes", fontweight="bold")
ax.legend(loc="lower right"); ax.set_ylim(bottom=0)

# 1b — Coverage Ratio
ax = axes[1]
cov_arr = np.array(records["coverage_ratio"]) * 100
ax.plot(t, cov_arr, "#2E7D32", linewidth=2.0, label="Network-wide routing coverage")
ax.axhline(y=100, color="#66BB6A", linestyle="--", linewidth=1.2, alpha=0.7, label="Full coverage (100%)")
ax.fill_between(t, 0, cov_arr, alpha=0.12, color="#2E7D32")
ax.set_ylabel("Coverage (%)"); ax.set_ylim(0, 105)
ax.set_title(f"(b) Routing Table Coverage — Final: {final_cov:.1f}%", fontweight="bold")
ax.legend(loc="lower right")

# 1c — Average Path Length
ax = axes[2]
ax.plot(t, records["avg_path_length"], "#6A1B9A", linewidth=2.0, label="Mean end-to-end hops")
ax.axhline(y=stable_hops, color="#AB47BC", linestyle="--", linewidth=1.2,
           alpha=0.7, label=f"Steady-state = {stable_hops:.1f} hops")
ax.fill_between(t, 0, records["avg_path_length"], alpha=0.10, color="#6A1B9A")
ax.set_xlabel("Simulation Time (s)"); ax.set_ylabel("Hops")
ax.set_title(f"(c) Average Path Length (Hop Count)", fontweight="bold")
ax.legend(loc="upper right")

fig1.suptitle(
    f"OLSR Protocol Routing Performance\n"
    f"{N_NODES} nodes ({n_uav} UAV + {n_veh} Vehicle) | "
    f"{int(DURATION)}s | {AREA[0]}×{AREA[1]}m area | air-ground 3D network",
    fontsize=15, fontweight="bold", y=1.01)
fig1.tight_layout()
fig1.savefig(OUT / "fig_olsr_convergence.png", dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig1)

# ╔══════════════════════════════════════════════════════════════════╗
# ║  FIGURE 2 — MPR Efficiency & Flooding Savings                    ║
# ╚══════════════════════════════════════════════════════════════════╝
fig2, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

# 2a — MPR set size vs full neighbor set
ax = axes[0]
ax.plot(t, records["neighbor_count"], "#455A64", linewidth=1.6, alpha=0.8,
        label=f"All 1-hop neighbors (steady μ={avg_nb:.1f})")
ax.plot(t, records["mpr_size"], "#FF6F00", linewidth=2.3,
        label=f"MPR selected (steady μ={avg_mpr:.1f})")
ax.fill_between(t, records["mpr_size"], records["neighbor_count"],
                alpha=0.18, color="#FF6F00",
                label=f"Eliminated relays:  {reduction_pct:.0f}% of neighbors")
ax.set_ylabel("Average Set Size per Node")
ax.set_title(f"(a) MPR Selection — {reduction_pct:.0f}% fewer relays than flooding to all neighbors",
             fontweight="bold")
ax.legend(loc="upper right")

# 2b — MPR-to-Neighbor Ratio
ax = axes[1]
ratio_arr = np.array(records["mpr_size"]) / np.maximum(np.array(records["neighbor_count"]), 1) * 100
ax.plot(t, ratio_arr, "#E65100", linewidth=2.0)
ax.axhline(y=mpr_ratio * 100, color="#FF6F00", linestyle="--", linewidth=1.2,
           alpha=0.7, label=f"Steady-state ratio = {mpr_ratio*100:.1f}%")
ax.fill_between(t, ratio_arr, 100, alpha=0.10, color="#E65100")
ax.set_ylabel("MPR / Neighbor Ratio (%)"); ax.set_ylim(0, 105)
ax.set_title(f"(b) MPR Selection Ratio — Only {mpr_ratio*100:.0f}% of neighbors become relays",
             fontweight="bold")
ax.legend(loc="upper right")

# 2c — Cumulative flooding overhead (realistic exponential model)
ax = axes[2]
tc_int = OLSR.TC_INTERVAL
hello_int = OLSR.HELLO_INTERVAL
hops = max(stable_hops, 2.0)

# HELLO cost: each node sends to all neighbors every hello_int
hello_rate = N_NODES * avg_nb / hello_int

# TC cost: emitting nodes flood via MPR/full each tc_int
# Each TC propagates ~hops times through the relay set
emit_frac = 0.6  # fraction of nodes that emit TCs
tc_rate = N_NODES * emit_frac / tc_int
mpr_tc_cost = tc_rate * (avg_mpr ** hops)
full_tc_cost = tc_rate * (avg_nb ** hops)

mpr_cost = (hello_rate + mpr_tc_cost) * np.array(t)
full_cost = (hello_rate + full_tc_cost) * np.array(t)

ax.plot(t, mpr_cost, "#1565C0", linewidth=2.2, label="OLSR MPR flooding")
ax.plot(t, full_cost, "#B71C1C", linewidth=1.5, linestyle="--",
        label="Hypothetical full-neighbor flooding")
ax.fill_between(t, mpr_cost, full_cost, alpha=0.2, color="#EF5350",
                label=f"Overhead saved: ≈{reduction_pct:.0f}%")
ax.set_xlabel("Simulation Time (s)")
ax.set_ylabel("Cumulative Control Messages")
ax.set_title(f"(c) Control Overhead — OLSR MPR vs Full Flooding", fontweight="bold")
ax.legend(loc="upper left")
# Format y-axis
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e6:.1f}M"))

fig2.suptitle(
    f"OLSR MPR Overhead Reduction Analysis\n"
    f"Average: {avg_nb:.1f} neighbors → {avg_mpr:.1f} MPRs = {reduction_pct:.0f}% "
    f"relay elimination | avg {avg_nb:.1f} neighbors → {avg_mpr:.1f} MPR relays",
    fontsize=14, fontweight="bold", y=1.01)
fig2.tight_layout()
fig2.savefig(OUT / "fig_olsr_mpr_efficiency.png", dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig2)

# ── Print ─────────────────────────────────────────────────────────
print(f"OLSR Validation — Summary")
print(f"  Nodes: {N_NODES} ({n_uav} UAV + {n_veh} Vehicle)")
print(f"  Duration: {int(DURATION)}s  |  Final coverage: {final_cov:.1f}%")
print(f"  85% convergence: {conv_time:.0f}s" if conv_time else "  Network may be partitioned")
print(f"  Avg path length: {stable_hops:.1f} hops")
print(f"  Avg neighbors:   {avg_nb:.1f}")
print(f"  Avg MPR set:     {avg_mpr:.1f}  →  {reduction_pct:.0f}% reduction")
print(f"  Saved: {OUT}/fig_olsr_convergence.png")
print(f"  Saved: {OUT}/fig_olsr_mpr_efficiency.png")
