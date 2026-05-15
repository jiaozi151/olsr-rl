"""Comprehensive visualization script for air-ground cooperative network simulation.

Generates 8+ figures demonstrating 3D topology, mobility, link quality,
routing dynamics, and heterogeneous node characteristics."""

import sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.network import Network
from src.core.channel import WirelessChannel, classify_link, LinkType
from src.core.mobility import GaussMarkov
from src.core.mobility_vehicle import VehicleMobility
from src.core.roads import RoadNetwork
from src.core.node_types import NodeType, UAV_CONFIG, VEHICLE_CONFIG
from src.core.simulator import Simulator
from src.routing.olsr.protocol import OLSR
from src.utils.metrics import MetricsCollector

OUT = Path("outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "num_nodes": 50, "area_size": (1000, 1000, 100), "duration": 300.0, "dt": 0.5,
    "uav_ratio": 0.4, "block_size": 200,
    "uav_altitude_min": 50, "uav_altitude_max": 150,
    "uav_speed_range": (10, 30), "vehicle_speed_range": (5, 15),
    "freq_ghz": 2.4, "noise_figure": 5.0,
}

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 10,
})


def build_and_run(config: dict) -> dict:
    """Build simulation, run, and return collected data."""
    channel = WirelessChannel(freq_ghz=config["freq_ghz"], noise_figure=config["noise_figure"])
    uav_mobility = GaussMarkov(config["area_size"])
    road_network = RoadNetwork(config["area_size"][0], config["area_size"][1], config["block_size"])
    vehicle_mobility = VehicleMobility(
        config["area_size"], road_network,
        speed_range=config["vehicle_speed_range"], turn_probability=0.3,
    )
    UAV_CONFIG.altitude_range = (config["uav_altitude_min"], config["uav_altitude_max"])
    UAV_CONFIG.speed_range = config["uav_speed_range"]
    VEHICLE_CONFIG.speed_range = config["vehicle_speed_range"]

    network = Network(channel=channel, mobility=uav_mobility)
    network.set_road_network(road_network, vehicle_mobility)
    network.generate_nodes(config["num_nodes"], config["area_size"], config["uav_ratio"])

    metrics = MetricsCollector()
    sim = Simulator(network, metrics)
    for nid in network.nodes:
        sim.register_protocol(nid, OLSR())

    # Data collection arrays
    steps = int(config["duration"] / config["dt"])
    sample_every = max(1, steps // 300)

    data = {
        "time": [], "uav_z": [], "vehicle_z": [],
        "uav_neighbors": [], "vehicle_neighbors": [],
        "a2a_quality": [], "a2g_quality": [], "g2g_quality": [],
        "a2a_distance": [], "a2g_distance": [], "g2g_distance": [],
        "total_routes": [], "mpr_counts": [],
        "positions": {"uav": [], "vehicle": []},
        "velocities": {"uav": [], "vehicle": []},
    }
    # Track per-link lifetime
    link_birth: dict[tuple[int, int], float] = {}
    link_lifetimes: dict[str, list[float]] = {"air_to_air": [], "air_to_ground": [], "ground_to_ground": []}

    for step in range(steps):
        network.step(config["dt"])
        sim.time = network.time
        sim._process_routing()

        if step % sample_every == 0:
            data["time"].append(network.time)

            # Z coordinates
            uav_z = [n.position.z for n in network.nodes.values() if n.node_type == NodeType.UAV]
            veh_z = [n.position.z for n in network.nodes.values() if n.node_type == NodeType.VEHICLE]
            data["uav_z"].append(np.mean(uav_z) if uav_z else 0)
            data["vehicle_z"].append(np.mean(veh_z) if veh_z else 0)

            # Neighbors
            uav_nb = [len(n.neighbor_set) for n in network.nodes.values() if n.node_type == NodeType.UAV]
            veh_nb = [len(n.neighbor_set) for n in network.nodes.values() if n.node_type == NodeType.VEHICLE]
            data["uav_neighbors"].append(np.mean(uav_nb) if uav_nb else 0)
            data["vehicle_neighbors"].append(np.mean(veh_nb) if veh_nb else 0)

            # Link quality by type (sample edges)
            nodes_list = list(network.nodes.values())
            a2a_q, a2g_q, g2g_q = [], [], []
            a2a_d, a2g_d, g2g_d = [], [], []
            for i, n1 in enumerate(nodes_list):
                for n2 in nodes_list[i + 1:]:
                    lt = classify_link(n1, n2)
                    dist = n1.position.distance_to(n2.position)
                    if dist > 400:
                        continue
                    q = channel.packet_delivery_ratio(n1.tx_power, dist, src=n1, dst=n2)
                    if lt == LinkType.A2A:
                        a2a_q.append(q); a2a_d.append(dist)
                    elif lt == LinkType.A2G:
                        a2g_q.append(q); a2g_d.append(dist)
                    else:
                        g2g_q.append(q); g2g_d.append(dist)
            data["a2a_quality"].append(np.mean(a2a_q) if a2a_q else 0)
            data["a2g_quality"].append(np.mean(a2g_q) if a2g_q else 0)
            data["g2g_quality"].append(np.mean(g2g_q) if g2g_q else 0)
            data["a2a_distance"].append(np.mean(a2a_d) if a2a_d else 0)
            data["a2g_distance"].append(np.mean(a2g_d) if a2g_d else 0)
            data["g2g_distance"].append(np.mean(g2g_d) if g2g_d else 0)

            # Routes
            total_r = sum(len(p.routing_table) for p in sim.protocols.values())
            data["total_routes"].append(total_r)

            # MPR per node
            mpr_sizes = [len(n.mpr_set) for n in network.nodes.values()]
            data["mpr_counts"].append(np.mean(mpr_sizes) if mpr_sizes else 0)

        # Link lifetime tracking
        active_edges = set()
        for n1 in network.nodes.values():
            for n2 in network.nodes.values():
                if n1.node_id < n2.node_id and n1.is_neighbor(n2):
                    active_edges.add((n1.node_id, n2.node_id))
        for edge in active_edges:
            if edge not in link_birth:
                link_birth[edge] = network.time
        expired = [e for e in link_birth if e not in active_edges]
        for e in expired:
            lt = classify_link(network.nodes[e[0]], network.nodes[e[1]])
            lifetime = network.time - link_birth[e]
            link_lifetimes[lt.value].append(lifetime)
            del link_birth[e]

    # Final batch: record remaining links
    for e, birth in list(link_birth.items()):
        lt = classify_link(network.nodes[e[0]], network.nodes[e[1]])
        link_lifetimes[lt.value].append(network.time - birth)
    del link_birth

    data["link_lifetimes"] = link_lifetimes

    # Final snapshot positions & velocities
    for n in network.nodes.values():
        key = "uav" if n.node_type == NodeType.UAV else "vehicle"
        data["positions"][key].append(n.position.to_array())
        data["velocities"][key].append(n.velocity)

    data["network"] = network
    data["road_network"] = road_network
    data["results"] = sim.metrics.summary()
    data["sim"] = sim
    return data


# ─── Run ────────────────────────────────────────────────────────────
print("Running simulation...")
data = build_and_run(CONFIG)
print("Simulation complete. Generating figures...")

# ═══════════════════════════════════════════════════════════════════════
# Figure 1: 3D Network Topology Overview
# ═══════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")
net = data["network"]
for n in net.nodes.values():
    c = "#2196F3" if n.node_type == NodeType.UAV else "#FF5722"
    m = "^" if n.node_type == NodeType.UAV else "s"
    s = 40 if n.node_type == NodeType.UAV else 30
    ax.scatter(n.position.x, n.position.y, n.position.z, c=c, marker=m, s=s,
               edgecolors="black", linewidth=0.3, alpha=0.85)
    # Draw neighbor links (sample — at most 3 per node to avoid clutter)
    for idx, nb_id in enumerate(list(n.neighbor_set)[:3]):
        nb = net.nodes[nb_id]
        ax.plot([n.position.x, nb.position.x], [n.position.y, nb.position.y],
                [n.position.z, nb.position.z], "gray", alpha=0.15, linewidth=0.4)

# Road grid on z=0 plane
rn = data["road_network"]
for seg in rn.segments:
    ax.plot([seg.x1, seg.x2], [seg.y1, seg.y2], [0, 0], "gray", alpha=0.3, linewidth=0.8, linestyle="--")

ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
ax.set_title("3D Air-Ground Cooperative Network Topology\nBlue ▲ UAV  |  Orange ■ Vehicle  |  Dashed = Road Grid")
legend_elements = [
    Patch(facecolor="#2196F3", label=f"UAV (n={sum(1 for n in net.nodes.values() if n.node_type==NodeType.UAV)})"),
    Patch(facecolor="#FF5722", label=f"Vehicle (n={sum(1 for n in net.nodes.values() if n.node_type==NodeType.VEHICLE)})"),
]
ax.legend(handles=legend_elements, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig1_3d_topology.png"); plt.close(fig)
print("  [1/8] 3D Topology Overview")

# ═══════════════════════════════════════════════════════════════════════
# Figure 2: Height Distribution — UAV vs Vehicle
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Time-series
ax = axes[0]
ax.plot(data["time"], data["uav_z"], "#2196F3", linewidth=1.5, label="UAV (mean)")
ax.plot(data["time"], data["vehicle_z"], "#FF5722", linewidth=1.5, label="Vehicle (mean)")
ax.fill_between(data["time"], 0, data["uav_z"], alpha=0.1, color="#2196F3")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Mean Altitude (m)")
ax.set_title("Mean Node Altitude Over Time")
ax.legend(); ax.grid(True, alpha=0.3)

# Histogram at final timestep
ax = axes[1]
uav_zs = [n.position.z for n in net.nodes.values() if n.node_type == NodeType.UAV]
veh_zs = [n.position.z for n in net.nodes.values() if n.node_type == NodeType.VEHICLE]
bins = np.linspace(0, CONFIG["area_size"][2], 20)
ax.hist(uav_zs, bins=bins, alpha=0.7, color="#2196F3", label="UAV")
ax.hist(veh_zs, bins=bins, alpha=0.7, color="#FF5722", label="Vehicle")
ax.set_xlabel("Altitude (m)"); ax.set_ylabel("Count")
ax.set_title("Node Altitude Distribution (Final Timestep)")
ax.legend(); ax.grid(True, alpha=0.3)

fig.suptitle("Heterogeneous Node Altitudes — UAV High / Vehicle Surface", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig2_altitude_distribution.png"); plt.close(fig)
print("  [2/8] Altitude Distribution")

# ═══════════════════════════════════════════════════════════════════════
# Figure 3: Mobility Trajectories (sample nodes)
# ═══════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 8))

# Re-run a shorter sim to record trajectory traces
trace_steps = 200
traces: dict = defaultdict(lambda: {"x": [], "y": [], "z": [], "type": None})

temp_net = Network(WirelessChannel(freq_ghz=2.4), GaussMarkov(CONFIG["area_size"]))
temp_rn = RoadNetwork(1000, 1000, 200)
temp_vm = VehicleMobility(CONFIG["area_size"], temp_rn, speed_range=(5, 15))
temp_net.set_road_network(temp_rn, temp_vm)
temp_net.generate_nodes(50, CONFIG["area_size"], 0.4)

sample_ids = [0, 1, 2, 20, 21, 22]  # 3 UAVs + 3 vehicles
for _ in range(trace_steps):
    temp_net.step(0.5)
    for nid in sample_ids:
        n = temp_net.nodes[nid]
        traces[nid]["x"].append(n.position.x)
        traces[nid]["y"].append(n.position.y)
        traces[nid]["z"].append(n.position.z)
        if traces[nid]["type"] is None:
            traces[nid]["type"] = n.node_type

# Plot road grid
for seg in temp_rn.segments:
    ax.plot([seg.x1, seg.x2], [seg.y1, seg.y2], "gray", alpha=0.3, linewidth=0.6)

for nid, trace in traces.items():
    c = "#2196F3" if trace["type"] == NodeType.UAV else "#FF5722"
    alpha_v = 0.6 if trace["type"] == NodeType.UAV else 0.8
    label = f"{'UAV' if trace['type'] == NodeType.UAV else 'Vehicle'} #{nid}"
    ax.plot(trace["x"], trace["y"], color=c, linewidth=1.2, alpha=alpha_v, label=label)
    ax.scatter(trace["x"][0], trace["y"][0], color=c, marker="o", s=40, zorder=5)
    ax.scatter(trace["x"][-1], trace["y"][-1], color=c, marker="X", s=60, zorder=5)

ax.set_xlim(0, 1000); ax.set_ylim(0, 1000)
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
ax.set_title("Sample Node Trajectories\n○ Start  |  × End  |  Blue = UAV (3D flight)  |  Orange = Vehicle (road-constrained)")
ax.legend(loc="upper left", fontsize=7, ncol=2)
ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig3_mobility_traces.png"); plt.close(fig)
print("  [3/8] Mobility Traces")

# ═══════════════════════════════════════════════════════════════════════
# Figure 4: Link Quality by Type (A2A / A2G / G2G)
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 4a: Time-series of mean link quality
ax = axes[0][0]
ax.plot(data["time"], data["a2a_quality"], "#4CAF50", linewidth=1.5, label="A2A")
ax.plot(data["time"], data["a2g_quality"], "#FF9800", linewidth=1.5, label="A2G")
ax.plot(data["time"], data["g2g_quality"], "#F44336", linewidth=1.5, label="G2G")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Mean PDR")
ax.set_title("Link Quality (PDR) Over Time")
ax.legend(); ax.grid(True, alpha=0.3)

# 4b: PDR vs Distance scatter (final snapshot)
ax = axes[0][1]
channel = data["network"].channel
rng = np.random.default_rng(42)
nodes_list = list(data["network"].nodes.values())
for n1, n2 in [(nodes_list[i], nodes_list[j]) for i in range(len(nodes_list))
               for j in range(i + 1, min(i + 15, len(nodes_list)))]:
    lt = classify_link(n1, n2)
    dist = n1.position.distance_to(n2.position)
    pdr = channel.packet_delivery_ratio(n1.tx_power, dist, src=n1, dst=n2)
    color = {"air_to_air": "#4CAF50", "air_to_ground": "#FF9800", "ground_to_ground": "#F44336"}[lt.value]
    marker = {"air_to_air": "o", "air_to_ground": "s", "ground_to_ground": "x"}[lt.value]
    ax.scatter(dist, pdr, c=color, marker=marker, s=15, alpha=0.5)

ax.set_xlabel("Distance (m)"); ax.set_ylabel("PDR")
ax.set_title("PDR vs Distance by Link Type")
ax.legend(handles=[Patch(facecolor="#4CAF50", label="A2A"),
                   Patch(facecolor="#FF9800", label="A2G"),
                   Patch(facecolor="#F44336", label="G2G")]); ax.grid(True, alpha=0.3)

# 4c: Boxplot of link quality distribution
ax = axes[1][0]
all_a2a = []; all_a2g = []; all_g2g = []
for n1 in nodes_list:
    for n2 in nodes_list:
        if n1.node_id >= n2.node_id:
            continue
        lt = classify_link(n1, n2)
        dist = n1.position.distance_to(n2.position)
        if dist > 350:
            continue
        pdr = channel.packet_delivery_ratio(n1.tx_power, dist, src=n1, dst=n2)
        if lt == LinkType.A2A: all_a2a.append(pdr)
        elif lt == LinkType.A2G: all_a2g.append(pdr)
        else: all_g2g.append(pdr)

bp = ax.boxplot([all_a2a, all_a2g, all_g2g], labels=["A2A", "A2G", "G2G"],
                patch_artist=True, showmeans=True)
for patch, color in zip(bp["boxes"], ["#4CAF50", "#FF9800", "#F44336"]):
    patch.set_facecolor(color); patch.set_alpha(0.6)
ax.set_ylabel("PDR"); ax.set_title("Link Quality Distribution by Type")
ax.grid(True, alpha=0.3)

# 4d: Mean distance per link type
ax = axes[1][1]
ax.plot(data["time"], data["a2a_distance"], "#4CAF50", linewidth=1.5, label="A2A")
ax.plot(data["time"], data["a2g_distance"], "#FF9800", linewidth=1.5, label="A2G")
ax.plot(data["time"], data["g2g_distance"], "#F44336", linewidth=1.5, label="G2G")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Mean Distance (m)")
ax.set_title("Mean Link Distance Over Time")
ax.legend(); ax.grid(True, alpha=0.3)

fig.suptitle("Cross-Layer Link Quality Analysis — A2A vs A2G vs G2G", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig4_link_quality_analysis.png"); plt.close(fig)
print("  [4/8] Link Quality Analysis")

# ═══════════════════════════════════════════════════════════════════════
# Figure 5: Neighbor Count & Connectivity Dynamics
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
ax.plot(data["time"], data["uav_neighbors"], "#2196F3", linewidth=1.5, label="UAV")
ax.plot(data["time"], data["vehicle_neighbors"], "#FF5722", linewidth=1.5, label="Vehicle")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Mean Neighbor Count")
ax.set_title("Average Neighbors per Node")
ax.legend(); ax.grid(True, alpha=0.3)

# Degree distribution histogram
ax = axes[1]
uav_degrees = [len(n.neighbor_set) for n in net.nodes.values() if n.node_type == NodeType.UAV]
veh_degrees = [len(n.neighbor_set) for n in net.nodes.values() if n.node_type == NodeType.VEHICLE]
max_deg = max(max(uav_degrees), max(veh_degrees))
bins = np.arange(0, max_deg + 2)
ax.hist(uav_degrees, bins=bins, alpha=0.7, color="#2196F3", label=f"UAV (μ={np.mean(uav_degrees):.1f})")
ax.hist(veh_degrees, bins=bins, alpha=0.7, color="#FF5722", label=f"Vehicle (μ={np.mean(veh_degrees):.1f})")
ax.set_xlabel("Neighbor Count"); ax.set_ylabel("Frequency")
ax.set_title("Node Degree Distribution (Final)")
ax.legend(); ax.grid(True, alpha=0.3)

fig.suptitle("Connectivity Dynamics — UAV vs Vehicle Neighbor Patterns", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig5_connectivity.png"); plt.close(fig)
print("  [5/8] Connectivity Dynamics")

# ═══════════════════════════════════════════════════════════════════════
# Figure 6: Routing Table Growth & MPR Selection
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
ax.plot(data["time"], data["total_routes"], "#673AB7", linewidth=1.5)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Total Routes (All Nodes)")
ax.set_title("OLSR Routing Table Convergence")
ax.grid(True, alpha=0.3)
# Annotate convergence point
half_val = (max(data["total_routes"]) + min(data["total_routes"])) / 2
for t, v in zip(data["time"], data["total_routes"]):
    if v >= half_val:
        ax.axvline(x=t, color="red", linestyle="--", alpha=0.3, linewidth=1)
        ax.annotate(f"~{t:.0f}s to 50%", xy=(t, half_val), fontsize=8, color="red")
        break

ax = axes[1]
ax.plot(data["time"], data["mpr_counts"], "#009688", linewidth=1.5)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Mean MPR Set Size")
ax.set_title("MPR Selection Efficiency (per Node)")
ax.grid(True, alpha=0.3)

fig.suptitle("OLSR Protocol Dynamics — Route Convergence & MPR Efficiency", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig6_routing_dynamics.png"); plt.close(fig)
print("  [6/8] Routing Dynamics")

# ═══════════════════════════════════════════════════════════════════════
# Figure 7: Link Lifetime Distribution
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
colors = {"air_to_air": "#4CAF50", "air_to_ground": "#FF9800", "ground_to_ground": "#F44336"}
labels = {"air_to_air": "A2A", "air_to_ground": "A2G", "ground_to_ground": "G2G"}
for lt_key in ["air_to_air", "air_to_ground", "ground_to_ground"]:
    lifetimes = data["link_lifetimes"].get(lt_key, [])
    if lifetimes:
        ax.hist(lifetimes, bins=30, alpha=0.5, color=colors[lt_key], label=labels[lt_key], density=True)
ax.set_xlabel("Link Lifetime (s)"); ax.set_ylabel("Density")
ax.set_title("Link Lifetime Distribution by Type")
ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[1]
means = []; names = []
for lt_key in ["air_to_air", "air_to_ground", "ground_to_ground"]:
    lifetimes = data["link_lifetimes"].get(lt_key, [])
    if lifetimes:
        means.append(np.mean(lifetimes))
        names.append(labels[lt_key])
bars = ax.bar(names, means, color=[colors["air_to_air"], colors["air_to_ground"], colors["ground_to_ground"]], alpha=0.8)
for bar, val in zip(bars, means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f"{val:.1f}s",
            ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Mean Lifetime (s)"); ax.set_title("Average Link Persistence")
ax.grid(True, alpha=0.3, axis="y")

fig.suptitle("Link Stability Analysis — How Long Do Links Survive?", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig7_link_lifetime.png"); plt.close(fig)
print("  [7/8] Link Lifetime")

# ═══════════════════════════════════════════════════════════════════════
# Figure 8: Velocity Distribution & Node Speed
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

uav_speeds = [float(np.linalg.norm(v)) for v in data["velocities"]["uav"]]
veh_speeds = [float(np.linalg.norm(v)) for v in data["velocities"]["vehicle"]]

ax = axes[0]
ax.hist(uav_speeds, bins=20, alpha=0.7, color="#2196F3", label=f"UAV (μ={np.mean(uav_speeds):.1f} m/s)")
ax.hist(veh_speeds, bins=20, alpha=0.7, color="#FF5722", label=f"Vehicle (μ={np.mean(veh_speeds):.1f} m/s)")
ax.set_xlabel("Speed (m/s)"); ax.set_ylabel("Count")
ax.set_title("Node Speed Distribution (Final)")
ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[1]
uav_vz = [v[2] for v in data["velocities"]["uav"]]
veh_vz = [v[2] for v in data["velocities"]["vehicle"]]
ax.hist(uav_vz, bins=20, alpha=0.7, color="#2196F3", label="UAV vertical")
ax.hist(veh_vz, bins=20, alpha=0.7, color="#FF5722", label="Vehicle vertical")
ax.set_xlabel("Vertical Velocity (m/s)"); ax.set_ylabel("Count")
ax.set_title("Vertical (Z-axis) Velocity Distribution")
ax.legend(); ax.grid(True, alpha=0.3)

fig.suptitle("Mobility Model Behavior — Speed & Vertical Movement", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig8_velocity_distribution.png"); plt.close(fig)
print("  [8/8] Velocity Distribution")

# ═══════════════════════════════════════════════════════════════════════
# Bonus Figure 9: Simulation Summary Dashboard
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Node type pie
ax = axes[0][0]
n_uav = sum(1 for n in net.nodes.values() if n.node_type == NodeType.UAV)
n_veh = sum(1 for n in net.nodes.values() if n.node_type == NodeType.VEHICLE)
ax.pie([n_uav, n_veh], labels=["UAV", "Vehicle"], colors=["#2196F3", "#FF5722"],
       autopct="%1.1f%%", startangle=90, explode=(0.02, 0))
ax.set_title("Node Composition")

# Link type composition (final)
ax = axes[0][1]
lt_counts = {LinkType.A2A: 0, LinkType.A2G: 0, LinkType.G2G: 0}
for n1 in net.nodes.values():
    for nb_id in n1.neighbor_set:
        n2 = net.nodes[nb_id]
        lt_counts[classify_link(n1, n2)] += 1
lt_counts = {k: v // 2 for k, v in lt_counts.items()}
total_links = max(sum(lt_counts.values()), 1)
lt_labels = ["A2A", "A2G", "G2G"]
lt_vals = [lt_counts[LinkType.A2A] / total_links * 100,
           lt_counts[LinkType.A2G] / total_links * 100,
           lt_counts[LinkType.G2G] / total_links * 100]
ax.barh(lt_labels, lt_vals, color=["#4CAF50", "#FF9800", "#F44336"], alpha=0.8)
for i, v in enumerate(lt_vals):
    ax.text(v + 0.5, i, f"{v:.1f}%", va="center")
ax.set_xlabel("Percentage (%)"); ax.set_title("Link Type Composition")

# Key metrics summary
ax = axes[1][0]
ax.axis("off")
summary = data["results"]
avg_nb = np.mean([len(n.neighbor_set) for n in net.nodes.values()])
avg_rt = sum(len(p.routing_table) for p in data["sim"].protocols.values())
metrics_text = (
    f"SIMULATION SUMMARY\n{'─' * 30}\n"
    f"Duration: {CONFIG['duration']}s\n"
    f"Nodes: {CONFIG['num_nodes']} ({n_uav} UAV + {n_veh} Vehicle)\n"
    f"Block size: {CONFIG['block_size']}m\n"
    f"Road segments: {len(data['road_network'].segments)}\n\n"
    f"Avg Neighbors: {avg_nb:.2f}\n"
    f"Avg Routes (total): {avg_rt}\n"
    f"UAV Mean Altitude: {np.mean(uav_zs):.1f}m\n"
    f"Vehicle Mean Altitude: {np.mean(veh_zs):.1f}m\n"
    f"UAV Mean Speed: {np.mean(uav_speeds):.1f} m/s\n"
    f"Vehicle Mean Speed: {np.mean(veh_speeds):.1f} m/s\n\n"
    f"A2A PDR: {np.mean(all_a2a):.3f}\n"
    f"A2G PDR: {np.mean(all_a2g):.3f}\n"
    f"G2G PDR: {np.mean(all_g2g):.3f}\n"
    f"A2A Link Lifetime: {np.mean(data['link_lifetimes'].get('air_to_air',[0])):.1f}s\n"
    f"A2G Link Lifetime: {np.mean(data['link_lifetimes'].get('air_to_ground',[0])):.1f}s\n"
    f"G2G Link Lifetime: {np.mean(data['link_lifetimes'].get('ground_to_ground',[0])):.1f}s"
)
ax.text(0, 1, metrics_text, transform=ax.transAxes, fontfamily="monospace",
        fontsize=9, verticalalignment="top", bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

# Road grid illustration
ax = axes[1][1]
for seg in data["road_network"].segments:
    ax.plot([seg.x1, seg.x2], [seg.y1, seg.y2], "gray", alpha=0.5, linewidth=1.5)
for inter in data["road_network"].intersections:
    ax.scatter(inter[0], inter[1], c="black", s=8, zorder=3)
# Plot some vehicles on roads
for n in net.nodes.values():
    if n.node_type == NodeType.VEHICLE:
        ax.scatter(n.position.x, n.position.y, c="#FF5722", s=15, alpha=0.7)
ax.set_xlim(0, 1000); ax.set_ylim(0, 1000)
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
ax.set_title(f"Road Grid ({CONFIG['block_size']}m blocks) + Vehicle Positions")
ax.set_aspect("equal"); ax.grid(True, alpha=0.2)

fig.suptitle("Simulation Dashboard — Air-Ground Cooperative Network", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig9_dashboard.png"); plt.close(fig)
print("  [9/9] Dashboard")

print(f"\nDone! {9} figures saved to {OUT.resolve()}/")
