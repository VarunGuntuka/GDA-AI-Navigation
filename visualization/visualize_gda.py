"""
Complete GDA road-network visualization suite.

Run from project root:
    python visualization/visualize_gda.py

Or from the visualization directory:
    python visualize_gda.py

Uses the existing:
    output/directed_navigation_graph.graphml
    ai/navigation_env.py
    ai/dqn_router.py
    ai/utility_router.py
    ai/models/loop_aware_double_dqn.pth

Creates five figures and one metrics CSV in output/:
    01_road_network_overview.png
    02_road_network_graph.png
    03_algorithm_route_comparison.png
    04_forced_road_closure.png
    05_dynamic_navigation_sequence.png
    visualization_route_metrics.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AI_DIR = PROJECT_ROOT / "ai"
OUTPUT_DIR = PROJECT_ROOT / "output"

if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

from navigation_env import RoadNavigationEnv
from dqn_router import DQNRouter
from utility_router import UtilityRouter

SEED = 42
CURRICULUM_LEVEL = 3
MAX_STEPS = 300
FIGURE_DPI = 240

# ---------------------------------------------------------------------
# GRAPH / GEOMETRY HELPERS
# ---------------------------------------------------------------------

def xy(node):
    return float(node[0]), float(node[1])


def get_weight(graph, u, v):
    data = graph.get_edge_data(u, v)
    if data is None:
        raise ValueError(f"Missing directed edge: {u!r} -> {v!r}")
    return float(data.get("weight", data.get("length", 1.0)))


def route_distance(graph, path):
    return sum(get_weight(graph, u, v) for u, v in zip(path[:-1], path[1:]))


def edge_segments(graph, edges=None):
    selected = graph.edges() if edges is None else edges
    result = []
    for u, v in selected:
        result.append([xy(u), xy(v)])
    return result


def path_segments(path):
    return [[xy(u), xy(v)] for u, v in zip(path[:-1], path[1:])]


def highway_label(data):
    value = data.get("highway", "unknown")
    if isinstance(value, (list, tuple)):
        value = value[0] if value else "unknown"
    value = str(value).strip().lower()
    # GraphML may preserve list-like OSM values as text.
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1].strip(" '\"")
    if value in {"", "none", "nan"}:
        return "unknown"
    return value


def road_class(label):
    if label in {"motorway", "motorway_link", "trunk", "trunk_link"}:
        return "High-capacity"
    if label in {"primary", "primary_link", "secondary", "secondary_link"}:
        return "Major"
    if label in {"tertiary", "tertiary_link", "unclassified"}:
        return "Collector"
    if label in {"residential", "living_street", "service"}:
        return "Local"
    if label in {"footway", "path", "pedestrian", "cycleway", "steps"}:
        return "Non-motorized"
    return "Other / unknown"


def set_map_extent(ax, points, margin_fraction=0.07):
    points = list(points)
    if not points:
        return
    xs = [xy(p)[0] for p in points]
    ys = [xy(p)[1] for p in points]
    dx = max(max(xs) - min(xs), 100.0)
    dy = max(max(ys) - min(ys), 100.0)
    mx, my = dx * margin_fraction, dy * margin_fraction
    ax.set_xlim(min(xs) - mx, max(xs) + mx)
    ax.set_ylim(min(ys) - my, max(ys) + my)
    ax.set_aspect("equal", adjustable="box")


def style_map(ax, title):
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Easting (metres) — projected CRS")
    ax.set_ylabel("Northing (metres) — projected CRS")
    ax.grid(True, alpha=0.18)


def save_figure(fig, filename):
    path = OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)


def find_detour_closure(graph, start, destination, already_blocked=None):
    """
    Find a directed edge on the current shortest route whose removal
    preserves reachability and increases the shortest route distance.
    """
    blocked = set(already_blocked or [])
    working = graph.copy()
    working.remove_edges_from(blocked)

    shortest_path = nx.shortest_path(
        working, start, destination, weight="weight"
    )
    shortest_distance = route_distance(working, shortest_path)

    middle = len(shortest_path) // 2
    indices = sorted(
        range(len(shortest_path) - 1),
        key=lambda i: abs(i - middle),
    )

    for i in indices:
        candidate = (shortest_path[i], shortest_path[i + 1])
        if candidate in blocked:
            continue

        test_graph = working.copy()
        test_graph.remove_edge(*candidate)

        try:
            alt_path = nx.shortest_path(
                test_graph, start, destination, weight="weight"
            )
            alt_distance = route_distance(test_graph, alt_path)
        except nx.NetworkXNoPath:
            continue

        if alt_distance > shortest_distance + 1.0:
            return candidate, shortest_path, shortest_distance, alt_path, alt_distance

    raise RuntimeError(
        "Could not find another single-edge closure that forces a longer "
        "detour while preserving a route."
    )


def run_astar(graph, start, destination):
    # Euclidean distance is admissible for metre-based edge lengths.
    path = nx.astar_path(
        graph,
        start,
        destination,
        heuristic=lambda a, b: float(np.hypot(
            float(a[0]) - float(b[0]),
            float(a[1]) - float(b[1]),
        )),
        weight="weight",
    )
    return path, route_distance(graph, path)


def run_utility(graph, env, start, destination):
    utility = UtilityRouter(graph)

    # Build reachability from the exact graph being evaluated.
    # This avoids relying on mutable state from a previous DQN episode.
    distance_to_goal = nx.single_source_dijkstra_path_length(
        graph.reverse(copy=False),
        destination,
        weight="weight",
    )

    def utility_neighbors(node):
        return sorted(
            neighbor
            for neighbor in graph.successors(node)
            if neighbor in distance_to_goal
        )

    result = utility.find_route(
        start=start,
        destination=destination,
        neighbor_provider=utility_neighbors,
        max_steps=MAX_STEPS,
    )
    if result.success:
        return result.path, route_distance(graph, result.path), True, result.reason
    return result.path, result.distance, False, result.reason


def add_route(ax, path, color, label, linewidth=3.0, linestyle="-", zorder=6):
    if path:
        ax.add_collection(LineCollection(
            path_segments(path),
            colors=color,
            linewidths=linewidth,
            linestyles=linestyle,
            zorder=zorder,
            label=label,
        ))


def add_endpoints(ax, start, destination):
    ax.scatter(
        [start[0]], [start[1]], s=115, marker="o",
        edgecolors="black", linewidths=0.8, zorder=12,
        label="Start",
    )
    ax.scatter(
        [destination[0]], [destination[1]], s=190, marker="*",
        edgecolors="black", linewidths=0.8, zorder=12,
        label="Destination",
    )


def add_blocked_edge(ax, edge, label="Blocked directed edge"):
    u, v = edge
    ax.plot(
        [u[0], v[0]], [u[1], v[1]],
        color="red", linewidth=4.2, linestyle=":",
        solid_capstyle="round", zorder=10, label=label,
    )


# ---------------------------------------------------------------------
# FIGURE 1 — COMPLETE ROAD NETWORK OVERVIEW
# ---------------------------------------------------------------------

def figure_01_road_overview(graph):
    groups = defaultdict(list)

    for u, v, data in graph.edges(data=True):
        label = highway_label(data)
        groups[road_class(label)].append([(u[0], u[1]), (v[0], v[1])])

    class_order = [
        "High-capacity", "Major", "Collector",
        "Local", "Non-motorized", "Other / unknown",
    ]

    fig, ax = plt.subplots(figsize=(13, 11))

    # Draw low-priority roads first and major roads last.
    for cls in reversed(class_order):
        segments = groups.get(cls, [])
        if not segments:
            continue
        width = {
            "High-capacity": 1.8,
            "Major": 1.35,
            "Collector": 1.0,
            "Local": 0.65,
            "Non-motorized": 0.45,
            "Other / unknown": 0.45,
        }[cls]
        alpha = 0.85 if cls in {"High-capacity", "Major"} else 0.55
        ax.add_collection(LineCollection(
            segments, linewidths=width, alpha=alpha, label=cls
        ))

    all_nodes = list(graph.nodes)
    set_map_extent(ax, all_nodes, 0.035)
    style_map(ax, "Figure 1. Complete Road Network and Road Classes")
    ax.legend(loc="upper right", title="Road category", framealpha=0.95)

    class_counts = {
        cls: len(groups.get(cls, [])) for cls in class_order
    }
    note = (
        f"Nodes: {graph.number_of_nodes():,}\n"
        f"Directed edges: {graph.number_of_edges():,}\n"
        f"Road classes are inferred from the GraphML 'highway' edge attribute."
    )
    ax.text(
        0.015, 0.015, note, transform=ax.transAxes,
        va="bottom", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9),
    )

    save_figure(fig, "01_road_network_overview.png")
    pd.DataFrame(
        [{"road_class": k, "directed_edge_count": v}
         for k, v in class_counts.items()]
    ).to_csv(OUTPUT_DIR / "road_class_counts.csv", index=False)


# ---------------------------------------------------------------------
# FIGURE 2 — GRAPH STRUCTURE / INTERSECTIONS
# ---------------------------------------------------------------------

def figure_02_graph_structure(graph):
    undirected = graph.to_undirected()
    degree = dict(undirected.degree())

    intersections = [n for n, d in degree.items() if d >= 3]
    dead_ends = [n for n, d in degree.items() if d == 1]

    fig, ax = plt.subplots(figsize=(13, 11))

    ax.add_collection(LineCollection(
        edge_segments(graph),
        linewidths=0.55,
        alpha=0.45,
    ))

    if intersections:
        ax.scatter(
            [n[0] for n in intersections],
            [n[1] for n in intersections],
            s=10, alpha=0.75, zorder=5,
            label=f"Intersections (degree ≥ 3): {len(intersections):,}",
        )

    if dead_ends:
        ax.scatter(
            [n[0] for n in dead_ends],
            [n[1] for n in dead_ends],
            s=13, marker="x", alpha=0.8, zorder=6,
            label=f"Dead ends (degree = 1): {len(dead_ends):,}",
        )

    set_map_extent(ax, graph.nodes, 0.035)
    style_map(ax, "Figure 2. Road-Network Graph Structure")
    ax.legend(loc="upper right", framealpha=0.95)

    components = list(nx.weakly_connected_components(graph))
    largest_weak = max((len(c) for c in components), default=0)

    note = (
        f"Nodes: {graph.number_of_nodes():,}\n"
        f"Directed edges: {graph.number_of_edges():,}\n"
        f"Intersections: {len(intersections):,}\n"
        f"Dead ends: {len(dead_ends):,}\n"
        f"Weak components: {len(components):,}\n"
        f"Largest weak component: {largest_weak:,} nodes"
    )
    ax.text(
        0.015, 0.015, note, transform=ax.transAxes,
        va="bottom", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9),
    )

    save_figure(fig, "02_road_network_graph.png")


# ---------------------------------------------------------------------
# FIGURE 3 — A* VS UTILITY VS DQN ON THE SAME CLOSURE GRAPH
# ---------------------------------------------------------------------

def figure_03_algorithm_comparison(
    base_graph, env, router, start, destination, blocked_edge
):
    dqn_result = router.find_route(
        start, destination,
        closure_rate=0.0,
        blocked_edges=[blocked_edge],
        seed=SEED,
    )
    if not dqn_result["success"]:
        raise RuntimeError(f"DQN failed: {dqn_result['reason']}")

    closure_graph = router.env.routing_graph.copy()

    astar_path, astar_distance = run_astar(
        closure_graph, start, destination
    )

    # Reconfigure environment's destination reachability for Utility.
    router.env.distance_to_goal = router.env._distances_to_destination(
        closure_graph, destination
    )
    utility_path, utility_distance, utility_success, utility_reason = (
        run_utility(closure_graph, router.env, start, destination)
    )

    dqn_path = dqn_result["path"]
    dqn_distance = dqn_result["distance_m"]

    rows = [
        {
            "algorithm": "A*",
            "success": True,
            "distance_m": astar_distance,
            "steps": len(astar_path) - 1,
            "stretch_vs_astar": 1.0,
            "reason": "success",
        },
        {
            "algorithm": "Utility",
            "success": utility_success,
            "distance_m": utility_distance,
            "steps": len(utility_path) - 1 if utility_path else 0,
            "stretch_vs_astar": (
                utility_distance / astar_distance
                if utility_success and astar_distance > 0 else np.nan
            ),
            "reason": utility_reason,
        },
        {
            "algorithm": "Loop-Aware Double DQN",
            "success": True,
            "distance_m": dqn_distance,
            "steps": dqn_result["steps"],
            "stretch_vs_astar": dqn_distance / astar_distance,
            "reason": dqn_result["reason"],
        },
    ]

    fig, ax = plt.subplots(figsize=(13, 11))
    ax.add_collection(LineCollection(
        edge_segments(closure_graph),
        colors="0.55", linewidths=0.6, alpha=0.42,
    ))

    # Draw Utility first so it is less likely to be hidden by other routes.
    add_route(ax, utility_path, "tab:orange", "Utility", 4.0, "--", 7)
    add_route(ax, astar_path, "tab:blue", "A*", 2.8, "-", 8)
    add_route(ax, dqn_path, "tab:green", "Loop-Aware Double DQN", 2.2, "-.", 9)
    add_blocked_edge(ax, blocked_edge)
    add_endpoints(ax, start, destination)

    set_map_extent(
        ax,
        [start, destination] + astar_path + dqn_path + utility_path,
        0.10,
    )
    style_map(ax, "Figure 3. A* vs Utility vs Loop-Aware Double DQN")
    ax.legend(loc="upper right", framealpha=0.96)

    summary = "\n".join(
        f"{r['algorithm']}: "
        f"{r['distance_m']:.1f} m | stretch "
        f"{r['stretch_vs_astar']:.3f}"
        if r["success"] else f"{r['algorithm']}: failed ({r['reason']})"
        for r in rows
    )
    ax.text(
        0.015, 0.015, summary, transform=ax.transAxes,
        va="bottom", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.92),
    )

    save_figure(fig, "03_algorithm_route_comparison.png")
    return rows, closure_graph, dqn_result, astar_path, utility_path


# ---------------------------------------------------------------------
# FIGURE 4 — FORCED ROAD CLOSURE AND ALTERNATIVE ROUTE
# ---------------------------------------------------------------------

def figure_04_forced_closure(
    router, start, destination, blocked_edge
):
    result = router.find_route(
        start, destination,
        closure_rate=0.0,
        blocked_edges=[blocked_edge],
        seed=SEED,
    )
    if not result["success"]:
        raise RuntimeError(f"DQN failed under forced closure: {result['reason']}")

    graph = router.env.routing_graph.copy()
    dqn_path = result["path"]

    # Original shortest route, before closure.
    original_graph = router.env.graph.subgraph(
        router.env.main_component
    ).copy()
    original_graph.remove_edge(*blocked_edge)
    alternative_astar, alternative_distance = run_astar(
        graph, start, destination
    )

    fig, ax = plt.subplots(figsize=(13, 11))
    ax.add_collection(LineCollection(
        edge_segments(graph),
        colors="0.58", linewidths=0.65, alpha=0.45,
    ))

    add_route(
        ax, alternative_astar, "tab:blue",
        "Shortest available route (A*)", 2.7, "--", 7
    )
    add_route(
        ax, dqn_path, "tab:green",
        "DQN alternative route", 3.1, "-", 8
    )
    add_blocked_edge(ax, blocked_edge)
    add_endpoints(ax, start, destination)

    set_map_extent(ax, [start, destination] + dqn_path, 0.12)
    style_map(ax, "Figure 4. DQN Navigation After a Forced Road Closure")
    ax.legend(loc="upper right", framealpha=0.96)

    note = (
        f"DQN distance: {result['distance_m']:.2f} m\n"
        f"Shortest available distance: {alternative_distance:.2f} m\n"
        f"Route stretch: {result['route_stretch']:.3f}\n"
        f"Steps: {result['steps']}\n"
        f"Blocked edge avoided: "
        f"{not any((u, v) == blocked_edge for u, v in zip(dqn_path[:-1], dqn_path[1:]))}"
    )
    ax.text(
        0.015, 0.015, note, transform=ax.transAxes,
        va="bottom", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.92),
    )

    save_figure(fig, "04_forced_road_closure.png")
    return result


# ---------------------------------------------------------------------
# FIGURE 5 — SEQUENTIAL / DYNAMIC ROAD CLOSURES
# ---------------------------------------------------------------------

def figure_05_dynamic_sequence(router, start, destination, base_graph):
    """
    Simulate sequential closures. At each stage, close one edge from the
    currently shortest route, provided a longer alternative remains.
    DQN is rerun from the same origin to destination after each closure.
    """
    blocked = []
    stages = []

    for stage_number in range(4):
        # Find a new closure that preserves reachability.
        try:
            (
                candidate,
                current_shortest,
                before_distance,
                _,
                after_distance,
            ) = find_detour_closure(
                base_graph,
                start,
                destination,
                already_blocked=blocked,
            )
        except RuntimeError as error:
            print(
                f"\nNo further suitable closure found at stage "
                f"{stage_number}: {error}"
            )
            print(
                f"Keeping {len(stages)} successful dynamic stage(s)."
            )
            break

        blocked.append(candidate)

        result = router.find_route(
            start, destination,
            closure_rate=0.0,
            blocked_edges=blocked,
            seed=SEED,
        )

        if not result["success"]:
            print(
                f"Dynamic stage {stage_number}: DQN failed "
                f"({result['reason']}); stopping sequence."
            )
            break

        stage_graph = router.env.routing_graph.copy()
        stages.append({
            "stage": stage_number,
            "blocked_edges": list(blocked),
            "newly_blocked_edge": candidate,
            "path": result["path"],
            "distance_m": result["distance_m"],
            "shortest_distance_m": result["shortest_path_distance_m"],
            "stretch": result["route_stretch"],
            "graph": stage_graph,
        })

        print(
            f"Dynamic stage {stage_number}: "
            f"{len(blocked)} blocked edge(s), "
            f"DQN distance {result['distance_m']:.2f} m"
        )

    if not stages:
        raise RuntimeError("No successful dynamic-navigation stage was produced.")

    fig, axes = plt.subplots(2, 2, figsize=(15, 13))
    axes = axes.ravel()

    for i, ax in enumerate(axes):
        if i >= len(stages):
            ax.axis("off")
            continue

        stage = stages[i]
        graph = stage["graph"]
        path = stage["path"]

        ax.add_collection(LineCollection(
            edge_segments(graph),
            colors="0.58", linewidths=0.55, alpha=0.38,
        ))
        add_route(
            ax, path, "tab:green",
            "DQN route", 2.8, "-", 8
        )

        # Show all accumulated closures.
        for edge in stage["blocked_edges"]:
            add_blocked_edge(ax, edge, "Blocked road")

        add_endpoints(ax, start, destination)
        set_map_extent(ax, [start, destination] + path, 0.11)

        ax.set_title(
            f"Stage {stage['stage']}: {len(stage['blocked_edges'])} closure(s)\n"
            f"Distance {stage['distance_m']:.1f} m | "
            f"Stretch {stage['stretch']:.3f}",
            fontsize=11,
        )
        ax.set_xlabel("Easting (metres)")
        ax.set_ylabel("Northing (metres)")
        ax.grid(True, alpha=0.16)

    handles = [
        Line2D([0], [0], color="tab:green", linewidth=3, label="DQN route"),
        Line2D([0], [0], color="red", linewidth=3, linestyle=":", label="Blocked edge"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:blue",
               markeredgecolor="black", markersize=8, label="Start"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="tab:orange",
               markeredgecolor="black", markersize=12, label="Destination"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, framealpha=0.95)
    fig.suptitle(
        "Figure 5. Dynamic Navigation Under Sequential Road Closures",
        fontsize=15, y=0.99,
    )

    save_figure(fig, "05_dynamic_navigation_sequence.png")

    dynamic_rows = [
        {
            "stage": s["stage"],
            "number_of_blocked_edges": len(s["blocked_edges"]),
            "distance_m": s["distance_m"],
            "shortest_distance_m": s["shortest_distance_m"],
            "route_stretch": s["stretch"],
            "steps": len(s["path"]) - 1,
        }
        for s in stages
    ]
    return dynamic_rows


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("GDA ROAD NETWORK — COMPLETE VISUALIZATION SUITE")
    print("=" * 72)

    router = DQNRouter(max_steps=MAX_STEPS)

    try:
        env = router.env

        # Sample a reproducible origin-destination pair.
        env.reset(
            seed=SEED,
            options={"curriculum_level": CURRICULUM_LEVEL},
        )
        start = env.current_node
        destination = env.destination

        # Use the original largest-SCC graph for descriptive figures.
        base_graph = env.graph.subgraph(env.main_component).copy()

        print("\nStudy graph statistics")
        print("Nodes:", base_graph.number_of_nodes())
        print("Directed edges:", base_graph.number_of_edges())
        print("Start:", start)
        print("Destination:", destination)

        # Figure 1 and Figure 2.
        figure_01_road_overview(base_graph)
        figure_02_graph_structure(base_graph)

        # Find one closure that forces a detour but keeps the OD reachable.
        blocked_edge, original_path, original_distance, _, alt_distance = (
            find_detour_closure(base_graph, start, destination)
        )
        print("\nForced closure:", blocked_edge)
        print(f"Original shortest distance: {original_distance:.2f} m")
        print(f"Alternative shortest distance: {alt_distance:.2f} m")

        # Figure 3.
        comparison_rows, _, _, _, _ = figure_03_algorithm_comparison(
            base_graph, env, router, start, destination, blocked_edge
        )

        # Figure 4.
        forced_result = figure_04_forced_closure(
            router, start, destination, blocked_edge
        )

        # Figure 5.
        dynamic_rows = figure_05_dynamic_sequence(
            router, start, destination, base_graph
        )

        # Consolidated CSV metrics.
        all_rows = []
        for row in comparison_rows:
            all_rows.append({
                "figure": "algorithm_comparison",
                **row,
            })

        all_rows.append({
            "figure": "forced_closure",
            "algorithm": "Loop-Aware Double DQN",
            "success": forced_result["success"],
            "distance_m": forced_result["distance_m"],
            "steps": forced_result["steps"],
            "stretch_vs_astar": forced_result["route_stretch"],
            "reason": forced_result["reason"],
        })

        for row in dynamic_rows:
            all_rows.append({
                "figure": "dynamic_navigation",
                "algorithm": f"DQN stage {row['stage']}",
                "success": True,
                "distance_m": row["distance_m"],
                "steps": row["steps"],
                "stretch_vs_astar": row["route_stretch"],
                "reason": f"{row['number_of_blocked_edges']} blocked edge(s)",
            })

        metrics_file = OUTPUT_DIR / "visualization_route_metrics.csv"
        pd.DataFrame(all_rows).to_csv(metrics_file, index=False)

        print("\n" + "=" * 72)
        print("VISUALIZATION COMPLETE")
        print("=" * 72)
        print("Generated figures:")
        for filename in [
            "01_road_network_overview.png",
            "02_road_network_graph.png",
            "03_algorithm_route_comparison.png",
            "04_forced_road_closure.png",
            "05_dynamic_navigation_sequence.png",
        ]:
            print(" -", OUTPUT_DIR / filename)

        print("\nMetrics:", metrics_file)
        print("\nRoad class counts:", OUTPUT_DIR / "road_class_counts.csv")

    finally:
        router.close()


if __name__ == "__main__":
    main()
