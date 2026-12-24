"""
Visual comparison of A*, Utility Router, and Loop-Aware Double DQN.

Run from the project root:
    python visualization/compare_routes.py

Or from the visualization directory:
    python compare_routes.py

Outputs:
    output/route_comparison.png
    output/route_comparison_metrics.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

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


def path_distance(graph: nx.DiGraph, path: list) -> float:
    """Sum directed edge weights (metres) along a path."""
    total = 0.0
    for u, v in zip(path[:-1], path[1:]):
        data = graph.get_edge_data(u, v)
        if data is None:
            raise ValueError(f"Path contains missing edge: {u!r} -> {v!r}")
        total += float(data["weight"])
    return total


def find_detour_closure(graph: nx.DiGraph, start, destination):
    """
    Find an edge on the original shortest path whose removal leaves
    a reachable but longer alternative route.
    """
    original_path = nx.shortest_path(
        graph, start, destination, weight="weight"
    )
    original_distance = path_distance(graph, original_path)

    # Prefer a closure around the middle of the route.
    candidate_indices = sorted(
        range(1, len(original_path) - 1),
        key=lambda i: abs(i - len(original_path) / 2),
    )

    for i in candidate_indices:
        edge = (original_path[i], original_path[i + 1])
        test_graph = graph.copy()
        test_graph.remove_edge(*edge)

        try:
            alternative_path = nx.shortest_path(
                test_graph, start, destination, weight="weight"
            )
            alternative_distance = path_distance(
                test_graph, alternative_path
            )
        except nx.NetworkXNoPath:
            continue

        if alternative_distance > original_distance + 1.0:
            return (
                original_path,
                original_distance,
                edge,
                alternative_path,
                alternative_distance,
            )

    raise RuntimeError(
        "Could not find a single-edge closure that forces a longer "
        "alternative route for the selected origin-destination pair."
    )


def edge_segments(graph: nx.DiGraph):
    """Return projected-coordinate line segments for all graph edges."""
    segments = []
    for u, v in graph.edges():
        if (
            isinstance(u, (tuple, list))
            and isinstance(v, (tuple, list))
            and len(u) >= 2
            and len(v) >= 2
        ):
            segments.append([(float(u[0]), float(u[1])),
                             (float(v[0]), float(v[1]))])
    return segments


def path_segments(path: list):
    return [
        [(float(u[0]), float(u[1])), (float(v[0]), float(v[1]))]
        for u, v in zip(path[:-1], path[1:])
    ]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("ROUTE VISUALIZATION: A* vs UTILITY vs LOOP-AWARE DOUBLE DQN")
    print("=" * 68)

    # Use one reproducible OD pair from the project's existing environment.
    selector_env = RoadNavigationEnv(max_steps=MAX_STEPS)
    try:
        selector_env.reset(
            seed=SEED,
            options={"curriculum_level": CURRICULUM_LEVEL},
        )
        start = selector_env.current_node
        destination = selector_env.destination
        original_graph = selector_env.routing_graph.copy()
    finally:
        selector_env.close()

    print("\nStart:", start)
    print("Destination:", destination)

    (
        original_path,
        original_distance,
        blocked_edge,
        expected_alternative_path,
        expected_alternative_distance,
    ) = find_detour_closure(original_graph, start, destination)

    print("\nSelected forced closure:", blocked_edge)
    print(f"Original shortest distance: {original_distance:.2f} m")
    print(
        "Shortest distance after closure: "
        f"{expected_alternative_distance:.2f} m"
    )

    # DQNRouter applies the closure and generates its route.
    router = DQNRouter(max_steps=MAX_STEPS)
    try:
        dqn_result = router.find_route(
            start=start,
            destination=destination,
            closure_rate=0.0,
            blocked_edges=[blocked_edge],
            seed=SEED,
        )

        if not dqn_result["success"]:
            raise RuntimeError(
                f"DQN did not complete the route: {dqn_result['reason']}"
            )

        closure_graph = router.env.routing_graph.copy()

        # A* baseline on the exact same closure-filtered graph.
        astar_path = nx.astar_path(
            closure_graph,
            start,
            destination,
            heuristic=lambda a, b: (
                (float(a[0]) - float(b[0])) ** 2
                + (float(a[1]) - float(b[1])) ** 2
            ) ** 0.5,
            weight="weight",
        )
        astar_distance = path_distance(closure_graph, astar_path)

        # Utility Router uses the same graph and reachability-aware
        # neighbor provider used by the comparison experiment.
        utility_router = UtilityRouter(closure_graph)

        # Compute reachability on this exact closure-filtered graph.
        # Do not reuse the environment's bound available_neighbors method:
        # it depends on mutable environment state and can become out of sync
        # with a copied graph used by the comparison.
        distance_to_goal = nx.single_source_dijkstra_path_length(
            closure_graph.reverse(copy=False),
            destination,
            weight="weight",
        )

        def utility_neighbors(node):
            return sorted(
                neighbor
                for neighbor in closure_graph.successors(node)
                if neighbor in distance_to_goal
            )

        utility_result = utility_router.find_route(
            start=start,
            destination=destination,
            neighbor_provider=utility_neighbors,
            max_steps=MAX_STEPS,
        )

        print(
            "Utility Router status:",
            utility_result.success,
            "| reason:",
            utility_result.reason,
            "| steps:",
            utility_result.steps,
        )

        utility_path = (
            utility_result.path if utility_result.success else []
        )
        utility_distance = (
            path_distance(closure_graph, utility_path)
            if utility_path else None
        )

        dqn_path = dqn_result["path"]
        dqn_distance = float(dqn_result["distance_m"])

        # Confirm all paths use valid edges in the closure-filtered graph.
        route_data = [
            ("A*", astar_path, astar_distance),
            ("Utility", utility_path, utility_distance),
            ("Double DQN", dqn_path, dqn_distance),
        ]

        rows = []
        for name, path, distance in route_data:
            valid = bool(path) and all(
                closure_graph.has_edge(u, v)
                for u, v in zip(path[:-1], path[1:])
            )
            rows.append({
                "algorithm": name,
                "success": bool(path),
                "distance_m": distance,
                "steps": max(len(path) - 1, 0) if path else 0,
                "stretch_vs_astar": (
                    distance / astar_distance
                    if distance is not None and astar_distance > 0
                    else None
                ),
                "valid_on_closure_graph": valid,
            })

        metrics_path = OUTPUT_DIR / "route_comparison_metrics.csv"
        pd.DataFrame(rows).to_csv(metrics_path, index=False)

        # Build the route comparison map.
        fig, ax = plt.subplots(figsize=(13, 11))

        # Base road network.
        base_segments = edge_segments(closure_graph)
        ax.add_collection(
            LineCollection(
                base_segments,
                linewidths=0.65,
                alpha=0.55,
                label="Available road network",
            )
        )

        # Draw each algorithm's route.
        route_styles = [
            ("A*", astar_path, "tab:blue", 3.0, "-"),
            ("Utility", utility_path, "tab:orange", 2.7, "--"),
            ("Double DQN", dqn_path, "tab:green", 3.0, "-."),
        ]

        for label, path, color, width, linestyle in route_styles:
            if path:
                ax.add_collection(
                    LineCollection(
                        path_segments(path),
                        colors=color,
                        linewidths=width,
                        linestyles=linestyle,
                        zorder=5,
                    )
                )

        # Mark the deliberately blocked directed edge.
        bu, bv = blocked_edge
        ax.plot(
            [bu[0], bv[0]],
            [bu[1], bv[1]],
            color="red",
            linewidth=4.0,
            linestyle=":",
            zorder=8,
        )

        # Start and destination markers.
        ax.scatter(
            [start[0]], [start[1]],
            marker="o", s=120, zorder=10,
            edgecolors="black", label="Start",
        )
        ax.scatter(
            [destination[0]], [destination[1]],
            marker="*", s=190, zorder=10,
            edgecolors="black", label="Destination",
        )

        # Focus the map on the routes, with a margin.
        plotted_points = [start, destination]
        for _, path, _ in route_data:
            plotted_points.extend(path)

        xs = [float(p[0]) for p in plotted_points]
        ys = [float(p[1]) for p in plotted_points]
        span_x = max(max(xs) - min(xs), 100.0)
        span_y = max(max(ys) - min(ys), 100.0)
        margin_x = span_x * 0.12
        margin_y = span_y * 0.12

        ax.set_xlim(min(xs) - margin_x, max(xs) + margin_x)
        ax.set_ylim(min(ys) - margin_y, max(ys) + margin_y)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Easting (metres) — EPSG:32643")
        ax.set_ylabel("Northing (metres) — EPSG:32643")
        ax.set_title(
            "Alternative Route Comparison Under a Forced Road Closure",
            fontsize=14,
            pad=14,
        )
        ax.grid(True, alpha=0.2)

        legend_handles = [
            Line2D([0], [0], color="0.55", linewidth=1.2,
                   label="Available road network"),
            Line2D([0], [0], color="tab:blue", linewidth=3,
                   linestyle="-", label="A*"),
            Line2D([0], [0], color="tab:orange", linewidth=3,
                   linestyle="--", label="Utility"),
            Line2D([0], [0], color="tab:green", linewidth=3,
                   linestyle="-.", label="Loop-Aware Double DQN"),
            Line2D([0], [0], color="red", linewidth=3,
                   linestyle=":", label="Blocked directed edge"),
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="tab:blue", markeredgecolor="black",
                   markersize=9, label="Start"),
            Line2D([0], [0], marker="*", color="w",
                   markerfacecolor="tab:orange", markeredgecolor="black",
                   markersize=13, label="Destination"),
        ]
        ax.legend(handles=legend_handles, loc="best", framealpha=0.95)

        fig.tight_layout()
        map_path = OUTPUT_DIR / "route_comparison.png"
        fig.savefig(map_path, dpi=220, bbox_inches="tight")
        plt.close(fig)

        print("\n========== ROUTE METRICS ==========")
        print(pd.DataFrame(rows).to_string(index=False))
        print("\nDQN route reason:", dqn_result["reason"])
        print("Blocked edge used by DQN:", any(
            (u, v) == blocked_edge
            for u, v in zip(dqn_path[:-1], dqn_path[1:])
        ))
        print("\nSaved map:", map_path)
        print("Saved metrics:", metrics_path)

    finally:
        router.close()


if __name__ == "__main__":
    main()
