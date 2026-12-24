"""
Fair comparison of A*, Utility-based routing, and Double DQN.

Run from the project root:
    python ai/evaluate_navigation.py

Or from the ai directory:
    python evaluate_navigation.py

All three algorithms are evaluated on the SAME directed, closure-filtered
routing graph and the SAME start/destination pair for each episode.

Methodology notes:
- All route distances use the graph edge attribute `weight` (metres).
- Failed attempts retain partial travelled distance in the episode CSV;
  successful-route averages include successful episodes only.
- A* computes a complete path and is not capped at 300 movements; Utility
  and DQN are capped at 300 movements.
- Utility and DQN use env.available_neighbors(), which filters neighbors
  using destination reachability. A* searches the routing graph directly.
- DQN observations include shortest-road-distance-to-goal features that
  are not directly part of the Utility score.
- Runtime excludes model loading and UtilityRouter construction. It measures
  A* search, Utility route selection, or DQN inference/environment stepping.

Outputs:
    output/navigation_algorithm_comparison.csv
    output/navigation_algorithm_summary.csv
    output/algorithm_success_rate.png
    output/algorithm_average_distance_successful.png
    output/algorithm_average_steps_successful.png
    output/algorithm_average_stretch.png
    output/algorithm_execution_time.png
"""

from __future__ import annotations

import sys
import time
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import torch

# ---------------------------------------------------------------------
# Path setup: supports running from project root OR from ai/
# ---------------------------------------------------------------------
AI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AI_DIR.parent

if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

from navigation_env import RoadNavigationEnv
from dqn_agent import DQNAgent
from utility_router import UtilityRouter


GRAPH_PATH = PROJECT_ROOT / "output" / "directed_navigation_graph.graphml"
MODEL_PATH = AI_DIR / "models" / "closure_aware_double_dqn.pth"
OUTPUT_DIR = PROJECT_ROOT / "output"

CLOSURE_RATES = [0.0, 0.005, 0.01, 0.02]
CURRICULUM_LEVEL = 3
EPISODES_PER_RATE = 25
MAX_EVALUATION_STEPS = 300
BASE_SEED = 20261101

# Match the dimensions used by the current navigation environment.
# The environment itself determines these values; they are read after init.


def euclidean_heuristic(node_a, node_b) -> float:
    """Admissible for projected metre coordinates when edge weights are lengths."""
    try:
        return float(np.hypot(
            float(node_a[0]) - float(node_b[0]),
            float(node_a[1]) - float(node_b[1]),
        ))
    except (TypeError, ValueError, IndexError):
        return 0.0


def edge_distance(graph: nx.DiGraph, u, v) -> float:
    """Return the common edge cost (metres) used by every algorithm."""
    data = graph.get_edge_data(u, v)
    if data is None:
        raise ValueError(f"Path contains missing edge: {u!r} -> {v!r}")

    if graph.is_multigraph():
        # The navigation environment currently converts the graph to DiGraph.
        # Keep this branch deterministic if a MultiDiGraph is ever supplied.
        attrs = min(data.values(), key=lambda item: float(item["weight"]))
    else:
        attrs = data

    if "weight" not in attrs:
        raise ValueError(f"Edge has no 'weight' attribute: {u!r} -> {v!r}")

    distance = float(attrs["weight"])
    if not np.isfinite(distance) or distance < 0:
        raise ValueError(f"Invalid edge weight for {u!r} -> {v!r}: {distance}")
    return distance


def path_distance(graph: nx.DiGraph, path: list) -> float:
    """Sum the same 'weight' edge attribute used by A*, Utility and DQN."""
    return sum(edge_distance(graph, u, v) for u, v in zip(path[:-1], path[1:]))


def run_astar(graph: nx.DiGraph, start, destination) -> dict:
    started = time.perf_counter()
    try:
        path = nx.astar_path(
            graph,
            start,
            destination,
            heuristic=euclidean_heuristic,
            weight="weight",
        )
        distance = path_distance(graph, path)
        return {
            "success": True,
            "distance_m": distance,
            "steps": len(path) - 1,
            "reason": "success",
            "runtime_seconds": time.perf_counter() - started,
            "path": path,
        }
    except (nx.NetworkXNoPath, nx.NodeNotFound, ValueError) as exc:
        return {
            "success": False,
            "distance_m": 0.0,
            "steps": 0,
            "reason": type(exc).__name__,
            "runtime_seconds": time.perf_counter() - started,
            "path": [],
        }


def run_utility(router, graph, env, start, destination) -> dict:
    # Router construction is deliberately excluded from routing runtime.
    started = time.perf_counter()
    result = router.find_route(
        start=start,
        destination=destination,
        neighbor_provider=env.available_neighbors,
        max_steps=MAX_EVALUATION_STEPS,
    )
    return {
        "success": result.success,
        # Keep partial travelled distance for failed attempts as well.
        "distance_m": float(result.distance),
        "steps": result.steps,
        "reason": result.reason,
        "runtime_seconds": time.perf_counter() - started,
        "path": result.path,
    }


def run_dqn(env, agent, start, destination, initial_state) -> dict:
    """Evaluate the agent in the environment's already-reset episode."""
    started = time.perf_counter()
    state = initial_state
    current = start
    path = [start]
    total_distance = 0.0
    reason = "step_limit"
    success = False

    agent.epsilon = 0.0
    agent.policy_network.eval()

    for _ in range(MAX_EVALUATION_STEPS):
        action_mask = env.action_masks()

        if not np.asarray(action_mask, dtype=bool).any():
            reason = "no_valid_action"
            break

        try:
            action = agent.select_action(state, action_mask)
            next_state, reward, terminated, truncated, info = env.step(action)
        except (ValueError, IndexError, RuntimeError) as exc:
            reason = f"agent_or_environment_error:{type(exc).__name__}"
            break

        next_node = env.current_node
        if next_node != current:
            edge_data = env.routing_graph.get_edge_data(current, next_node)
            if edge_data is None:
                reason = "selected_missing_edge"
                break
            total_distance += edge_distance(env.routing_graph, current, next_node)
            path.append(next_node)
            current = next_node

        state = next_state

        if terminated or current == destination:
            success = current == destination
            reason = "success" if success else "terminated_before_destination"
            break

        if truncated:
            reason = "environment_truncated"
            break

    return {
        "success": success,
        # Keep partial travelled distance for failed attempts as well.
        "distance_m": total_distance,
        "steps": len(path) - 1,
        "reason": reason,
        "runtime_seconds": time.perf_counter() - started,
        "path": path,
    }


def load_agent(env) -> DQNAgent:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Closure-aware DQN checkpoint not found:\n{MODEL_PATH}\n"
            "Train the closure-aware model first or update MODEL_PATH."
        )

    # Constructor arguments are inferred from the existing environment.
    agent = DQNAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
    )
    agent.load(str(MODEL_PATH), load_optimizer=False)
    agent.epsilon = 0.0
    agent.policy_network.eval()
    return agent


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (closure_rate, algorithm), group in results.groupby(
        ["closure_rate", "algorithm"], sort=True
    ):
        successful = group[group["success"] == True]
        total = len(group)
        rows.append({
            "closure_rate": closure_rate,
            "algorithm": algorithm,
            "episodes": total,
            "successes": int(group["success"].sum()),
            "failures": int(total - group["success"].sum()),
            "success_rate_pct": 100.0 * group["success"].mean() if total else 0.0,
            "avg_distance_success_m": (
                successful["distance_m"].mean() if not successful.empty else np.nan
            ),
            "avg_steps_success": (
                successful["steps"].mean() if not successful.empty else np.nan
            ),
            "avg_stretch_success": (
                successful["stretch"].mean() if not successful.empty else np.nan
            ),
            "avg_runtime_seconds": group["runtime_seconds"].mean(),
        })
    return pd.DataFrame(rows)


def create_plots(summary: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    charts = [
        ("success_rate_pct", "Success rate (%)", "algorithm_success_rate.png"),
        ("avg_distance_success_m", "Average successful route distance (m)",
         "algorithm_average_distance_successful.png"),
        ("avg_steps_success", "Average successful route steps",
         "algorithm_average_steps_successful.png"),
        ("avg_stretch_success", "Average successful route stretch (vs A*)",
         "algorithm_average_stretch.png"),
        ("avg_runtime_seconds", "Average execution time (seconds)",
         "algorithm_execution_time.png"),
    ]

    for column, ylabel, filename in charts:
        pivot = summary.pivot(
            index="closure_rate", columns="algorithm", values=column
        )
        ax = pivot.plot(kind="bar", figsize=(10, 6))
        ax.set_xlabel("Directed-edge closure rate")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " by closure rate")
        ax.set_xticklabels(
            [f"{rate * 100:.1f}%" for rate in pivot.index],
            rotation=0,
        )
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Algorithm")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=160)
        plt.close()


def main() -> None:
    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)
    torch.manual_seed(BASE_SEED)

    if not GRAPH_PATH.exists():
        raise FileNotFoundError(f"Navigation graph not found: {GRAPH_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("ROAD-NETWORK ROUTING ALGORITHM COMPARISON")
    print("=" * 72)
    print(f"Graph: {GRAPH_PATH}")
    print(f"DQN checkpoint: {MODEL_PATH}")
    print(f"Closure rates: {[f'{rate * 100:.1f}%' for rate in CLOSURE_RATES]}")
    print(f"Episodes per closure rate: {EPISODES_PER_RATE}")

    env = RoadNavigationEnv(max_steps=MAX_EVALUATION_STEPS)
    agent = load_agent(env)

    print(f"Nodes: {env.graph.number_of_nodes()}")
    print(f"Directed edges: {env.graph.number_of_edges()}")
    print(f"Observation size: {env.observation_space.shape[0]}")
    print(f"Action size: {env.action_space.n}")
    print(f"DQN device: {next(agent.policy_network.parameters()).device}")

    records = []

    for closure_rate in CLOSURE_RATES:
        print(f"\n--- Closure rate: {closure_rate * 100:.1f}% ---")

        for episode in range(EPISODES_PER_RATE):
            seed = BASE_SEED + int(closure_rate * 10000) * 1000 + episode

            # One reset defines the common test case. A*, Utility and DQN
            # all use this exact closure-filtered graph and OD pair.
            state, reset_info = env.reset(
                seed=seed,
                options={
                    "curriculum_level": CURRICULUM_LEVEL,
                    "closure_rate": closure_rate,
                },
            )

            start = reset_info["start"]
            destination = reset_info["destination"]
            routing_graph = env.routing_graph

            if start is None or destination is None:
                print(f"Episode {episode + 1}: skipped (missing OD pair)")
                continue

            # A* shortest-path baseline on the closure-filtered graph.
            astar_result = run_astar(routing_graph, start, destination)

            # Utility route uses the same graph and environment reachability
            # filter. It does not use shortest-path distance as a score.
            utility_router = UtilityRouter(routing_graph)
            utility_result = run_utility(
                utility_router, routing_graph, env, start, destination
            )

            # DQN is run last because env.step mutates the active episode.
            dqn_result = run_dqn(env, agent, start, destination, state)

            baseline_distance = (
                astar_result["distance_m"] if astar_result["success"] else np.nan
            )

            for algorithm, result in (
                ("A*", astar_result),
                ("Utility", utility_result),
                ("Double DQN", dqn_result),
            ):
                stretch = (
                    result["distance_m"] / baseline_distance
                    if result["success"]
                    and np.isfinite(baseline_distance)
                    and baseline_distance > 0
                    else np.nan
                )

                records.append({
                    "seed": seed,
                    "episode": episode + 1,
                    "closure_rate": closure_rate,
                    "blocked_edge_count": reset_info.get(
                        "blocked_edge_count", np.nan
                    ),
                    "start": repr(start),
                    "destination": repr(destination),
                    "algorithm": algorithm,
                    "success": bool(result["success"]),
                    "distance_m": result["distance_m"],
                    "steps": result["steps"],
                    "stretch": stretch,
                    "runtime_seconds": result["runtime_seconds"],
                    "reason": result["reason"],
                })

            if (episode + 1) % 5 == 0:
                print(
                    f"Episode {episode + 1}/{EPISODES_PER_RATE} completed "
                    f"(A*: {astar_result['success']}, "
                    f"Utility: {utility_result['success']}, "
                    f"DQN: {dqn_result['success']})"
                )

    results_df = pd.DataFrame(records)
    if results_df.empty:
        raise RuntimeError(
            "No evaluation episodes were recorded. Check environment reset output."
        )

    summary_df = summarize_results(results_df)

    results_path = OUTPUT_DIR / "navigation_algorithm_comparison.csv"
    summary_path = OUTPUT_DIR / "navigation_algorithm_summary.csv"

    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    create_plots(summary_df)

    print("\n" + "=" * 72)
    print("EVALUATION SUMMARY")
    print("=" * 72)
    display_columns = [
        "closure_rate",
        "algorithm",
        "episodes",
        "success_rate_pct",
        "avg_distance_success_m",
        "avg_steps_success",
        "avg_stretch_success",
        "avg_runtime_seconds",
    ]
    print(summary_df[display_columns].to_string(index=False, float_format="%.3f"))

    print("\nSaved outputs:")
    print(f"  {results_path}")
    print(f"  {summary_path}")
    for filename in [
        "algorithm_success_rate.png",
        "algorithm_average_distance_successful.png",
        "algorithm_average_steps_successful.png",
        "algorithm_average_stretch.png",
        "algorithm_execution_time.png",
    ]:
        print(f"  {OUTPUT_DIR / filename}")

    env.close()


if __name__ == "__main__":
    main()
