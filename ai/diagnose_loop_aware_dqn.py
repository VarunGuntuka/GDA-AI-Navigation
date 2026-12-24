"""
DQN Failure Diagnostic
----------------------

Diagnoses the trained loop-aware Double DQN model without training or modifying it.

Records:
1. Every movement made by DQN.
2. Q-values for all available actions.
3. Selected neighbour and best shortest-distance neighbour.
4. Remaining shortest road distance before and after movement.
5. Revisited intersections and immediate backtracking.
6. Episode-level success and failure statistics.

This script DOES NOT train or modify the model.

Run from project root:
    python ai/diagnose_dqn.py

Run from ai directory:
    python diagnose_dqn.py
"""

from __future__ import annotations

import sys
import json
import random
import time

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch


# ============================================================
# 1. PROJECT PATHS
# ============================================================

AI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AI_DIR.parent

if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

from navigation_env import RoadNavigationEnv
from dqn_agent import DQNAgent


MODEL_PATH = AI_DIR / "models" / "loop_aware_double_dqn.pth"

OUTPUT_DIR = PROJECT_ROOT / "output"

STEP_CSV = OUTPUT_DIR / "loop_aware_step_diagnostics.csv"
EPISODE_CSV = OUTPUT_DIR / "loop_aware_episode_diagnostics.csv"
SUMMARY_CSV = OUTPUT_DIR / "loop_aware_diagnostic_summary.csv"


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

CLOSURE_RATES = [0.0, 0.005, 0.01, 0.02]

EPISODES_PER_RATE = 25

CURRICULUM_LEVEL = 3

MAX_STEPS = 300

BASE_SEED = 20261101

# If True, save Q-values for every available action as JSON.
# Recommended: True for detailed diagnosis.
SAVE_ALL_Q_VALUES = True


# ============================================================
# 3. DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def node_to_string(node):
    """Convert a graph node into a CSV-friendly string."""
    return repr(node)


def get_q_values(agent, state):
    """
    Get raw Q-values from the trained policy network.

    No exploration is used.
    No model parameters are modified.
    """

    state = np.asarray(state, dtype=np.float32)

    state_tensor = torch.as_tensor(
        state,
        dtype=torch.float32,
        device=next(agent.policy_network.parameters()).device
    ).unsqueeze(0)

    with torch.no_grad():
        q_values = agent.policy_network(state_tensor)

    return q_values.squeeze(0).detach().cpu().numpy()


def get_edge_distance(graph, u, v):
    """Return the edge weight in metres."""

    edge_data = graph.get_edge_data(u, v)

    if edge_data is None:
        raise ValueError(
            f"Missing edge: {u!r} -> {v!r}"
        )

    return float(edge_data["weight"])


def safe_mean(values):
    """Calculate a mean safely."""
    values = list(values)

    if not values:
        return np.nan

    return float(np.mean(values))


# ============================================================
# 5. LOAD TRAINED DQN
# ============================================================

def load_agent(env):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"\nDQN checkpoint not found:\n{MODEL_PATH}"
        )

    agent = DQNAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n
    )

    # The loop-aware environment uses a 49-feature observation.
    # This assertion prevents accidentally diagnosing the old checkpoint.
    if env.observation_space.shape[0] != 49:
        raise RuntimeError(
            "Unexpected environment observation size: "
            f"{env.observation_space.shape[0]}. Expected 49."
        )

    agent.load(
        str(MODEL_PATH),
        load_optimizer=False
    )

    # Deterministic evaluation.
    agent.epsilon = 0.0

    agent.policy_network.eval()
    agent.target_network.eval()

    print("\nDQN checkpoint loaded successfully.")

    print(
        "Policy network device:",
        next(agent.policy_network.parameters()).device
    )

    print("Exploration epsilon:", agent.epsilon)

    return agent


# ============================================================
# 6. RUN ONE DIAGNOSTIC EPISODE
# ============================================================

def diagnose_episode(
    env,
    agent,
    closure_rate,
    episode_number,
    seed
):

    state, reset_info = env.reset(
        seed=seed,
        options={
            "curriculum_level": CURRICULUM_LEVEL,
            "closure_rate": closure_rate
        }
    )

    start = reset_info["start"]
    destination = reset_info["destination"]

    current_node = start

    # Track every visited node.
    visit_counts = Counter()
    visit_counts[start] = 1

    path = [start]

    step_records = []

    total_distance = 0.0

    immediate_backtracks = 0

    repeated_movements = 0

    progress_increases = 0

    selected_best_count = 0

    q_ranking_count = 0

    reason = "step_limit"

    success = False

    started = time.perf_counter()

    for step_number in range(1, MAX_STEPS + 1):

        # ----------------------------------------------------
        # A. GET CURRENT STATE INFORMATION
        # ----------------------------------------------------

        neighbors = env.available_neighbors(current_node)

        action_mask = env.action_masks()

        if not neighbors or not np.any(action_mask):

            reason = "no_valid_action"
            break

        current_road_distance = float(
            env.distance_to_goal[current_node]
        )

        previous_node = current_node

        # ----------------------------------------------------
        # B. GET Q-VALUES
        # ----------------------------------------------------

        q_values = get_q_values(agent, state)

        valid_action_indices = np.flatnonzero(action_mask)

        if len(valid_action_indices) != len(neighbors):

            raise RuntimeError(
                "Mismatch between available neighbours "
                "and valid action mask."
            )

        valid_q_values = q_values[valid_action_indices]

        # ----------------------------------------------------
        # C. SELECT ACTION
        # ----------------------------------------------------

        action = agent.select_action(
            state,
            action_mask
        )

        if action >= len(neighbors):

            reason = "invalid_action_index"
            break

        selected_neighbor = neighbors[action]

        selected_q_value = float(q_values[action])

        # ----------------------------------------------------
        # D. FIND BEST NEIGHBOUR USING SHORTEST ROAD DISTANCE
        # ----------------------------------------------------

        neighbor_distances = {
            neighbor: float(env.distance_to_goal[neighbor])
            for neighbor in neighbors
        }

        best_neighbor = min(
            neighbor_distances,
            key=neighbor_distances.get
        )

        best_remaining_distance = neighbor_distances[
            best_neighbor
        ]

        selected_remaining_distance = neighbor_distances[
            selected_neighbor
        ]

        selected_is_best = np.isclose(
            selected_remaining_distance,
            best_remaining_distance,
            rtol=1e-6,
            atol=1e-6
        )

        if selected_is_best:
            selected_best_count += 1

        # ----------------------------------------------------
        # E. Q-VALUE RANKING
        # ----------------------------------------------------

        best_q_action = int(
            np.argmax(
                np.where(
                    action_mask,
                    q_values,
                    -np.inf
                )
            )
        )

        q_rank = (
            1
            + int(
                np.sum(
                    valid_q_values > selected_q_value
                )
            )
        )

        if action == best_q_action:
            q_ranking_count += 1

        # ----------------------------------------------------
        # F. VISIT AND BACKTRACK INFORMATION
        # ----------------------------------------------------

        selected_visit_count_before = visit_counts[
            selected_neighbor
        ]

        is_revisit = selected_visit_count_before > 0

        is_immediate_backtrack = (
            len(path) >= 2
            and selected_neighbor == path[-2]
        )

        if is_revisit:
            repeated_movements += 1

        if is_immediate_backtrack:
            immediate_backtracks += 1

        # ----------------------------------------------------
        # G. MOVE THE AGENT
        # ----------------------------------------------------

        edge_distance = get_edge_distance(
            env.routing_graph,
            current_node,
            selected_neighbor
        )

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        next_node = env.current_node

        next_road_distance = float(
            env.distance_to_goal[next_node]
        )

        distance_change = (
            next_road_distance - current_road_distance
        )

        # Positive value means the remaining shortest road
        # distance increased after the movement.
        if distance_change > 1e-6:
            progress_increases += 1

        total_distance += edge_distance

        current_node = next_node

        path.append(current_node)

        visit_counts[current_node] += 1

        # ----------------------------------------------------
        # H. SAVE STEP DIAGNOSTICS
        # ----------------------------------------------------

        q_values_json = None

        if SAVE_ALL_Q_VALUES:

            q_values_json = json.dumps([
                {
                    "action": int(index),
                    "neighbor": node_to_string(neighbors[index]),
                    "q_value": float(q_values[index]),
                    "remaining_road_distance_m": float(
                        neighbor_distances[neighbors[index]]
                    )
                }
                for index in range(len(neighbors))
            ])

        step_records.append({

            "closure_rate": closure_rate,

            "episode": episode_number,

            "seed": seed,

            "step": step_number,

            "current_node": node_to_string(previous_node),

            "selected_neighbor": node_to_string(
                selected_neighbor
            ),

            "destination": node_to_string(destination),

            "action": int(action),

            "selected_q_value": selected_q_value,

            "best_q_action": best_q_action,

            "q_rank": q_rank,

            "valid_action_count": len(neighbors),

            "best_neighbor": node_to_string(
                best_neighbor
            ),

            "selected_is_best_distance_neighbor": (
                selected_is_best
            ),

            "current_road_distance_m": (
                current_road_distance
            ),

            "selected_neighbor_road_distance_m": (
                selected_remaining_distance
            ),

            "best_neighbor_road_distance_m": (
                best_remaining_distance
            ),

            "next_road_distance_m": (
                next_road_distance
            ),

            "remaining_distance_change_m": (
                distance_change
            ),

            "edge_distance_m": edge_distance,

            "is_revisit": is_revisit,

            "visit_count_before": (
                selected_visit_count_before
            ),

            "is_immediate_backtrack": (
                is_immediate_backtrack
            ),

            "reward": float(reward),

            "total_distance_m": total_distance,

            "q_values": q_values_json

        })

        # ----------------------------------------------------
        # I. UPDATE STATE
        # ----------------------------------------------------

        state = next_state

        if terminated or current_node == destination:

            success = current_node == destination

            reason = (
                "success"
                if success
                else "terminated_before_destination"
            )

            break

        if truncated:

            reason = "environment_truncated"

            break

    # ========================================================
    # 7. EPISODE SUMMARY
    # ========================================================

    elapsed_time = time.perf_counter() - started

    unique_nodes = len(set(path))

    total_movements = len(path) - 1

    revisit_rate = (
        repeated_movements / total_movements
        if total_movements > 0
        else 0.0
    )

    best_neighbor_rate = (
        selected_best_count / total_movements
        if total_movements > 0
        else 0.0
    )

    q_ranking_rate = (
        q_ranking_count / total_movements
        if total_movements > 0
        else 0.0
    )

    episode_result = {

        "closure_rate": closure_rate,

        "episode": episode_number,

        "seed": seed,

        "start": node_to_string(start),

        "destination": node_to_string(destination),

        "success": success,

        "reason": reason,

        "shortest_path_distance_m": float(
            reset_info["shortest_path_distance"]
        ),

        "travelled_distance_m": total_distance,

        "steps": total_movements,

        "unique_nodes_visited": unique_nodes,

        "repeated_movements": repeated_movements,

        "revisit_rate": revisit_rate,

        "immediate_backtracks": immediate_backtracks,

        "remaining_distance_increases": progress_increases,

        "selected_best_distance_neighbor_count": (
            selected_best_count
        ),

        "best_distance_neighbor_rate": best_neighbor_rate,

        "selected_top_q_action_count": q_ranking_count,

        "top_q_action_rate": q_ranking_rate,

        "blocked_edge_count": reset_info.get(
            "blocked_edge_count", 0
        ),

        "curriculum_fallback": reset_info.get(
            "curriculum_fallback", False
        ),

        "runtime_seconds": elapsed_time,

        "path": json.dumps([
            node_to_string(node)
            for node in path
        ])

    }

    return step_records, episode_result


# ============================================================
# 8. GENERATE SUMMARY
# ============================================================

def create_summary(episode_df):

    rows = []

    for closure_rate, group in episode_df.groupby(
        "closure_rate"
    ):

        successful = group[group["success"] == True]

        failed = group[group["success"] == False]

        rows.append({

            "closure_rate": closure_rate,

            "episodes": len(group),

            "successes": int(group["success"].sum()),

            "failures": len(failed),

            "success_rate_pct": (
                group["success"].mean() * 100
            ),

            "average_steps": safe_mean(
                group["steps"]
            ),

            "average_distance_m": safe_mean(
                group["travelled_distance_m"]
            ),

            "average_success_distance_m": safe_mean(
                successful["travelled_distance_m"]
            ),

            "average_failed_partial_distance_m": safe_mean(
                failed["travelled_distance_m"]
            ),

            "average_revisit_rate": safe_mean(
                group["revisit_rate"]
            ),

            "average_immediate_backtracks": safe_mean(
                group["immediate_backtracks"]
            ),

            "average_distance_increases": safe_mean(
                group["remaining_distance_increases"]
            ),

            "best_neighbor_selection_rate": safe_mean(
                group["best_distance_neighbor_rate"]
            ),

            "top_q_action_rate": safe_mean(
                group["top_q_action_rate"]
            ),

            "average_unique_nodes": safe_mean(
                group["unique_nodes_visited"]
            ),

            "average_runtime_seconds": safe_mean(
                group["runtime_seconds"]
            )

        })

    return pd.DataFrame(rows)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("\n" + "=" * 75)
    print("LOOP-AWARE DQN DIAGNOSTIC")
    print("=" * 75)

    print("\nConfiguration:")

    print("Closure rates:", CLOSURE_RATES)

    print("Episodes per closure rate:", EPISODES_PER_RATE)

    print("Curriculum level:", CURRICULUM_LEVEL)

    print("Maximum steps:", MAX_STEPS)

    print("Checkpoint:", MODEL_PATH)

    print("Device:", DEVICE)

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"\nCheckpoint does not exist:\n{MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

    random.seed(BASE_SEED)

    np.random.seed(BASE_SEED)

    torch.manual_seed(BASE_SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(BASE_SEED)

    # --------------------------------------------------------
    # Initialize environment and agent
    # --------------------------------------------------------

    env = RoadNavigationEnv(
        max_steps=MAX_STEPS
    )

    agent = load_agent(env)

    print("\nEnvironment information:")

    print("Nodes:", env.graph.number_of_nodes())

    print("Directed edges:", env.graph.number_of_edges())

    print("Maximum actions:", env.action_space.n)

    print("Observation size:", env.observation_space.shape[0])

    # --------------------------------------------------------
    # Run diagnostic episodes
    # --------------------------------------------------------

    all_step_records = []

    all_episode_records = []

    total_episodes = (
        len(CLOSURE_RATES) * EPISODES_PER_RATE
    )

    completed_episodes = 0

    for closure_rate in CLOSURE_RATES:

        print("\n" + "-" * 75)

        print(
            f"CLOSURE RATE: {closure_rate * 100:.1f}%"
        )

        print("-" * 75)

        for episode in range(EPISODES_PER_RATE):

            seed = (
                BASE_SEED
                + int(closure_rate * 10000) * 1000
                + episode
            )

            step_records, episode_result = diagnose_episode(

                env=env,

                agent=agent,

                closure_rate=closure_rate,

                episode_number=episode + 1,

                seed=seed

            )

            all_step_records.extend(step_records)

            all_episode_records.append(episode_result)

            completed_episodes += 1

            print(

                f"Episode {episode + 1:02d}/"
                f"{EPISODES_PER_RATE} | "

                f"Success: {episode_result['success']} | "

                f"Steps: {episode_result['steps']} | "

                f"Distance: "
                f"{episode_result['travelled_distance_m']:.2f} m | "

                f"Revisits: "
                f"{episode_result['repeated_movements']} | "

                f"Reason: {episode_result['reason']}"

            )

        print(
            f"\nCompleted {completed_episodes}/"
            f"{total_episodes} episodes."
        )

    # --------------------------------------------------------
    # Save CSV files
    # --------------------------------------------------------

    step_df = pd.DataFrame(all_step_records)

    episode_df = pd.DataFrame(all_episode_records)

    summary_df = create_summary(episode_df)

    step_df.to_csv(
        STEP_CSV,
        index=False
    )

    episode_df.to_csv(
        EPISODE_CSV,
        index=False
    )

    summary_df.to_csv(
        SUMMARY_CSV,
        index=False
    )

    # --------------------------------------------------------
    # Print final results
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("LOOP-AWARE DQN DIAGNOSTIC SUMMARY")

    print("=" * 75)

    display_columns = [

        "closure_rate",

        "episodes",

        "success_rate_pct",

        "average_steps",

        "average_success_distance_m",

        "average_failed_partial_distance_m",

        "average_revisit_rate",

        "average_immediate_backtracks",

        "average_distance_increases",

        "best_neighbor_selection_rate",

        "top_q_action_rate"

    ]

    print(

        summary_df[display_columns].to_string(

            index=False,

            float_format="%.3f"

        )

    )

    print("\n" + "=" * 75)

    print("DIAGNOSTIC FILES SAVED")

    print("=" * 75)

    print("\nStep-level diagnostics:")

    print(STEP_CSV)

    print("\nEpisode-level diagnostics:")

    print(EPISODE_CSV)

    print("\nSummary:")

    print(SUMMARY_CSV)

    print("\nTotal episodes:", len(episode_df))

    print("Total recorded movements:", len(step_df))

    print("\nDiagnostic completed successfully.")

    env.close()


# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()