from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ai.dqn_router import DQNRouter
from ai.navigation_simulator import NavigationSimulator


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPISODES = 20
SEED = 42
SPEED_KMH = 30
MAX_DQN_STEPS = 300
MAX_SIMULATION_TIME = 1800

SCENARIOS = {

    "Normal Navigation": {
        "traffic": False,
        "traffic_routing": False,
        "blockages": 0
    },

    "Dynamic Road Closure": {
        "traffic": False,
        "traffic_routing": False,
        "blockages": 1
    },

    "Congested Navigation": {
        "traffic": True,
        "traffic_routing": False,
        "blockages": 0
    },

    "Intelligent Navigation": {
        "traffic": True,
        "traffic_routing": True,
        "blockages": 0
    },

    "Complex Environment": {
        "traffic": True,
        "traffic_routing": True,
        "blockages": 3
    }
}


# ============================================================
# GENERATE REPRODUCIBLE TEST JOURNEYS
# ============================================================

def generate_test_journeys(router):

    rng = random.Random(SEED)

    nodes = sorted(
        router.env.main_component
    )

    return [
        tuple(rng.sample(nodes, 2))
        for _ in range(EPISODES)
    ]


# ============================================================
# EVALUATE ONE JOURNEY
# ============================================================

def evaluate_journey(
    router,
    start,
    destination,
    scenario_name,
    config,
    episode
):

    random.seed(SEED + episode)
    np.random.seed(SEED + episode)

    simulator = NavigationSimulator(
        router=router,
        speed_kmh=SPEED_KMH,
        max_steps=MAX_DQN_STEPS,
        allow_fallback=True
    )

    simulator.traffic_manager.reset()

    if config["traffic"]:

        simulator.traffic_manager.generate_traffic(
            "Peak Hours"
        )

    simulator.traffic_routing_enabled = (
        config["traffic_routing"]
    )

    simulator.traffic_check_interval = 30.0
    simulator.traffic_reroute_cooldown = 60.0

    started = time.perf_counter()

    simulator.start_navigation(
        start,
        destination
    )

    next_blockage_time = 0.0

    simulation_steps = 0

    # --------------------------------------------------------
    # AUTONOMOUS SIMULATION
    # --------------------------------------------------------

    while (
        simulator.status == "Navigating"
        and simulator.elapsed_time < MAX_SIMULATION_TIME
        and simulation_steps < MAX_SIMULATION_TIME
    ):

        original_distance = max(
            simulator.original_distance,
            1.0
        )

        progress = (
            simulator.distance_travelled
            / original_distance
        )

        # Introduce the first blockage after approximately
        # 25% of the original route distance is travelled.

        if (
            config["blockages"] > 0
            and simulator.automatic_blockage_count
            < config["blockages"]
            and progress >= 0.25
            and simulator.elapsed_time
            >= next_blockage_time
        ):

            generated = (
                simulator.generate_random_blockage(
                    minimum_lookahead=1,
                    maximum_lookahead=8,
                    both_directions=False
                )
            )

            if generated:

                next_blockage_time = (
                    simulator.elapsed_time + 45.0
                )

        simulator.advance(
            delta_seconds=1.0
        )

        simulation_steps += 1

    runtime = (
        time.perf_counter() - started
    )

    metrics = simulator.get_metrics()

    status = metrics["status"]

    if status == "Navigating":
        status = "Timeout"

    success = status == "Arrived"

    # --------------------------------------------------------
    # RECORD JOURNEY PERFORMANCE
    # --------------------------------------------------------

    return {

        "episode": episode,

        "scenario": scenario_name,

        "start": str(start),

        "destination": str(destination),

        "success": success,

        "status": status,

        "final_algorithm": metrics["algorithm"],

        "original_distance_m":
            metrics["original_distance_m"],

        "distance_travelled_m":
            metrics["distance_travelled_m"],

        "additional_distance_m":
            metrics["additional_distance_m"]
            if success else None,

        "journey_time_sec":
            metrics["elapsed_time_sec"],

        "execution_time_sec":
            round(runtime, 4),

        "reroute_count":
            metrics["reroute_count"],

        "traffic_evaluations":
            metrics["traffic_evaluation_count"],

        "traffic_reroutes":
            metrics["traffic_reroute_count"],

        "estimated_time_saved_sec":
            metrics["estimated_time_saved_sec"],

        "requested_blockages":
            config["blockages"],

        "automatic_blockages":
            metrics["automatic_blockage_count"],

        "blocked_edges":
            metrics["blocked_edges"],

        "dqn_success_count":
            metrics["dqn_success_count"],

        "dqn_failure_count":
            metrics["dqn_failure_count"],

        "fallback_count":
            metrics["fallback_count"],

        "revisited_nodes":
            metrics["revisited_nodes"],

        "decision_count":
            metrics.get("decision_count", 0)
    }


# ============================================================
# GENERATE EVALUATION SUMMARY
# ============================================================

def generate_summary(results):

    rows = []

    for scenario, group in results.groupby(
        "scenario",
        sort=False
    ):

        successful = group[group["success"]]

        dqn_attempts = (
            group["dqn_success_count"].sum()
            + group["dqn_failure_count"].sum()
        )

        rows.append({

            "scenario": scenario,

            "episodes": len(group),

            "successful_journeys": len(successful),

            "success_rate_pct":
                group["success"].mean() * 100,

            "avg_successful_distance_m":
                successful["distance_travelled_m"].mean(),

            "avg_successful_journey_time_sec":
                successful["journey_time_sec"].mean(),

            "avg_execution_time_sec":
                group["execution_time_sec"].mean(),

            "avg_reroutes":
                group["reroute_count"].mean(),

            "avg_traffic_reroutes":
                group["traffic_reroutes"].mean(),

            "avg_blockages":
                group["automatic_blockages"].mean(),

            "avg_estimated_time_saved_sec":
                group["estimated_time_saved_sec"].mean(),

            "dqn_planning_success_rate_pct":
                (
                    group["dqn_success_count"].sum()
                    / dqn_attempts * 100
                )
                if dqn_attempts > 0
                else None,

            "avg_revisited_nodes":
                group["revisited_nodes"].mean(),

            "journeys_using_fallback_pct":
                (
                    group["fallback_count"] > 0
                ).mean() * 100,

            "avg_decisions":
                group["decision_count"].mean()
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "GDA + AI — AUTONOMOUS NAVIGATION AGENT EVALUATION"
    )

    print("=" * 75)

    router = DQNRouter()

    records = []

    try:

        journeys = generate_test_journeys(
            router
        )

        print(
            f"Scenarios: {len(SCENARIOS)}"
        )

        print(
            f"Episodes per scenario: {EPISODES}"
        )

        print(
            f"Total journeys: "
            f"{EPISODES * len(SCENARIOS)}"
        )

        for scenario_name, config in SCENARIOS.items():

            print("\n" + "=" * 60)

            print(
                f"SCENARIO: {scenario_name}"
            )

            print("=" * 60)

            for episode, (start, destination) in enumerate(
                journeys,
                start=1
            ):

                result = evaluate_journey(
                    router=router,
                    start=start,
                    destination=destination,
                    scenario_name=scenario_name,
                    config=config,
                    episode=episode
                )

                records.append(result)

                print(
                    f"Episode {episode:02d}/{EPISODES} | "
                    f"Status: {result['status']} | "
                    f"Distance: "
                    f"{result['distance_travelled_m']:.2f} m | "
                    f"Reroutes: {result['reroute_count']} | "
                    f"Decisions: {result['decision_count']}"
                )

    finally:

        router.close()

        # Preserve completed results even if a later test fails.
        if records:

            results = pd.DataFrame(records)

            results.to_csv(
                OUTPUT_DIR / "agent_evaluation_results.csv",
                index=False
            )

            summary = generate_summary(results)

            summary.to_csv(
                OUTPUT_DIR / "agent_evaluation_summary.csv",
                index=False
            )

    if records:

        print("\n" + "=" * 75)

        print("AGENT EVALUATION SUMMARY")

        print("=" * 75)

        print(
            summary.round(3).to_string(index=False)
        )

        print("\nSaved results:")

        print(
            OUTPUT_DIR / "agent_evaluation_results.csv"
        )

        print(
            OUTPUT_DIR / "agent_evaluation_summary.csv"
        )


if __name__ == "__main__":

    main()