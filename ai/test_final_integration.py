from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx

from ai.dqn_router import DQNRouter
from ai.navigation_simulator import NavigationSimulator
from ai.agent_memory import AgentMemory


START = (787835.77, 1436336.24)

DESTINATION = (786949.98, 1437046.27)


def find_test_blockage(simulator):

    graph = simulator.active_graph()

    route = simulator.route

    for u, v in zip(
        route[:-1],
        route[1:]
    ):

        candidate = graph.copy()

        candidate.remove_edge(u, v)

        if nx.has_path(
            candidate,
            simulator.current_node,
            simulator.destination
        ):

            original_distance = (
                simulator.route_distance(route)
            )

            alternative_distance = (
                nx.shortest_path_length(
                    candidate,
                    simulator.current_node,
                    simulator.destination,
                    weight="weight"
                )
            )

            if alternative_distance > (
                original_distance + 0.01
            ):

                return (u, v)

    return None


def main():

    print("=" * 65)
    print("GDA + AI — FINAL SYSTEM INTEGRATION TEST")
    print("=" * 65)

    router = DQNRouter()

    try:

        simulator = NavigationSimulator(
            router=router,
            speed_kmh=30,
            max_steps=300,
            allow_fallback=True
        )

        with TemporaryDirectory() as directory:

            database_path = (
                Path(directory) / "test_memory.db"
            )

            memory = AgentMemory(database_path)

            # =================================================
            # TEST 1: INITIAL ROUTE GENERATION
            # =================================================

            assert simulator.start_navigation(
                START,
                DESTINATION
            ), "Initial route generation failed."

            assert simulator.validate_route(
                simulator.route,
                START
            ), "Initial route is invalid."

            print("[PASS] Initial route generation")

            # =================================================
            # TEST 2: DOUBLE DQN INFERENCE
            # =================================================

            assert simulator.dqn_success_count > 0

            print("[PASS] Double DQN inference")

            # =================================================
            # TEST 3: AUTONOMOUS REROUTING
            # =================================================

            blockage = find_test_blockage(
                simulator
            )

            assert blockage is not None, (
                "No suitable test blockage found."
            )

            assert simulator.add_blockage(
                blockage[0],
                blockage[1]
            ), "Autonomous rerouting failed."

            assert simulator.reroute_count > 0

            assert simulator.validate_route(
                simulator.route,
                simulator.current_node
            )

            assert blockage not in set(
                zip(
                    simulator.route[:-1],
                    simulator.route[1:]
                )
            )

            print("[PASS] Dynamic road closure handling")

            # =================================================
            # TEST 4: VEHICLE SIMULATION
            # =================================================

            for _ in range(1800):

                if simulator.status != "Navigating":
                    break

                simulator.advance(
                    delta_seconds=1.0
                )

            assert simulator.status == "Arrived", (
                "Vehicle failed to reach destination."
            )

            assert (
                simulator.current_node == DESTINATION
            )

            travelled_edges = set(
                zip(
                    simulator.travelled_path[:-1],
                    simulator.travelled_path[1:]
                )
            )

            assert blockage not in travelled_edges

            print("[PASS] Vehicle simulation and arrival")

            # =================================================
            # TEST 5: EXPLAINABLE AI
            # =================================================

            decisions = (
                simulator.get_decision_history()
            )

            assert len(decisions) > 0

            assert (
                simulator.get_latest_decision()
                is not None
            )

            print("[PASS] AI decision explanations")

            # =================================================
            # TEST 6: PERSISTENT MEMORY
            # =================================================

            assert memory.save_journey(
                journey_id="integration-test-001",
                simulator=simulator
            )

            stored = memory.get_journey(
                "integration-test-001"
            )

            assert stored is not None

            assert stored["status"] == "Arrived"

            assert stored["decisions"]

            print("[PASS] Journey memory storage")

            # =================================================
            # TEST 7: DUPLICATE PREVENTION
            # =================================================

            assert not memory.save_journey(
                journey_id="integration-test-001",
                simulator=simulator
            )

            assert (
                memory.get_summary()["total_journeys"]
                == 1
            )

            print("[PASS] Duplicate journey prevention")

            # =================================================
            # TEST 8: MEMORY PERSISTENCE
            # =================================================

            reopened_memory = AgentMemory(
                database_path
            )

            assert reopened_memory.get_journey(
                "integration-test-001"
            ) is not None

            print("[PASS] Persistent memory retrieval")

            # =================================================
            # TEST 9: FAILURE HANDLING
            # =================================================

            assert not simulator.start_navigation(
                (0.0, 0.0),
                DESTINATION
            )

            assert simulator.status == "Failed"

            assert memory.save_journey(
                journey_id="integration-test-002",
                simulator=simulator
            )

            print("[PASS] Failure detection and storage")

            # =================================================
            # TEST 10: MEMORY ANALYTICS
            # =================================================

            summary = memory.get_summary()

            assert summary["total_journeys"] == 2

            assert summary["successful_journeys"] == 1

            assert summary["failed_journeys"] == 1

            assert summary["success_rate_pct"] == 50.0

            print("[PASS] Historical memory analytics")

            print("\n" + "=" * 65)

            print("ALL 10 INTEGRATION TESTS PASSED")

            print("=" * 65)

    finally:

        router.close()


if __name__ == "__main__":

    main()