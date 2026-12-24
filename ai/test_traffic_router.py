
import math
import networkx as nx

from ai.traffic_manager import TrafficManager
from ai.traffic_router import TrafficAwareRouter


def main():

    graph = nx.DiGraph()

    start = (0, 0)
    node_a = (500, 0)
    node_b = (500, 500)
    destination = (1000, 0)

    # Shorter route with heavy traffic.
    graph.add_edge(start, node_a, weight=500)
    graph.add_edge(node_a, destination, weight=500)

    # Longer route with free-flow traffic.
    graph.add_edge(start, node_b, weight=750)
    graph.add_edge(node_b, destination, weight=750)

    traffic = TrafficManager(graph)

    traffic.set_condition(
        start, node_a, "Heavy"
    )

    traffic.set_condition(
        node_a, destination, "Heavy"
    )

    router = TrafficAwareRouter(
        graph=graph,
        traffic_manager=traffic
    )

    current_route = [
        start,
        node_a,
        destination
    ]

    result = router.compare_routes(
        current_route=current_route,
        start=start,
        destination=destination,
        base_speed=30
    )

    print("\n" + "=" * 55)
    print("TRAFFIC-AWARE ROUTING TEST")
    print("=" * 55)

    for key, value in result.items():
        print(f"{key}: {value}")

    assert result["switch_route"]

    assert result["alternative_route"] == [
        start,
        node_b,
        destination
    ]

    assert math.isclose(
        result["current_eta_sec"], 300.0
    )

    assert math.isclose(
        result["alternative_eta_sec"], 180.0
    )

    assert math.isclose(
        result["time_saved_sec"], 120.0
    )

    print("\nPASS: Faster alternative selected.")

    # Verify blocked roads are excluded.
    blocked_result = router.compare_routes(
        current_route=current_route,
        start=start,
        destination=destination,
        base_speed=30,
        blocked_edges=[(start, node_b)]
    )

    assert not blocked_result["switch_route"]

    print("PASS: Blocked roads excluded.")

    # Verify unnecessary rerouting is prevented.
    traffic.reset()

    normal_result = router.compare_routes(
        current_route=current_route,
        start=start,
        destination=destination,
        base_speed=30
    )

    assert not normal_result["switch_route"]

    print("PASS: Unnecessary rerouting prevented.")

    print("\nALL TRAFFIC ROUTING TESTS PASSED.")


if __name__ == "__main__":
    main()
