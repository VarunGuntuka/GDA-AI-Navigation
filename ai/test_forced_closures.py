import networkx as nx

from navigation_env import RoadNavigationEnv
from dqn_router import DQNRouter

def main():

    print("\n========== FORCED ROAD CLOSURE EXPERIMENT ==========")

    router = DQNRouter()

    try:

        env = router.env

        env.reset(
            seed=42,
            options={"curriculum_level": 3}
        )

        start = env.current_node
        destination = env.destination

        graph = env.routing_graph

        print("\nOrigin:", start)
        print("Destination:", destination)

        # Find original shortest route.
        original_path = nx.shortest_path(
            graph,
            source=start,
            target=destination,
            weight="weight"
        )

        original_distance = nx.shortest_path_length(
            graph,
            source=start,
            target=destination,
            weight="weight"
        )

        print("\nOriginal shortest distance:", round(original_distance, 2))
        print("Original path nodes:", len(original_path))

        # Search for a closure that still permits an alternative route.
        selected_edge = None
        alternative_distance = None

        print("\nSearching for a suitable road closure...")

        for i in range(1, len(original_path) - 1):

            candidate = (
                original_path[i],
                original_path[i + 1]
            )

            test_graph = graph.copy()
            test_graph.remove_edge(*candidate)

            try:

                distance = nx.shortest_path_length(
                    test_graph,
                    source=start,
                    target=destination,
                    weight="weight"
                )

                if distance > original_distance + 1:

                    selected_edge = candidate
                    alternative_distance = distance
                    break

            except nx.NetworkXNoPath:
                continue

        if selected_edge is None:

            print(
                "\nNo suitable single-edge closure found "
                "on the original shortest route."
            )

            return

        print("\nSelected blocked edge:")
        print(selected_edge)

        print(
            "Expected alternative shortest distance:",
            round(alternative_distance, 2),
            "metres"
        )

        # Run DQN with the selected edge blocked.
        result = router.find_route(
            start=start,
            destination=destination,
            closure_rate=0.0,
            blocked_edges=[selected_edge],
            seed=42
        )

        print("\n========== DQN ALTERNATIVE ROUTE ==========")

        print("Success:", result["success"])
        print("Reason:", result["reason"])
        print("DQN distance:", result["distance_m"])
        print(
            "Alternative shortest distance:",
            result["shortest_path_distance_m"]
        )
        print("Route stretch:", result["route_stretch"])
        print("Steps:", result["steps"])
        print("Blocked edges:", result["blocked_edge_count"])

        # Validate generated route.
        path = result["path"]

        blocked_edge_used = any(
            (u, v) == selected_edge
            for u, v in zip(path[:-1], path[1:])
        )

        invalid_edges = [
            (u, v)
            for u, v in zip(path[:-1], path[1:])
            if not router.env.routing_graph.has_edge(u, v)
        ]

        print("\n========== VALIDATION ==========")

        print("Blocked edge used:", blocked_edge_used)
        print("Invalid edges:", len(invalid_edges))

        print(
            "Alternative route generated:",
            result["success"] and not blocked_edge_used
            and len(invalid_edges) == 0
        )

        if result["success"]:

            increase = (
                result["distance_m"] - original_distance
            )

            print(
                "Additional distance compared with original:",
                round(increase, 2),
                "metres"
            )

    finally:

        router.close()

if __name__ == "__main__":
    main()