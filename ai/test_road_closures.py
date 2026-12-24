import statistics

from navigation_env import RoadNavigationEnv
from dqn_router import DQNRouter


def main():

    print("\n========== ROAD CLOSURE EXPERIMENT ==========")

    # Generate one fixed origin-destination pair.
    env = RoadNavigationEnv(max_steps=300)

    try:
        env.reset(
            seed=42,
            options={"curriculum_level": 3}
        )

        start = env.current_node
        destination = env.destination

    finally:
        env.close()

    print("\nFixed Origin:", start)
    print("Fixed Destination:", destination)

    # Initialize DQN once.
    router = DQNRouter()

    closure_rates = [0.0, 0.01, 0.02]

    results = []

    try:

        for index, closure_rate in enumerate(closure_rates):

            print("\n" + "=" * 55)
            print(f"Testing closure rate: {closure_rate * 100:.1f}%")
            print("=" * 55)

            try:

                result = router.find_route(
                    start=start,
                    destination=destination,
                    closure_rate=closure_rate,
                    seed=42 + index
                )

                success = result["success"]

                # Verify that every route edge exists in the
                # closure-filtered navigation graph.
                invalid_edges = []

                if success:
                    graph = router.env.routing_graph
                    path = result["path"]

                    for u, v in zip(path[:-1], path[1:]):
                        if not graph.has_edge(u, v):
                            invalid_edges.append((u, v))

                valid_route = success and len(invalid_edges) == 0

                print("\nSuccess:", success)
                print("Route valid:", valid_route)
                print("Distance:", result.get("distance_m"), "metres")
                print(
                    "Shortest distance:",
                    result.get("shortest_path_distance_m"),
                    "metres"
                )
                print("Route stretch:", result.get("route_stretch"))
                print("Steps:", result.get("steps"))
                print("Blocked edges:", result.get("blocked_edge_count"))
                print("Invalid route edges:", len(invalid_edges))
                print("Reason:", result.get("reason"))

                results.append({
                    "closure_rate": closure_rate,
                    "success": success,
                    "valid_route": valid_route,
                    "distance": result.get("distance_m"),
                    "shortest_distance": result.get(
                        "shortest_path_distance_m"
                    ),
                    "stretch": result.get("route_stretch"),
                    "steps": result.get("steps"),
                    "blocked_edges": result.get("blocked_edge_count"),
                })

            except Exception as e:

                print("\nExperiment failed:", str(e))

                results.append({
                    "closure_rate": closure_rate,
                    "success": False,
                    "valid_route": False,
                    "distance": None,
                    "shortest_distance": None,
                    "stretch": None,
                    "steps": None,
                    "blocked_edges": None,
                })

    finally:
        router.close()

    # Final summary.
    print("\n\n========== EXPERIMENT SUMMARY ==========")

    print(
        f"{'Closure':<12}"
        f"{'Success':<12}"
        f"{'Distance':<16}"
        f"{'Stretch':<12}"
        f"{'Steps':<10}"
        f"{'Valid':<10}"
    )

    print("-" * 72)

    for r in results:

        distance = (
            f"{r['distance']:.2f}"
            if r["distance"] is not None else "N/A"
        )

        stretch = (
            f"{r['stretch']:.3f}"
            if r["stretch"] is not None else "N/A"
        )

        steps = (
            str(r["steps"])
            if r["steps"] is not None else "N/A"
        )

        print(
            f"{r['closure_rate'] * 100:<12.1f}"
            f"{str(r['success']):<12}"
            f"{distance:<16}"
            f"{stretch:<12}"
            f"{steps:<10}"
            f"{str(r['valid_route']):<10}"
        )

    successful = [r for r in results if r["success"]]

    print("\nSuccessful scenarios:", len(successful), "/", len(results))

    if successful:
        print(
            "Average route distance:",
            round(
                statistics.mean(r["distance"] for r in successful),
                2
            ),
            "metres"
        )

        print(
            "Average route stretch:",
            round(
                statistics.mean(r["stretch"] for r in successful),
                3
            )
        )


if __name__ == "__main__":
    main()