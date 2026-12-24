# import networkx as nx

# from navigation_env import RoadNavigationEnv
# from dqn_router import DQNRouter


# def main():

#     print("\nInitializing environment...")
#     env = RoadNavigationEnv(max_steps=300)

#     print("\nSelecting a test route...")

#     # Generate a reachable origin-destination pair.
#     env.reset(seed=42, options={"curriculum_level": 3})

#     start = env.current_node
#     destination = env.destination

#     print("\nOrigin:", start)
#     print("Destination:", destination)

#     print("\nInitializing DQN Router...")
#     router = DQNRouter()

#     print("\nGenerating route using DQN...")

#     result = router.find_route(
#         start=start,
#         destination=destination,
#         closure_rate=0.0,
#         seed=42
#     )

#     print("\n========== DQN ROUTE RESULTS ==========")

#     print("Success:", result["success"])
#     print("Distance:", result["distance"], "metres")
#     print("Shortest distance:", result["shortest_distance"], "metres")
#     print("Route stretch:", result["stretch"])
#     print("Steps:", result["steps"])
#     print("Reason:", result["reason"])
#     print("Path nodes:", len(result["path"]))

#     if result["success"]:
#         print("\nDQN successfully generated a route!")

#     router.close()
#     env.close()


# if __name__ == "__main__":
#     main()

import pprint
from unicodedata import name

from navigation_env import RoadNavigationEnv
from dqn_router import DQNRouter

def main():

    env = RoadNavigationEnv(max_steps=300)
    router = None

    try:
        print("\nSelecting a test route...")

        env.reset(seed=42, options={"curriculum_level": 3})

        start = env.current_node
        destination = env.destination

        print("\nOrigin:", start)
        print("Destination:", destination)

        print("\nInitializing DQN Router...")
        router = DQNRouter()

        print("\nGenerating route using DQN...")

        result = router.find_route(
            start=start,
            destination=destination,
            closure_rate=0.0,
            seed=42
        )

        print("\n========== COMPLETE DQN RESULT ==========")
        pprint.pprint(result)

        print("\n========== ROUTE SUMMARY ==========")

        print("Success:", result.get("success"))
        print("Steps:", result.get("steps"))
        print("Reason:", result.get("reason"))
        print("Path nodes:", len(result.get("path", [])))

        print("\nAvailable result fields:", list(result.keys()))

    finally:
        if router is not None:
            router.close()

        env.close()

if __name__ == "__main__":
    main()