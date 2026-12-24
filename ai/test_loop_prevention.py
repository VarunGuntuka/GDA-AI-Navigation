import networkx as nx
from collections import Counter
from navigation_env import RoadNavigationEnv


def find_two_way_edge(env):
    """Find A -> B and B -> A, with both nodes able to reach the goal."""

    for a, b in env.routing_graph.edges():

        if a == b or a == env.destination_node or b == env.destination_node:
            continue

        if (
            env.routing_graph.has_edge(b, a)
            and a in env.distance_to_goal
            and b in env.distance_to_goal
        ):
            return a, b

    return None


def find_three_node_cycle(env):
    """Find a directed cycle A -> B -> C -> A."""

    for a in env.routing_graph.nodes():

        if a == env.destination_node or a not in env.distance_to_goal:
            continue

        for b in env.routing_graph.successors(a):

            if b == a or b == env.destination_node:
                continue

            for c in env.routing_graph.successors(b):

                if c in (a, b) or c == env.destination_node:
                    continue

                if (
                    env.routing_graph.has_edge(c, a)
                    and b in env.distance_to_goal
                    and c in env.distance_to_goal
                ):
                    return a, b, c

    return None


def move_to(env, target):
    """Move from the current node to a specified neighbour."""

    neighbours = env.available_neighbors(env.current_node)

    if target not in neighbours:
        raise RuntimeError(
            f"Target {target} is not an available neighbour "
            f"of {env.current_node}"
        )

    action = neighbours.index(target)

    state, reward, terminated, truncated, info = env.step(action)

    print(
        f"Moved to: {env.current_node} | "
        f"Revisit: {info['is_revisit']} | "
        f"Backtrack: {info['is_immediate_backtrack']} | "
        f"Revisit penalty: {info['revisit_penalty']} | "
        f"Backtrack penalty: {info['backtrack_penalty']}"
    )

    if terminated or truncated:
        raise RuntimeError("Episode ended unexpectedly during controlled test.")

    return info


env = RoadNavigationEnv(max_steps=300)

try:
    env.reset(seed=42, options={
        "curriculum_level": 3,
        "closure_rate": 0.0
    })

    # --------------------------------------------------
    # TEST 1: IMMEDIATE BACKTRACKING
    # --------------------------------------------------

    print("\n========== TEST 1: IMMEDIATE BACKTRACKING ==========")

    pair = find_two_way_edge(env)

    assert pair is not None, "No suitable two-way edge found."

    a, b = pair

    env.current_node = a
    env.previous_node = None
    env.visit_counts = Counter({a: 1})

    print("Starting at A:", a)
    print("Moving to B:", b)

    move_to(env, b)

    print("Moving back to A:", a)

    backtrack_info = move_to(env, a)

    assert backtrack_info["is_immediate_backtrack"] is True
    assert backtrack_info["backtrack_penalty"] > 0

    print("PASS: Immediate backtracking penalty triggered.")

    # --------------------------------------------------
    # TEST 2: NON-IMMEDIATE REVISIT
    # --------------------------------------------------

    print("\n========== TEST 2: NON-IMMEDIATE REVISIT ==========")

    cycle = find_three_node_cycle(env)

    assert cycle is not None, "No suitable three-node cycle found."

    a, b, c = cycle

    env.current_node = a
    env.previous_node = None
    env.visit_counts = Counter({a: 1})

    print("Starting at A:", a)

    move_to(env, b)
    move_to(env, c)

    print("Returning to previously visited A:", a)

    revisit_info = move_to(env, a)

    assert revisit_info["is_revisit"] is True
    assert revisit_info["is_immediate_backtrack"] is False
    assert revisit_info["revisit_penalty"] > 0

    print("PASS: Non-immediate revisit penalty triggered.")

    # --------------------------------------------------
    # TEST 3: RESET
    # --------------------------------------------------

    print("\n========== TEST 3: RESET HISTORY ==========")

    state, info = env.reset(seed=100)

    print("New starting node:", env.current_node)
    print("Visit history:", env.visit_counts)

    assert len(env.visit_counts) == 1
    assert env.visit_counts[env.current_node] == 1
    assert env.previous_node is None

    print("PASS: Visit history correctly reset.")

    # --------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------

    print("\n======================================")
    print("ALL CONTROLLED TESTS PASSED!")
    print("======================================")

finally:
    env.close()