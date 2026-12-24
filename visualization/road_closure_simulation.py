
import ast
import math
import networkx as nx

GRAPH_FILE = "directed_navigation_graph.graphml"

# Coordinates in EPSG:32643 (metres)
START_COORD = (784849.49, 1434730.24)
DEST_COORD = (786489.87, 1436232.99)

AVERAGE_SPEED_KMH = 30


def load_graph():
    """Load GraphML and restore coordinate-tuple nodes."""
    raw_graph = nx.read_graphml(GRAPH_FILE)
    graph = nx.DiGraph()

    for node, data in raw_graph.nodes(data=True):
        graph.add_node(ast.literal_eval(node), **data)

    for u, v, data in raw_graph.edges(data=True):
        graph.add_edge(
            ast.literal_eval(u),
            ast.literal_eval(v),
            **data
        )

    return graph


def nearest_node(graph, coordinate):
    """Find the closest graph node to a coordinate."""
    return min(
        graph.nodes,
        key=lambda node: math.dist(node, coordinate)
    )


def calculate_distance(graph, route):
    """Calculate route distance in metres."""
    return sum(
        float(graph[u][v]["weight"])
        for u, v in zip(route[:-1], route[1:])
    )


def estimate_minutes(distance_metres):
    """Estimate travel time at the configured average speed."""
    return (distance_metres / 1000) / AVERAGE_SPEED_KMH * 60


# --------------------------------------------------
# 1. LOAD GRAPH AND FIND ORIGINAL ROUTE
# --------------------------------------------------
print("Loading directed graph...")
G = load_graph()

start = nearest_node(G, START_COORD)
destination = nearest_node(G, DEST_COORD)

print("Start node:", start)
print("Destination node:", destination)

try:
    original_route = nx.astar_path(
        G,
        start,
        destination,
        heuristic=lambda u, v: math.dist(u, v),
        weight="weight"
    )
except nx.NetworkXNoPath:
    raise SystemExit("No original route exists between these points.")

original_distance = calculate_distance(G, original_route)

print("\nORIGINAL ROUTE")
print("--------------")
print("Route nodes:", len(original_route))
print(f"Distance: {original_distance / 1000:.3f} km")
print(f"Estimated time: {estimate_minutes(original_distance):.2f} min")


# --------------------------------------------------
# 2. SIMULATE A ROAD CLOSURE
# --------------------------------------------------
if len(original_route) < 3:
    raise SystemExit("Route is too short for the closure simulation.")

# Choose a middle edge of the route.
closure_index = len(original_route) // 2

blocked_start = original_route[closure_index]
blocked_end = original_route[closure_index + 1]

print("\nSIMULATED ROAD CLOSURE")
print("----------------------")
print("Blocked edge:", blocked_start, "->", blocked_end)

# Remove only the directed edge that the route uses.
G.remove_edge(blocked_start, blocked_end)


# --------------------------------------------------
# 3. RECALCULATE ALTERNATIVE ROUTE
# --------------------------------------------------
try:
    alternative_route = nx.astar_path(
        G,
        start,
        destination,
        heuristic=lambda u, v: math.dist(u, v),
        weight="weight"
    )

    alternative_distance = calculate_distance(G, alternative_route)

    print("\nALTERNATIVE ROUTE")
    print("-----------------")
    print("Route nodes:", len(alternative_route))
    print(f"Distance: {alternative_distance / 1000:.3f} km")
    print(f"Estimated time: {estimate_minutes(alternative_distance):.2f} min")

    difference = alternative_distance - original_distance
    percentage = difference / original_distance * 100

    print("\nROUTE COMPARISON")
    print("----------------")
    print(f"Extra distance: {difference:.2f} m")
    print(f"Distance increase: {percentage:.2f}%")
    print(
        f"Extra estimated time: "
        f"{estimate_minutes(alternative_distance) - estimate_minutes(original_distance):.2f} min"
    )

    # Save route coordinates for subsequent map visualization.
    with open("route_simulation_results.txt", "w", encoding="utf-8") as file:
        file.write(f"Start: {start}\n")
        file.write(f"Destination: {destination}\n")
        file.write(f"Original distance (m): {original_distance:.2f}\n")
        file.write(f"Alternative distance (m): {alternative_distance:.2f}\n")
        file.write(f"Blocked edge: {blocked_start} -> {blocked_end}\n")
        file.write(f"Original route: {original_route}\n")
        file.write(f"Alternative route: {alternative_route}\n")

    print("\nSaved: route_simulation_results.txt")

except nx.NetworkXNoPath:
    print("\nNo alternative route exists after this closure.")
