import networkx as nx
import math

# Load the navigation graph
G = nx.read_graphml("navigation_graph.graphml")

# Convert node IDs back to coordinate tuples
G = nx.relabel_nodes(
    G,
    {
        node: tuple(map(float, node.strip("()").split(", ")))
        for node in G.nodes
    }
)

# Select start and destination
nodes = list(G.nodes)
start = nodes[0]
destination = nodes[-1]

# Heuristic: straight-line distance
def heuristic(a, b):
    return math.dist(a, b)

# Find the shortest route
route1 = nx.astar_path(
    G, start, destination, 
    heuristic=heuristic,
    weight="weight"
)

distance1 = nx.path_weight(G, route1, weight="weight")

print("First route distance:", round(distance1, 2), "metres")

# Temporarily remove an edge from the first route
u, v = route1[len(route1) // 2], route1[len(route1) // 2 + 1]
edge_data = G.get_edge_data(u, v).copy()

G.remove_edge(u, v)

# Find an alternative route
try:
    route2 = nx.astar_path(
        G, start, destination,
        heuristic=heuristic,
        weight="weight"
    )

    distance2 = nx.path_weight(G, route2, weight="weight")

    print("Alternative route found!")
    print("Alternative route distance:", round(distance2, 2), "metres")
    print("First route nodes:", len(route1))
    print("Alternative route nodes:", len(route2))

except nx.NetworkXNoPath:
    print("No alternative route found.")

finally:
    # Restore the removed edge
    G.add_edge(u, v, **edge_data)