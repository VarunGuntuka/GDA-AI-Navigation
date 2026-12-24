
import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString

INPUT_FILE = "indiranagar_roads.parquet"
OUTPUT_FILE = "directed_navigation_graph.graphml"

print("Loading road network...")
roads = gpd.read_parquet(INPUT_FILE)

print("Road records:", len(roads))
print("One-way values:", roads["oneway"].value_counts(dropna=False).to_dict())

roads = roads.to_crs("EPSG:32643")

G = nx.DiGraph()

processed = 0
skipped = 0
forward_edges = 0
reverse_edges = 0
opposite_edges = 0
roundabout_records = 0


def normalize(value):
    if value is None:
        return ""

    try:
        if value != value:  # NaN
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip().lower()


def add_line_to_graph(line, oneway, junction):
    global forward_edges, reverse_edges
    global opposite_edges, roundabout_records

    if line.is_empty or len(line.coords) < 2:
        return

    direction = normalize(oneway)
    junction_type = normalize(junction)

    # Roundabouts are generally one-way unless explicitly tagged otherwise.
    if direction == "" and junction_type == "roundabout":
        direction = "yes"
        roundabout_records += 1

    coords = list(line.coords)

    for i in range(len(coords) - 1):
        start = (
            round(coords[i][0], 2),
            round(coords[i][1], 2)
        )
        end = (
            round(coords[i + 1][0], 2),
            round(coords[i + 1][1], 2)
        )

        if start == end:
            continue

        distance = LineString([start, end]).length

        # OSM oneway=-1: permitted travel opposes geometry order.
        if direction == "-1":
            G.add_edge(
                end, start,
                weight=distance,
                distance=distance
            )
            opposite_edges += 1

        else:
            # Geometry order is the forward direction.
            G.add_edge(
                start, end,
                weight=distance,
                distance=distance
            )
            forward_edges += 1

            # Explicit one-way roads permit no reverse travel.
            if direction not in ("yes", "true", "1"):
                G.add_edge(
                    end, start,
                    weight=distance,
                    distance=distance
                )
                reverse_edges += 1


for _, row in roads.iterrows():
    geometry = row.geometry
    oneway = row.get("oneway")
    junction = row.get("junction")

    if geometry is None or geometry.is_empty:
        skipped += 1
        continue

    if geometry.geom_type == "LineString":
        add_line_to_graph(geometry, oneway, junction)

    elif geometry.geom_type == "MultiLineString":
        for line in geometry.geoms:
            add_line_to_graph(line, oneway, junction)

    else:
        skipped += 1
        continue

    processed += 1


print("\nDirected graph construction complete!")
print("Processed records:", processed)
print("Skipped records:", skipped)
print("Graph nodes:", G.number_of_nodes())
print("Directed edges:", G.number_of_edges())
print("Forward edge additions:", forward_edges)
print("Reverse edge additions:", reverse_edges)
print("Opposite-direction edge additions:", opposite_edges)
print("Roundabout records treated as one-way:", roundabout_records)

if G.number_of_nodes():
    weak_components = list(nx.weakly_connected_components(G))
    strong_components = list(nx.strongly_connected_components(G))

    print("Weakly connected components:", len(weak_components))
    print("Strongly connected components:", len(strong_components))
    print("Largest weak component:", max(map(len, weak_components)))
    print("Largest strong component:", max(map(len, strong_components)))

nx.write_graphml(G, OUTPUT_FILE)

print(f"\nSaved: {OUTPUT_FILE}")
