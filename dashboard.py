# ============================================================
# GDA + AI — INTELLIGENT ROAD NETWORK NAVIGATION DASHBOARD
# ============================================================

import ast
import json
import math
import sys
import time
from pathlib import Path
from uuid import uuid4

import folium
import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pyproj import Transformer
from streamlit_folium import st_folium

from visualization.live_navigation_map import (
    render_navigation_map
)

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
AI_DIR = PROJECT_DIR / "ai"
OUTPUT_DIR = PROJECT_DIR / "output"

GRAPH_PATH = OUTPUT_DIR / "directed_navigation_graph.graphml"

TRAINING_CSV = OUTPUT_DIR / "loop_aware_dqn_training_history.csv"
EVALUATION_CSV = OUTPUT_DIR / "loop_aware_dqn_evaluation.csv"

MODEL_PATH = AI_DIR / "models" / "loop_aware_double_dqn.pth"

if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))


# ============================================================
# 2. OPTIONAL ROUTER IMPORTS
# ============================================================

DQNRouter = None
UtilityRouter = None

DQN_IMPORT_ERROR = None
UTILITY_IMPORT_ERROR = None

try:
    from ai.dqn_router import DQNRouter
except Exception as exc:
    DQN_IMPORT_ERROR = str(exc)

try:
    from utility_router import UtilityRouter
except Exception:
    try:
        from ai.utility_router import UtilityRouter
    except Exception as exc:
        UTILITY_IMPORT_ERROR = str(exc)


# ============================================================
# 3. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="GDA + AI | Intelligent Road Navigation",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 4. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: #1b2330;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #303846;
    }

    div[data-testid="stSidebar"] {
        background-color: #111827;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 5. CACHED DATA LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading road network...")
def load_graph():

    if not GRAPH_PATH.exists():
        return None

    return nx.read_graphml(GRAPH_PATH)


@st.cache_data(show_spinner=False)
def load_csv(path_string, modified_time):

    path = Path(path_string)

    if not path.exists():
        return None

    return pd.read_csv(path)


@st.cache_resource(show_spinner="Loading DQN navigation model...")
def load_dqn_router():

    if DQNRouter is None:
        raise ImportError(
            f"DQNRouter could not be imported: {DQN_IMPORT_ERROR}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"DQN checkpoint not found: {MODEL_PATH}"
        )

    return DQNRouter(
        model_path=str(MODEL_PATH),
        max_steps=300
    )


def get_training_data():

    if not TRAINING_CSV.exists():
        return None

    return load_csv(
        str(TRAINING_CSV),
        TRAINING_CSV.stat().st_mtime
    )


def get_evaluation_data():

    if not EVALUATION_CSV.exists():
        return None

    return load_csv(
        str(EVALUATION_CSV),
        EVALUATION_CSV.stat().st_mtime
    )


# ============================================================
# 6. GRAPH HELPERS
# ============================================================

def parse_node_coordinates(node):

    """
    Convert GraphML node IDs into projected coordinate tuples.

    Expected format:
        "(787835.77, 1436336.24)"
    """

    if isinstance(node, tuple) and len(node) >= 2:
        try:
            return float(node[0]), float(node[1])
        except (TypeError, ValueError):
            return None

    try:
        coordinates = ast.literal_eval(str(node))

        return (
            float(coordinates[0]),
            float(coordinates[1])
        )

    except Exception:
        return None


def get_graph_statistics(graph):

    if graph is None:
        return None

    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "components": nx.number_weakly_connected_components(graph),
        "directed": graph.is_directed()
    }


def get_navigation_graph():

    """
    Prefer the DQN environment graph when the DQN router
    has already been initialized.

    Otherwise, use the GraphML graph.
    """

    if "dqn_router" in st.session_state:

        router = st.session_state["dqn_router"]

        return router.env.graph

    return load_graph()


def get_valid_graph_nodes(graph):

    valid_nodes = []

    for node in graph.nodes:

        coordinates = parse_node_coordinates(node)

        if coordinates is not None:
            valid_nodes.append(node)

    return valid_nodes


def find_nearest_node(graph, x, y):

    """
    Find the nearest graph node to projected coordinates.

    Uses squared Euclidean distance.
    """

    best_node = None
    best_distance = float("inf")

    for node in graph.nodes:

        coordinates = parse_node_coordinates(node)

        if coordinates is None:
            continue

        nx_coord, ny_coord = coordinates

        distance = (
            (nx_coord - x) ** 2 +
            (ny_coord - y) ** 2
        )

        if distance < best_distance:

            best_distance = distance
            best_node = node

    return best_node


# ============================================================
# 7. CACHED GEOSPATIAL DATA
# ============================================================

@st.cache_data(show_spinner="Preparing road coordinates...")
def build_map_data(nodes, edges):

    """
    Convert graph coordinates into geographic coordinates.

    This function is cached.

    It avoids repeating thousands of coordinate conversions
    every time Streamlit reruns the dashboard.
    """

    transformer = Transformer.from_crs(
        "EPSG:32643",
        "EPSG:4326",
        always_xy=True
    )

    coordinates = {}

    for node, x, y in nodes:

        longitude, latitude = transformer.transform(x, y)

        coordinates[node] = (
            latitude,
            longitude
        )

    if not coordinates:
        return None

    latitudes = [
        value[0]
        for value in coordinates.values()
    ]

    longitudes = [
        value[1]
        for value in coordinates.values()
    ]

    center_lat = sum(latitudes) / len(latitudes)
    center_lon = sum(longitudes) / len(longitudes)

    features = []

    for u, v in edges:

        if u not in coordinates or v not in coordinates:
            continue

        start = coordinates[u]
        end = coordinates[v]

        features.append(
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [start[1], start[0]],
                        [end[1], end[0]]
                    ]
                }
            }
        )

    geojson = {
        "type": "FeatureCollection",
        "features": features
    }

    return {
        "geojson": geojson,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "mapped_nodes": len(coordinates),
        "mapped_edges": len(features),
        "coordinates": coordinates
    }


def get_cached_map_data(graph):

    """
    Build a cache key from the graph structure.

    Node and edge tuples are passed to the cached function.
    """

    nodes = []

    for node in graph.nodes:

        coordinates = parse_node_coordinates(node)

        if coordinates is None:
            continue

        x, y = coordinates

        nodes.append(
            (node, x, y)
        )

    edges = tuple(
        (u, v)
        for u, v in graph.edges
    )

    return build_map_data(
        tuple(nodes),
        edges
    )


# ============================================================
# 8. FOLIUM MAP FUNCTIONS
# ============================================================

def create_base_map(
    center_lat,
    center_lon,
    zoom_start=15
):

    road_map = folium.Map(
        location=[
            center_lat,
            center_lon
        ],
        zoom_start=zoom_start,
        tiles=None,
        control_scale=True
    )

    # Satellite imagery

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/"
            "services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles © Esri",
        name="Satellite",
        overlay=False,
        control=True
    ).add_to(road_map)

    # Street map

    folium.TileLayer(
        tiles="OpenStreetMap",
        name="Street Map",
        overlay=False,
        control=True
    ).add_to(road_map)

    return road_map


def add_road_network_layer(road_map, map_data):

    if map_data is None:
        return

    folium.GeoJson(
        map_data["geojson"],
        name="Road Network",
        style_function=lambda feature: {
            "color": "#2878D0",
            "weight": 2,
            "opacity": 0.65
        },
        smooth_factor=1
    ).add_to(road_map)


def add_route_to_map(
    road_map,
    route,
    color="#00FF00",
    weight=5,
    name="Route"
):

    if not route:
        return

    transformer = Transformer.from_crs(
        "EPSG:32643",
        "EPSG:4326",
        always_xy=True
    )

    route_coordinates = []

    for node in route:

        coordinates = parse_node_coordinates(node)

        if coordinates is None:
            continue

        x, y = coordinates

        longitude, latitude = transformer.transform(x, y)

        route_coordinates.append(
            [latitude, longitude]
        )

    if not route_coordinates:
        return

    route_layer = folium.FeatureGroup(name=name, show=True)

    folium.PolyLine(
        locations=route_coordinates,
        color=color,
        weight=weight,
        opacity=0.95,
        tooltip=f"{name} route",
        popup=f"{name}: {len(route_coordinates) - 1} road segments"
    ).add_to(route_layer)

    route_layer.add_to(road_map)


def add_endpoint_markers(road_map, start, destination):
    """Draw one unambiguous START and DESTINATION marker per map."""
    transformer = Transformer.from_crs(
        "EPSG:32643", "EPSG:4326", always_xy=True
    )

    for node, label, color, icon_name in [
        (start, "START", "green", "play"),
        (destination, "DESTINATION", "red", "flag"),
    ]:
        if node is None:
            continue
        coordinates = parse_node_coordinates(node)
        if coordinates is None:
            continue
        longitude, latitude = transformer.transform(*coordinates)
        folium.Marker(
            [latitude, longitude],
            tooltip=label,
            popup=f"<b>{label}</b><br>{node}",
            icon=folium.Icon(color=color, icon=icon_name, prefix="fa"),
        ).add_to(road_map)


def add_map_legend(road_map, entries):
    """Add a fixed legend to a Folium map."""
    rows = "".join(
        f'<div style="display:flex;align-items:center;margin:4px 0;">'
        f'<span style="display:inline-block;width:22px;height:5px;'
        f'background:{color};margin-right:8px;border-radius:3px;"></span>'
        f'<span>{label}</span></div>'
        for label, color in entries
    )
    legend_html = f"""
    <div style="
        position: fixed; bottom: 28px; left: 28px; z-index: 9999;
        background: rgba(255,255,255,0.96); color: #17202a;
        padding: 11px 14px; border: 1px solid #9aa4af;
        border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,.25);
        font-size: 13px; min-width: 170px;">
        <div style="font-weight:700;margin-bottom:6px;">MAP LEGEND</div>
        {rows}
        <div style="margin-top:6px;">🟢 START &nbsp; 🔴 DESTINATION</div>
    </div>
    """
    road_map.get_root().html.add_child(folium.Element(legend_html))


def add_closure_to_map(road_map, edge):

    transformer = Transformer.from_crs(
        "EPSG:32643",
        "EPSG:4326",
        always_xy=True
    )

    points = []

    for node in edge:

        coordinates = parse_node_coordinates(node)

        if coordinates is None:
            continue

        x, y = coordinates

        longitude, latitude = transformer.transform(x, y)

        points.append(
            [latitude, longitude]
        )

    if len(points) == 2:

        folium.PolyLine(
            points,
            color="red",
            weight=7,
            opacity=1,
            tooltip="Simulated Road Closure"
        ).add_to(road_map)


def show_map(road_map, height=600, key="road_map"):

    """
    Request only the map-click object.

    This reduces the amount of data returned by the
    Streamlit-Folium component.
    """

    try:

        return st_folium(
            road_map,
            width=None,
            height=height,
            use_container_width=True,
            returned_objects=["last_clicked"],
            key=key
        )

    except TypeError:

        # Compatibility fallback for older streamlit-folium versions.

        return st_folium(
            road_map,
            width=None,
            height=height,
            use_container_width=True,
            key=key
        )


# ============================================================
# 9. ROUTING ALGORITHMS
# ============================================================

def calculate_route_distance(graph, path):

    if not path or len(path) < 2:
        return 0.0

    total_distance = 0.0

    for u, v in zip(path[:-1], path[1:]):

        if not graph.has_edge(u, v):
            continue

        edge_data = graph.get_edge_data(u, v)

        if graph.is_multigraph():

            edge_weight = min(
                float(data.get("weight", 1.0))
                for data in edge_data.values()
            )

        else:

            edge_weight = float(
                edge_data.get("weight", 1.0)
            )

        total_distance += edge_weight

    return total_distance

def run_astar(graph, start, destination):

    started = time.perf_counter()

    try:

        # Validate nodes
        if start not in graph or destination not in graph:

            raise nx.NodeNotFound(
                "Start or destination node does not exist."
            )

        # Safe Euclidean heuristic
        def heuristic(u, v):

            coord_u = parse_node_coordinates(u)
            coord_v = parse_node_coordinates(v)

            # Fall back to zero heuristic if coordinates
            # cannot be interpreted.
            if coord_u is None or coord_v is None:
                return 0.0

            if len(coord_u) != 2 or len(coord_v) != 2:
                return 0.0

            return math.hypot(
                coord_u[0] - coord_v[0],
                coord_u[1] - coord_v[1]
            )

        path = nx.astar_path(
            graph,
            start,
            destination,
            heuristic=heuristic,
            weight="weight"
        )

        distance = calculate_route_distance(
            graph,
            path
        )

        return {
            "success": True,
            "path": path,
            "distance": distance,
            "steps": len(path) - 1,
            "runtime": time.perf_counter() - started,
            "reason": "success"
        }

    except nx.NetworkXNoPath:

        return {
            "success": False,
            "path": [],
            "distance": 0,
            "steps": 0,
            "runtime": time.perf_counter() - started,
            "reason": "No path exists."
        }

    except nx.NodeNotFound:

        return {
            "success": False,
            "path": [],
            "distance": 0,
            "steps": 0,
            "runtime": time.perf_counter() - started,
            "reason": "Start or destination node not found."
        }

    except Exception as exc:

        return {
            "success": False,
            "path": [],
            "distance": 0,
            "steps": 0,
            "runtime": time.perf_counter() - started,
            "reason": str(exc)
        }

def run_utility_router(graph, start, destination):

    started = time.perf_counter()

    if UtilityRouter is None:

        return {
            "success": False,
            "path": [],
            "distance": 0,
            "steps": 0,
            "runtime": time.perf_counter() - started,
            "reason": f"UtilityRouter import failed: {UTILITY_IMPORT_ERROR}"
        }

    try:

        router = UtilityRouter(graph)

        result = router.find_route(
            start=start,
            destination=destination,
            max_steps=300
        )

        return {
            "success": result.success,
            "path": result.path,
            "distance": result.distance,
            "steps": result.steps,
            "runtime": time.perf_counter() - started,
            "reason": result.reason
        }

    except Exception as exc:

        return {
            "success": False,
            "path": [],
            "distance": 0,
            "steps": 0,
            "runtime": time.perf_counter() - started,
            "reason": str(exc)
        }


def run_dqn_router(
    router,
    start,
    destination,
    blocked_edges=None
):

    started = time.perf_counter()

    try:

        # GraphML nodes may be strings while RoadNavigationEnv uses
        # coordinate tuples. Resolve both endpoints against the DQN graph
        # before calling the router.
        dqn_graph = router.env.graph

        if start not in dqn_graph:
            start_xy = parse_node_coordinates(start)
            if start_xy is None:
                raise ValueError(f"Cannot resolve DQN start node: {start!r}")
            start = find_nearest_node(dqn_graph, *start_xy)

        if destination not in dqn_graph:
            destination_xy = parse_node_coordinates(destination)
            if destination_xy is None:
                raise ValueError(
                    f"Cannot resolve DQN destination node: {destination!r}"
                )
            destination = find_nearest_node(dqn_graph, *destination_xy)

        if start is None or destination is None:
            raise ValueError("Could not map the selected endpoints to the DQN graph.")

        result = router.find_route(
            start=start,
            destination=destination,
            blocked_edges=blocked_edges or [],
            max_steps=300
        )

        return {
            "success": result.get("success", False),
            "path": result.get("path", []),
            "distance": result.get("distance_m", 0),
            "steps": result.get("steps", 0),
            "runtime": time.perf_counter() - started,
            "reason": result.get("reason", "")
        }

    except Exception as exc:

        return {
            "success": False,
            "path": [],
            "distance": 0,
            "steps": 0,
            "runtime": time.perf_counter() - started,
            "reason": str(exc)
        }


# ============================================================
# 10. ROUTING GRAPH HELPERS
# ============================================================

def get_main_component_graph(graph):

    if graph is None:
        return None

    if not graph.is_directed():

        components = list(
            nx.connected_components(graph)
        )

    else:

        components = list(
            nx.strongly_connected_components(graph)
        )

    if not components:
        return graph.copy()

    largest_component = max(
        components,
        key=len
    )

    return graph.subgraph(
        largest_component
    ).copy()


def get_random_road_closure(graph):

    edges = list(graph.edges)

    if not edges:
        return None

    return edges[len(edges) // 2]


def get_edge_weight(graph, u, v):

    data = graph.get_edge_data(u, v)

    if data is None:
        return 0.0

    if graph.is_multigraph():

        return min(
            float(item.get("weight", 1.0))
            for item in data.values()
        )

    return float(
        data.get("weight", 1.0)
    )


def remove_blocked_edges(graph, blocked_edges):

    routing_graph = graph.copy()

    for u, v in blocked_edges:

        if routing_graph.has_edge(u, v):
            routing_graph.remove_edge(u, v)

    return routing_graph



# ============================================================
# AI DECISION INTELLIGENCE
# ============================================================

def render_decision_intelligence(metrics):
    """Display the simulator's recorded system-level decisions."""

    st.subheader("6. AI Decision Intelligence")

    if "decision_history" not in metrics:
        st.warning(
            "Decision explanations are unavailable. Update "
            "ai/navigation_simulator.py and restart Streamlit."
        )
        return

    history = metrics.get("decision_history") or []
    latest = metrics.get("latest_decision") or (
        history[-1] if history else None
    )
    summary = metrics.get("decision_summary") or {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Agent Decisions", metrics.get("decision_count", len(history)))
    c2.metric("DQN Successful Plans", metrics.get("dqn_success_count", 0))
    c3.metric("Reroutes", metrics.get("reroute_count", 0))
    c4.metric("A* Fallbacks", metrics.get("fallback_count", 0))

    if not latest:
        st.info("Decision explanations will appear as the journey progresses.")
        return

    def decision_time(decision):
        value = decision.get("simulation_time", decision.get("time", 0))
        try:
            seconds = float(value)
            if not math.isfinite(seconds):
                return "Unavailable"
            minutes, seconds = divmod(max(0, int(seconds)), 60)
            return f"{minutes:02d}:{seconds:02d}"
        except (TypeError, ValueError, OverflowError):
            return "Unavailable"

    def show_decision(decision):
        st.write("**Algorithm:**", decision.get("algorithm") or "Unavailable")
        st.write("**Trigger:**", decision.get("trigger") or "Unavailable")
        st.write("**Reason:**", decision.get("reason") or "Unavailable")
        st.write("**Action:**", decision.get("action") or "Unavailable")

        outcome = str(decision.get("outcome") or "Unknown")
        if outcome.lower() in {"success", "successful", "accepted"}:
            st.success(outcome)
        elif "fail" in outcome.lower():
            st.error(outcome)
        else:
            st.info(outcome)

        evidence = decision.get("evidence")
        if evidence:
            st.markdown("**Supporting evidence**")
            st.json(json.loads(json.dumps(evidence, default=str)))

    with st.container(border=True):
        st.markdown("**Latest agent decision**")
        st.caption(
            f"{decision_time(latest)} | "
            f"{latest.get('category', 'Navigation Decision')}"
        )
        show_decision(latest)

    # Keep frequent navigation refreshes lightweight: only build
    # the full history/chart/export when the user requests details.
    show_details = st.checkbox(
        "Show decision timeline and analysis",
        value=False,
        key="live_nav_show_decision_details"
    )

    if not show_details:
        return

    if history:
        decision_df = pd.DataFrame(history)

        if "category" in decision_df.columns:
            counts = (
                decision_df["category"]
                .fillna("Uncategorized")
                .value_counts()
                .rename("Decisions")
            )
            st.markdown("**Decision category distribution**")
            st.bar_chart(counts)

        st.markdown("**Recent decision timeline**")
        for decision in reversed(history[-10:]):
            with st.expander(
                f"{decision_time(decision)} | "
                f"{decision.get('category', 'Decision')} | "
                f"{decision.get('algorithm', 'Unavailable')}"
            ):
                show_decision(decision)

        with st.expander(f"Complete decision history ({len(history)} decisions)"):
            columns = [
                column
                for column in (
                    "simulation_time", "time", "category", "algorithm",
                    "trigger", "reason", "action", "outcome"
                )
                if column in decision_df.columns
            ]
            st.dataframe(
                decision_df[columns] if columns else decision_df,
                hide_index=True,
                use_container_width=True,
                height=320
            )

        with st.expander("Decision summary"):
            st.json(json.loads(json.dumps(summary, default=str)))

        # Download controls are shown when the simulation is not
        # actively refreshing, preventing downloads from disrupting it.
        if metrics.get("status") in ("Paused", "Arrived", "Failed"):
            export_df = decision_df.copy()
            if "evidence" in export_df.columns:
                export_df["evidence"] = export_df["evidence"].map(
                    lambda value: json.dumps(value, default=str)
                )

            col1, col2 = st.columns(2)
            col1.download_button(
                "Download Decisions (CSV)",
                data=export_df.to_csv(index=False),
                file_name="ai_decision_history.csv",
                mime="text/csv",
                key="live_nav_decisions_csv"
            )
            col2.download_button(
                "Download Decisions (JSON)",
                data=json.dumps(history, indent=4, default=str),
                file_name="ai_decision_history.json",
                mime="application/json",
                key="live_nav_decisions_json"
            )
        else:
            st.caption("Pause or finish the journey to export decision history.")

    st.caption(
        "System-level explanations of observed routing decisions; "
        "not neural-network feature attribution."
    )


# ============================================================
# PERSISTENT AGENT MEMORY
# ============================================================

@st.cache_resource
def load_agent_memory():
    # Lazy import allows other dashboard pages to work even
    # if the new memory module has not been installed yet.
    from ai.agent_memory import AgentMemory
    return AgentMemory()


def persist_terminal_journey(simulator):
    """Save a terminal journey once, even across Streamlit reruns."""
    if simulator.status not in ("Arrived", "Failed"):
        return None

    if "live_nav_memory_id" not in st.session_state:
        st.session_state["live_nav_memory_id"] = str(uuid4())

    memory_id = st.session_state["live_nav_memory_id"]

    if st.session_state.get("live_nav_memory_saved_id") == memory_id:
        return True

    try:
        memory = load_agent_memory()
        memory.save_journey(
            journey_id=memory_id,
            simulator=simulator
        )
        # False from save_journey means the same terminal ID already
        # exists. Either case is a successful, idempotent save.
        st.session_state["live_nav_memory_saved_id"] = memory_id
        return True
    except Exception as exc:
        st.warning(f"Unable to save journey to agent memory: {exc}")
        return False


# ============================================================
# 11. SIDEBAR
# ============================================================

st.sidebar.title("🗺️ GDA + AI")

st.sidebar.caption(
    "Intelligent Road Network Navigation"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Road Network",
        "Route Planning",
        "AI Navigation",
        "Journey History",
        "Road Closures",
        "Algorithm Comparison",
        "Performance Analytics",
        "Training Analytics"
    ]
)

st.sidebar.markdown("---")

if GRAPH_PATH.exists():

    st.sidebar.success("Road Network Connected")

else:

    st.sidebar.error("Road Network Graph Missing")


if MODEL_PATH.exists():

    st.sidebar.success("DQN Checkpoint Available")

else:

    st.sidebar.warning("DQN Checkpoint Missing")


st.sidebar.markdown("---")

st.sidebar.caption(
    "Road Network Extraction + AI Navigation"
)


# ============================================================
# 12. LOAD COMMON DATA
# ============================================================

G = load_graph()

training_data = get_training_data()

evaluation_data = get_evaluation_data()


# ============================================================
# 13. SHARED MAP DATA
# ============================================================

map_data = None

if G is not None and page in [
    "Road Network",
    "Route Planning",
    "AI Navigation",
    "Road Closures"
]:

    with st.spinner("Preparing cached road network..."):

        try:

            map_data = get_cached_map_data(G)

        except Exception as exc:

            st.error(
                f"Unable to prepare map data: {exc}"
            )


# ============================================================
# 14. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.title(
        "🗺️ Intelligent Road Network Navigation"
    )

    st.markdown(
        "### Geospatial Data Analytics + Artificial Intelligence"
    )

    st.write(
        """
        An intelligent navigation system combining geospatial
        road-network analysis, classical pathfinding algorithms
        and Deep Reinforcement Learning.
        """
    )

    st.markdown("---")

    stats = get_graph_statistics(G)

    if stats:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Road Network Nodes",
            f"{stats['nodes']:,}"
        )

        col2.metric(
            "Directed Edges",
            f"{stats['edges']:,}"
        )

        col3.metric(
            "Weak Components",
            f"{stats['components']:,}"
        )

        col4.metric(
            "Graph Type",
            "Directed" if stats["directed"] else "Undirected"
        )

    else:

        st.error(
            "Unable to load road network."
        )

    st.markdown("---")

    st.subheader("Project Architecture")

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            """
            **Geospatial Data Analytics**

            - OpenStreetMap road extraction
            - Road network construction
            - Graph connectivity analysis
            - Shortest-path computation
            - Road closure simulation
            - Directed graph construction
            """
        )

    with col2:

        st.info(
            """
            **Artificial Intelligence**

            - Double Deep Q-Network
            - Loop-aware navigation
            - Experience replay
            - Action masking
            - Adaptive route selection
            - Reinforcement learning
            """
        )

    st.markdown("---")

    st.subheader("System Status")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Road Graph",
        "Available" if G is not None else "Missing"
    )

    col2.metric(
        "DQN Model",
        "Available" if MODEL_PATH.exists() else "Missing"
    )

    col3.metric(
        "Training Records",
        len(training_data) if training_data is not None else 0
    )

    st.markdown("---")

    st.subheader("Dashboard Modules")

    st.write(
        """
        Use the sidebar to explore the road network, calculate
        routes, simulate road closures, evaluate AI navigation
        and inspect model training performance.
        """
    )


# ============================================================
# 15. ROAD NETWORK PAGE
# ============================================================

elif page == "Road Network":

    st.title("🗺️ Interactive Road Network")

    st.write(
        "Geographical visualization of the extracted "
        "OpenStreetMap road network."
    )

    if G is None or map_data is None:

        st.error(
            "Road network data is unavailable."
        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Mapped Nodes",
            f"{map_data['mapped_nodes']:,}"
        )

        col2.metric(
            "Directed Road Segments",
            f"{map_data['mapped_edges']:,}"
        )

        col3.metric(
            "Map Center",
            (
                f"{map_data['center_lat']:.4f}, "
                f"{map_data['center_lon']:.4f}"
            )
        )

        st.markdown("---")

        road_map = create_base_map(
            map_data["center_lat"],
            map_data["center_lon"]
        )

        add_road_network_layer(
            road_map,
            map_data
        )

        folium.LayerControl().add_to(road_map)

        st.subheader("Road Network Visualization")

        show_map(
            road_map,
            height=650,
            key="road_network_map"
        )

        st.caption(
            "Road connections are displayed using graph-node "
            "coordinates. The road lines represent graph edges."
        )


# ============================================================
# 16. ROUTE PLANNING PAGE
# ============================================================

elif page == "Route Planning":

    st.title("📍 Interactive Route Planning")
    st.write(
        "Choose whether your next map click sets the start or destination. "
        "The selected point is snapped to the nearest node in the road graph."
    )

    if G is None or map_data is None:
        st.error("Road network unavailable.")
    else:
        graph = get_navigation_graph()

        if graph is None:
            st.error("Navigation graph could not be loaded.")
        else:
            # Ensure all route selections belong to the exact graph used by the algorithms.
            valid_nodes = set(graph.nodes)
            for state_key in ("route_start", "route_destination"):
                if st.session_state.get(state_key) not in valid_nodes:
                    st.session_state.pop(state_key, None)

            st.subheader("1. Select locations on the map")
            selection_mode = st.radio(
                "The next map click will set:",
                ["Start", "Destination"],
                horizontal=True,
                key="route_selection_mode",
            )
            st.caption(
                "Click directly on or near a road. You do not need to hover. "
                "The dashboard finds the nearest graph node and reports the snap distance."
            )

            start_node = st.session_state.get("route_start")
            destination_node = st.session_state.get("route_destination")

            selection_map = create_base_map(
                map_data["center_lat"], map_data["center_lon"]
            )
            add_road_network_layer(selection_map, map_data)
            add_endpoint_markers(selection_map, start_node, destination_node)

            pending_preview = st.session_state.get("route_click_preview")
            if pending_preview:
                preview_node = pending_preview.get("node")
                if preview_node is not None:
                    preview_coords = parse_node_coordinates(preview_node)
                    if preview_coords:
                        transformer = Transformer.from_crs(
                            "EPSG:32643", "EPSG:4326", always_xy=True
                        )
                        lon, lat = transformer.transform(*preview_coords)
                        folium.CircleMarker(
                            [lat, lon], radius=7, color="#f1c40f",
                            fill=True, fill_color="#f1c40f",
                            fill_opacity=1, tooltip="Most recent snapped point"
                        ).add_to(selection_map)

            add_map_legend(selection_map, [
                ("Road network", "#2878D0"),
                ("Most recent snapped point", "#f1c40f"),
            ])

            map_result = show_map(
                selection_map, height=590, key="route_planning_map_v2"
            )
            clicked = map_result.get("last_clicked") if map_result else None

            if clicked and "lat" in clicked and "lng" in clicked:
                click_key = (round(clicked["lat"], 6), round(clicked["lng"], 6))
                if st.session_state.get("last_route_click_v2") != click_key:
                    inverse_transformer = Transformer.from_crs(
                        "EPSG:4326", "EPSG:32643", always_xy=True
                    )
                    click_x, click_y = inverse_transformer.transform(
                        clicked["lng"], clicked["lat"]
                    )
                    nearest_node = find_nearest_node(graph, click_x, click_y)

                    if nearest_node is not None:
                        node_xy = parse_node_coordinates(nearest_node)
                        snap_distance = math.hypot(
                            node_xy[0] - click_x, node_xy[1] - click_y
                        )
                        target_key = (
                            "route_start" if selection_mode == "Start"
                            else "route_destination"
                        )
                        st.session_state[target_key] = nearest_node
                        st.session_state["route_click_preview"] = {
                            "node": nearest_node,
                            "clicked_lat": clicked["lat"],
                            "clicked_lng": clicked["lng"],
                            "snap_distance_m": snap_distance,
                            "assigned_to": selection_mode,
                        }
                        st.session_state["last_route_click_v2"] = click_key
                        st.session_state.pop("route_results", None)
                        st.rerun()

            preview = st.session_state.get("route_click_preview")
            if preview:
                st.success(
                    f"Last click assigned to **{preview['assigned_to']}**. "
                    f"Snapped to nearest road node approximately "
                    f"**{preview['snap_distance_m']:.1f} m** away."
                )
                st.caption(
                    f"Clicked map position: {preview['clicked_lat']:.6f}, "
                    f"{preview['clicked_lng']:.6f} | "
                    f"Selected graph node: {preview['node']}"
                )

            start_node = st.session_state.get("route_start")
            destination_node = st.session_state.get("route_destination")

            st.markdown("---")
            st.subheader("2. Confirm selected locations")
            left, right = st.columns(2)

            with left:
                if start_node is not None:
                    st.success("🟢 START selected")
                    st.code(str(start_node), language=None)
                    coords = parse_node_coordinates(start_node)
                    if coords:
                        st.caption(f"Projected coordinates (EPSG:32643): "
                                   f"{coords[0]:.2f}, {coords[1]:.2f}")
                else:
                    st.warning("Start point not selected.")

            with right:
                if destination_node is not None:
                    st.error("🔴 DESTINATION selected")
                    st.code(str(destination_node), language=None)
                    coords = parse_node_coordinates(destination_node)
                    if coords:
                        st.caption(f"Projected coordinates (EPSG:32643): "
                                   f"{coords[0]:.2f}, {coords[1]:.2f}")
                else:
                    st.warning("Destination not selected.")

            clear_col, reset_col = st.columns(2)
            with clear_col:
                if st.button("Clear start and destination", use_container_width=True):
                    for key in [
                        "route_start", "route_destination",
                        "route_click_preview", "last_route_click_v2",
                        "route_results"
                    ]:
                        st.session_state.pop(key, None)
                    st.rerun()

            with reset_col:
                if st.button("Swap start ↔ destination", use_container_width=True):
                    st.session_state["route_start"], st.session_state[
                        "route_destination"
                    ] = destination_node, start_node
                    st.session_state.pop("route_results", None)
                    st.rerun()

            st.markdown("---")
            st.subheader("3. Calculate and compare routes")

            if st.button(
                "🚀 Calculate Routes",
                type="primary",
                use_container_width=True,
                disabled=(start_node is None or destination_node is None),
            ):
                if start_node == destination_node:
                    st.error("Start and destination must be different road nodes.")
                else:
                    with st.spinner("Running A*, Utility Router and Double DQN..."):
                        astar_result = run_astar(graph, start_node, destination_node)
                        utility_result = run_utility_router(
                            graph, start_node, destination_node
                        )
                        dqn_result = None

                        if MODEL_PATH.exists():
                            try:
                                router = load_dqn_router()
                                st.session_state["dqn_router"] = router
                                dqn_result = run_dqn_router(
                                    router, start_node, destination_node
                                )
                            except Exception as exc:
                                dqn_result = {
                                    "success": False, "path": [], "distance": 0.0,
                                    "steps": 0, "runtime": 0.0,
                                    "reason": f"DQN could not run: {exc}",
                                }

                        st.session_state["route_results"] = {
                            "A*": astar_result,
                            "Utility": utility_result,
                            "DQN": dqn_result,
                        }
                        st.session_state["route_result_endpoints"] = (
                            start_node, destination_node
                        )

            results = st.session_state.get("route_results")
            result_endpoints = st.session_state.get("route_result_endpoints")

            # Do not display stale routes after the user changes either endpoint.
            if results and result_endpoints != (start_node, destination_node):
                results = None
                st.info("Locations changed. Calculate routes again to refresh results.")

            if results:
                st.markdown("---")
                st.subheader("4. Route performance")

                colors = {
                    "A*": "#00C853",
                    "Utility": "#FF8F00",
                    "DQN": "#D500F9",
                }

                rows = []
                for algorithm, result in results.items():
                    if result is None:
                        continue
                    rows.append({
                        "Algorithm": algorithm,
                        "Status": "Success" if result["success"] else "No route",
                        "Distance (m)": (
                            round(float(result["distance"]), 2)
                            if result["success"] else None
                        ),
                        "Road segments": result["steps"],
                        "Runtime (s)": round(float(result["runtime"]), 6),
                        "Details": result["reason"],
                    })

                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                )

                successful_results = [
                    (name, result) for name, result in results.items()
                    if result and result["success"] and result["path"]
                ]

                if successful_results:
                    route_map = create_base_map(
                        map_data["center_lat"], map_data["center_lon"]
                    )
                    add_road_network_layer(route_map, map_data)

                    for name, result in successful_results:
                        add_route_to_map(
                            route_map,
                            result["path"],
                            color=colors[name],
                            weight=6 if name == "A*" else 5,
                            name=name,
                        )

                    # Endpoints are drawn once, on top of all algorithm paths.
                    add_endpoint_markers(route_map, start_node, destination_node)
                    add_map_legend(route_map, [
                        ("Road network", "#2878D0"),
                        ("A* route", colors["A*"]),
                        ("Utility route", colors["Utility"]),
                        ("Double DQN route", colors["DQN"]),
                    ])
                    folium.LayerControl(collapsed=False).add_to(route_map)

                    st.markdown("---")
                    st.subheader("5. Algorithm route visualization")
                    st.caption(
                        "Toggle individual algorithm paths using the layer control. "
                        "Green marker = START; red marker = DESTINATION."
                    )
                    show_map(
                        route_map, height=680, key="route_results_map_v2"
                    )
                else:
                    st.warning(
                        "None of the algorithms found a route for the selected "
                        "start and destination. Check graph connectivity and direction."
                    )


# ============================================================
# 17. AI NAVIGATION PAGE
# ============================================================
# ============================================================
# 17. AI NAVIGATION PAGE
# ============================================================

elif page == "AI Navigation":

    st.title("🤖 Autonomous AI Road Navigation")

    st.caption(
        "Loop-Aware Double DQN | Dynamic Rerouting | "
        "Continuous Vehicle Simulation"
    )

    from ai.navigation_simulator import NavigationSimulator

    if not MODEL_PATH.exists():
        st.error(f"Model checkpoint missing: {MODEL_PATH}")
        st.stop()

    if map_data is None:
        st.error("Road network map is unavailable.")
        st.stop()

    if not hasattr(st, "fragment"):
        st.error("Upgrade Streamlit to version 1.37 or later.")
        st.stop()

    # --------------------------------------------------------
    # 1. INITIALIZE SIMULATION ENGINE
    # --------------------------------------------------------

    if "live_nav_simulator" not in st.session_state:

        try:
            # Keep a separate router for this navigation session.
            nav_router = DQNRouter(
                model_path=MODEL_PATH,
                max_steps=300
            )

            st.session_state["live_nav_simulator"] = (
                NavigationSimulator(
                    router=nav_router,
                    speed_kmh=30,
                    max_steps=300,
                    allow_fallback=True
                )
            )

        except Exception as exc:
            st.exception(exc)
            st.stop()

    sim = st.session_state["live_nav_simulator"]

    nav_graph = sim.graph

    st.success("Double DQN navigation agent is ready.")

    st.session_state.setdefault("live_nav_start", None)
    st.session_state.setdefault("live_nav_destination", None)
    st.session_state.setdefault("live_nav_map_version", 0)
    st.session_state.setdefault("live_nav_journey_id", 0)
    st.session_state.setdefault(
        "live_nav_last_tick", None
    )
    

    to_geo = Transformer.from_crs(
        "EPSG:32643",
        "EPSG:4326",
        always_xy=True
    )

    to_metric = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32643",
        always_xy=True
    )

    def geographic_position(node):

        lon, lat = to_geo.transform(*node)

        return [lat, lon]

    def format_duration(seconds):

        if seconds is None:
            return "Unavailable"

        seconds = int(seconds)

        minutes, seconds = divmod(seconds, 60)

        return f"{minutes}m {seconds:02d}s"

    def format_distance(distance):

        if distance is None:
            return "Unavailable"

        return f"{distance / 1000:.3f} km"

    # --------------------------------------------------------
    # 2. START AND DESTINATION SELECTION
    # --------------------------------------------------------

    st.subheader("1. Select Journey")

    journey_active = sim.status in [
        "Navigating",
        "Paused",
        "Rerouting"
    ]

    if not journey_active:

        selection_mode = st.radio(
            "Next map click selects:",
            ["Start", "Destination"],
            horizontal=True,
            key="live_nav_selection_mode"
        )

        selection_map = create_base_map(
            map_data["center_lat"],
            map_data["center_lon"]
        )

        add_road_network_layer(
            selection_map,
            map_data
        )

        add_endpoint_markers(
            selection_map,
            st.session_state["live_nav_start"],
            st.session_state["live_nav_destination"]
        )

        add_map_legend(
            selection_map,
            [("Road network", "#2878D0")]
        )

        folium.LayerControl().add_to(selection_map)

        selected = show_map(
            selection_map,
            height=500,
            key=(
                "live_nav_selection_map_"
                + str(
                    st.session_state[
                        "live_nav_map_version"
                    ]
                )
            )
        )

        clicked = (
            selected.get("last_clicked")
            if selected else None
        )

        if clicked:

            click_key = (
                round(clicked["lat"], 7),
                round(clicked["lng"], 7)
            )

            if (
                click_key
                != st.session_state.get(
                    "live_nav_last_click"
                )
            ):

                x, y = to_metric.transform(
                    clicked["lng"],
                    clicked["lat"]
                )

                nearest = find_nearest_node(
                    nav_graph,
                    x,
                    y
                )

                if nearest is not None:

                    target = (
                        "live_nav_start"
                        if selection_mode == "Start"
                        else "live_nav_destination"
                    )

                    st.session_state[target] = nearest

                    st.session_state[
                        "live_nav_last_click"
                    ] = click_key

                    st.session_state[
                        "live_nav_snap_distance"
                    ] = math.hypot(
                        nearest[0] - x,
                        nearest[1] - y
                    )

                    st.rerun()

        if "live_nav_snap_distance" in st.session_state:

            st.caption(
                "Last selection snapped to a navigable "
                f"road node "
                f"{st.session_state['live_nav_snap_distance']:.1f}"
                " metres away."
            )

    else:

        st.info(
            "Journey in progress. Reset the simulation "
            "to select new locations."
        )

    start_node = st.session_state["live_nav_start"]

    destination_node = st.session_state[
        "live_nav_destination"
    ]

    c1, c2 = st.columns(2)

    with c1:

        if start_node is not None:
            st.success("🟢 Start selected")
            st.code(str(start_node), language=None)
        else:
            st.warning("Select a starting location.")

    with c2:

        if destination_node is not None:
            st.success("🔴 Destination selected")
            st.code(str(destination_node), language=None)
        else:
            st.warning("Select a destination.")

    c1, c2 = st.columns(2)

    if c1.button(
        "Clear Locations",
        disabled=journey_active,
        use_container_width=True,
        key="live_nav_clear_locations"
    ):

        sim.reset()

        st.session_state["live_nav_start"] = None
        st.session_state["live_nav_destination"] = None

        st.session_state.pop(
            "live_nav_last_click", None
        )

        st.session_state.pop(
            "live_nav_snap_distance", None
        )

        st.session_state["live_nav_map_version"] += 1

        st.rerun()

    if c2.button(
        "Load Tested Journey",
        disabled=journey_active,
        use_container_width=True,
        key="live_nav_demo_journey"
    ):

        demo_start = (787835.77, 1436336.24)

        demo_destination = (
            786949.98,
            1437046.27
        )

        if (
            demo_start in nav_graph
            and demo_destination in nav_graph
        ):

            st.session_state["live_nav_start"] = (
                demo_start
            )

            st.session_state[
                "live_nav_destination"
            ] = demo_destination

            st.rerun()

        else:
            st.warning(
                "Test journey nodes are unavailable "
                "in the current graph."
            )

    # --------------------------------------------------------
    # 3. NAVIGATION SETTINGS
    # --------------------------------------------------------

    st.divider()

    st.subheader("2. Navigation Settings")

    c1, c2, c3 = st.columns(3)

    with c1:

        speed_kmh = st.slider(
            "Vehicle speed (km/h)",
            min_value=10,
            max_value=60,
            value=30,
            step=5,
            key="live_nav_vehicle_speed"
        )

    with c2:

        playback_speed = st.select_slider(
            "Simulation playback speed",
            options=[1, 2, 5, 10, 20],
            value=5,
            format_func=lambda value: f"{value}x",
            key="live_nav_playback_speed"
        )

    with c3:

        max_steps = st.number_input(
            "Maximum DQN steps",
            min_value=50,
            max_value=1000,
            value=300,
            step=50,
            disabled=journey_active,
            key="live_nav_max_steps"
        )

    sim.set_speed(speed_kmh)

    st.subheader("Traffic Simulation Settings")

    traffic_enabled = st.checkbox(
        "Enable simulated traffic",
        value=True,
        disabled=journey_active,
        key="live_nav_traffic_enabled"
    )

    traffic_profile = st.selectbox(
        "Traffic conditions",
        [
            "Normal",
            "Peak Hours",
            "Severe Congestion"
        ],
        disabled=journey_active or not traffic_enabled,
        key="live_nav_traffic_profile"
    )

    dynamic_traffic = st.checkbox(
        "Allow traffic conditions to change during navigation",
        value=True,
        disabled=not traffic_enabled,
        key="live_nav_dynamic_traffic"
    )

    st.subheader("Intelligent Route Optimization")

    traffic_routing_enabled = st.checkbox(
        "Enable intelligent traffic rerouting",
        value=True,
        disabled=journey_active or not traffic_enabled,
        key="live_nav_intelligent_traffic"
    )

    minimum_improvement = st.slider(
        "Minimum ETA improvement (%)",
        min_value=5,
        max_value=50,
        value=15,
        step=5,
        disabled=journey_active or not traffic_enabled
        or not traffic_routing_enabled,
        key="live_nav_minimum_improvement"
    )

    reroute_cooldown = st.slider(
        "Traffic rerouting cooldown (seconds)",
        min_value=30,
        max_value=180,
        value=60,
        step=15,
        disabled=journey_active or not traffic_enabled
        or not traffic_routing_enabled,
        key="live_nav_traffic_cooldown"
    )

    st.session_state.setdefault(
        "live_nav_last_traffic_update", 0.0
    )


    allow_fallback = st.checkbox(
        "Enable A* fallback if Double DQN fails",
        value=True,
        disabled=journey_active,
        key="live_nav_fallback"
    )

    automatic_blockage = st.checkbox(
        "Automatically simulate road blockages",
        value=True,
        key="live_nav_auto_block"
    )

    blockage_threshold = st.slider(
        "Trigger blockage at journey completion (%)",
        min_value=10,
        max_value=80,
        value=25,
        step=5,
        disabled=not automatic_blockage,
        key="live_nav_block_threshold"
    )

    st.subheader("Dynamic Road Blockage Settings")
    maximum_auto_blockages = st.slider(
        "Maximum automatic blockages", 1, 10, 3,
        disabled=journey_active or not automatic_blockage,
        key="live_nav_max_auto_blockages"
    )
    blockage_interval = st.slider(
        "Time between blockages (seconds)", 15, 180, 45, step=15,
        disabled=journey_active or not automatic_blockage,
        key="live_nav_blockage_interval"
    )
    blockage_both_directions = st.checkbox(
        "Block roads in both directions", value=False,
        disabled=journey_active or not automatic_blockage,
        key="live_nav_auto_both_directions"
    )

    st.caption(
        "Vehicle speed determines simulated driving time. "
        "Playback speed controls how quickly the "
        "simulation advances on screen."
    )

    # --------------------------------------------------------
    # 4. START AND RESET CONTROLS
    # --------------------------------------------------------

    st.divider()

    c1, c2 = st.columns([3, 1])

    if c1.button(
        "🚗 Start AI Navigation",
        type="primary",
        use_container_width=True,
        disabled=(
            journey_active
            or start_node is None
            or destination_node is None
            or start_node == destination_node
        ),
        key="live_nav_start_button"
    ):

        sim.max_steps = int(max_steps)

        # The environment also enforces its own step limit.
        sim.router.env.max_steps = int(max_steps)

        sim.allow_fallback = allow_fallback
        sim.traffic_manager.reset()

        if traffic_enabled:

            sim.traffic_manager.generate_traffic(
                traffic_profile
            )

        st.session_state[
            "live_nav_last_traffic_update"
        ] = 0.0
        st.session_state["live_nav_journey_id"] += 1



        sim.traffic_routing_enabled = (
            traffic_enabled
            and traffic_routing_enabled
        )

        # Use the same ETA threshold for routing and explanations.
        sim.minimum_traffic_improvement = minimum_improvement / 100.0
        sim.traffic_router.minimum_improvement = (
            sim.minimum_traffic_improvement
        )

        sim.traffic_router.minimum_saving_seconds = 10.0

        sim.traffic_reroute_cooldown = float(
            reroute_cooldown
        )

        sim.traffic_check_interval = 30.0

        with st.spinner(
            "Double DQN is planning your journey..."
        ):

            st.session_state["live_nav_memory_id"] = str(uuid4())
            st.session_state["live_nav_memory_saved_id"] = None

            sim.start_navigation(
                start_node,
                destination_node
            )

        st.session_state["live_nav_last_tick"] = time.perf_counter()

        st.rerun()

    if c2.button(
        "Reset Journey",
        use_container_width=True,
        key="live_nav_reset_button"
    ):

        sim.reset()


        st.session_state["live_nav_last_tick"] = None

        st.rerun()

    # --------------------------------------------------------
    # 5. LIVE NAVIGATION FRAGMENT
    # --------------------------------------------------------

    refresh_interval = (
        0.5
        if sim.status == "Navigating"
        else None
    )

    @st.fragment(run_every=refresh_interval)
    def render_live_navigation():

        sim = st.session_state["live_nav_simulator"]

        if sim.status == "Idle":

            st.info(
                "Select your journey and press "
                "Start AI Navigation."
            )

            return

        # ----------------------------------------------------
        # NAVIGATION CONTROLS
        # ----------------------------------------------------

        st.subheader("3. Live Navigation")

        active = sim.status in [
            "Navigating",
            "Paused"
        ]

        c1, c2, c3 = st.columns(3)

        if c1.button(
            "⏸ Pause",
            disabled=sim.status != "Navigating",
            use_container_width=True,
            key="live_nav_pause"
        ):

            sim.pause()

            st.session_state[
                "live_nav_last_tick"
            ] = None

            st.rerun()
        if c2.button(
            "▶ Resume",
            disabled=sim.status != "Paused",
            use_container_width=True,
            key="live_nav_resume"
        ):

            sim.resume()

            st.session_state[
                "live_nav_last_tick"
            ] = time.perf_counter()

            st.rerun()
        if c3.button(
            "🚧 Block Road Ahead",
            disabled=(
                not active
                or len(sim.route) < 3
            ),
            use_container_width=True,
            key="live_nav_block_ahead"
        ):

            previous_count = len(sim.blocked_edges)

            sim.block_road_ahead(
                lookahead=3,
                both_directions=False
            )

            if len(sim.blocked_edges) > previous_count:

                st.toast("Road blockage introduced.")

            else:

                st.warning(
                    "Unable to close the selected road."
                )

        # ----------------------------------------------------
        # MANUAL ROAD CLOSURE
        # ----------------------------------------------------

        with st.expander("Advanced Road Closure Controls"):

            route_edges = list(
                zip(
                    sim.route[:-1],
                    sim.route[1:]
                )
            )

            # Exclude the road currently occupied by the car.
            if sim.segment_progress > 0:
                route_edges = route_edges[1:]

            available_edges = [
                edge for edge in route_edges
                if edge not in sim.blocked_edges
            ]

            if available_edges and active:

                selected_edge = st.selectbox(
                    "Select an upcoming road segment",
                    available_edges,
                    format_func=lambda edge: (
                        f"{edge[0]} → {edge[1]}"
                    ),
                    key="live_nav_manual_edge"
                )

                both_directions = st.checkbox(
                    "Close both directions",
                    key="live_nav_both_directions"
                )

                if st.button(
                    "Apply Selected Road Closure",
                    key="live_nav_apply_closure"
                ):

                    sim.add_blockage(
                        *selected_edge,
                        both_directions=both_directions
                    )

            else:

                st.caption(
                    "No upcoming road segments available "
                    "for closure."
                )

        # ----------------------------------------------------
        # DYNAMIC TRAFFIC UPDATE
        # ----------------------------------------------------

        if (
            traffic_enabled
            and dynamic_traffic
            and sim.status == "Navigating"
        ):

            last_update = st.session_state[
                "live_nav_last_traffic_update"
            ]

            if sim.elapsed_time - last_update >= 30:

                changed_edges = (
                    sim.traffic_manager.update_traffic(
                        change_rate=0.05
                    )
                )

                st.session_state[
                    "live_nav_last_traffic_update"
                ] = sim.elapsed_time

                sim.log(
                    f"Traffic refreshed across "
                    f"{len(changed_edges)} road segments."
                )


        # ----------------------------------------------------
        # AUTOMATIC MULTIPLE ROAD BLOCKAGES
        # ----------------------------------------------------

        if (
            automatic_blockage
            and sim.status == "Navigating"
            and sim.automatic_blockage_count < maximum_auto_blockages
        ):
            progress = sim.get_metrics().get("progress_percent") or 0.0
            first_blockage = sim.automatic_blockage_count == 0
            interval_completed = (
                sim.elapsed_time - sim.last_automatic_blockage_time
                >= blockage_interval
            )
            if (first_blockage and progress >= blockage_threshold) or (
                not first_blockage and interval_completed
            ):
                if sim.generate_random_blockage(
                    minimum_lookahead=1,
                    maximum_lookahead=8,
                    both_directions=blockage_both_directions
                ):
                    st.toast(f"Automatic blockage #{sim.automatic_blockage_count} triggered.")

        # ----------------------------------------------------
        # TIME-BASED CONTINUOUS VEHICLE MOVEMENT
        # ----------------------------------------------------

        current_tick = time.perf_counter()

        previous_tick = st.session_state.get(
            "live_nav_last_tick"
        )

        if sim.status == "Navigating":

            if previous_tick is None:

                previous_tick = current_tick

            # Actual elapsed real-world time.
            real_delta = max(
                0.0,
                current_tick - previous_tick
            )

            # Prevent excessive movement after browser
            # inactivity or temporary rendering delays.
            real_delta = min(real_delta, 1.0)

            # Convert real time into simulation time.
            simulation_delta = (
                real_delta * playback_speed
            )

            st.session_state[
                "live_nav_last_tick"
            ] = current_tick

            if simulation_delta > 0:

                sim.advance(
                    delta_seconds=simulation_delta
                )

        else:

            st.session_state[
                "live_nav_last_tick"
            ] = None

        # Persist before the terminal-state rerun so the journey
        # is not lost if the user immediately changes pages.
        memory_saved = persist_terminal_journey(sim)

        # Stop automatic fragment refresh when the
        # navigation journey reaches a terminal state.
        if (
            refresh_interval is not None
            and sim.status in ["Arrived", "Failed"]
        ):

            st.session_state[
                "live_nav_last_tick"
            ] = None

            st.rerun()

        metrics = sim.get_metrics()


        # ----------------------------------------------------
        # LIVE JOURNEY METRICS
        # ----------------------------------------------------

        status = metrics["status"]

        if status == "Arrived":

            st.success(
                "🏁 Destination reached successfully!"
            )

        elif status == "Failed":

            st.error(
                "Navigation failed. Check the event log."
            )

        elif status == "Paused":

            st.warning("Navigation paused.")

        else:

            st.info(
                f"Status: {status} | "
                f"Active planner: {metrics['algorithm']}"
            )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Actual Vehicle Speed",
            f"{metrics['effective_speed_kmh']:.1f} km/h",
            delta=(
                f"Base: {metrics['speed_kmh']:.0f} km/h"
            ),
            delta_color="off"
        )

        m2.metric(
            "Distance Travelled",
            format_distance(
                metrics["distance_travelled_m"]
            )
        )

        m3.metric(
            "Remaining Distance",
            format_distance(
                metrics["remaining_distance_m"]
            )
        )

        m4.metric(
            "Remaining ETA",
            format_duration(
                metrics["remaining_time_sec"]
            )
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Elapsed Driving Time",
            format_duration(
                metrics["elapsed_time_sec"]
            )
        )

        m2.metric(
            "Reroutes",
            metrics["reroute_count"]
        )

        m3.metric(
            "Blocked Directed Edges",
            metrics["blocked_edges"]
        )

        m4.metric(
            "Active Algorithm",
            metrics["algorithm"]
        )

        progress = metrics["progress_percent"]

        if progress is not None:

            st.progress(
                min(1.0, max(0.0, progress / 100)),
                text=f"Journey progress: {progress:.2f}%"
            )

    

        # ----------------------------------------------------
        # INTELLIGENT ROUTING ANALYTICS
        # ----------------------------------------------------

        st.subheader("Intelligent Routing Analytics")

        traffic_col1, traffic_col2, traffic_col3 = (
            st.columns(3)
        )

        traffic_col1.metric(
            "Traffic Evaluations",
            metrics["traffic_evaluation_count"]
        )

        traffic_col2.metric(
            "Traffic Reroutes",
            metrics["traffic_reroute_count"]
        )

        traffic_col3.metric(
            "Estimated Cumulative Savings",
            format_duration(
                metrics["estimated_time_saved_sec"]
            )
        )
        # ----------------------------------------------------
        # LIVE GEOGRAPHIC MAP
        # ----------------------------------------------------

        st.subheader("4. Live Vehicle Tracking")

        map_col1, map_col2 = st.columns(2)

        with map_col1:

            follow_vehicle = st.checkbox(
                "Follow vehicle automatically",
                value=False,
                key="live_nav_follow_vehicle"
            )

        with map_col2:

            show_traffic = st.checkbox(
                "Show live traffic conditions",
                value=True,
                key="live_nav_show_traffic"
            )

        render_navigation_map(
            simulator=sim,
            follow_vehicle=follow_vehicle,
            height=600,
            journey_id=st.session_state[
                "live_nav_journey_id"
            ],
            key="live_nav_persistent_map",
            show_traffic=(
                show_traffic and traffic_enabled
            )
        )

        if show_traffic and traffic_enabled:

            st.markdown("**Traffic Conditions Legend**")

            legend_cols = st.columns(4)

            legend_cols[0].markdown(
                "🟢 Free Flow"
            )

            legend_cols[1].markdown(
                "🟡 Moderate"
            )

            legend_cols[2].markdown(
                "🟠 Heavy"
            )

            legend_cols[3].markdown(
                "🔴 Severe"
            )

            st.caption(
                "Traffic conditions are simulated "
                "and do not represent real-time "
                "Bengaluru traffic data."
            )

        decision = metrics.get(
            "last_traffic_decision"
        )

        if decision:

            if decision.get("switch_route"):

                st.success(
                    "Latest traffic evaluation: "
                    "Faster alternative selected."
                )

            else:

                st.info(
                    "Latest traffic evaluation: "
                    + decision.get(
                        "reason",
                        "Current route retained."
                    )
                )

            if (
                decision.get("current_eta_sec") is not None
                and decision.get("alternative_eta_sec") is not None
                and decision.get("improvement_percent") is not None
            ):

                decision_col1, decision_col2, decision_col3 = (
                    st.columns(3)
                )

                decision_col1.metric(
                    "Previous ETA",
                    format_duration(
                        decision["current_eta_sec"]
                    )
                )

                decision_col2.metric(
                    "Alternative ETA",
                    format_duration(
                        decision["alternative_eta_sec"]
                    )
                )

                decision_col3.metric(
                    "Potential Improvement",
                    f"{decision['improvement_percent']:.1f}%"
                )

        st.subheader("Dynamic Road Blockage Analytics")
        b1, b2, b3 = st.columns(3)
        b1.metric("Automatic Blockage Events", metrics["automatic_blockage_count"])
        b2.metric("Blocked Directed Edges", metrics["blocked_edges"])
        b3.metric("Remaining Automatic Blockages", max(0, maximum_auto_blockages - metrics["automatic_blockage_count"]) if automatic_blockage else 0)
        if (automatic_blockage and sim.status == "Navigating"
            and 0 < sim.automatic_blockage_count < maximum_auto_blockages):
            next_time = max(0.0, blockage_interval - (sim.elapsed_time - sim.last_automatic_blockage_time))
            st.caption("Next automatic blockage eligible in: " + format_duration(next_time))

        # ----------------------------------------------------
        # AGENT PERFORMANCE
        # ----------------------------------------------------

        st.subheader("5. AI Agent Performance")

        a1, a2, a3, a4 = st.columns(4)

        a1.metric(
            "DQN Successful Plans",
            metrics["dqn_success_count"]
        )

        a2.metric(
            "DQN Failed Plans",
            metrics["dqn_failure_count"]
        )

        a3.metric(
            "A* Fallbacks",
            metrics["fallback_count"]
        )

        a4.metric(
            "Revisited Nodes",
            metrics["revisited_nodes"]
        )

        if metrics["fallback_count"] > 0:

            st.warning(
                "A* fallback has been used during "
                "this journey."
            )

        # ----------------------------------------------------
        # EXPLAINABLE AI — DECISION INTELLIGENCE
        # ----------------------------------------------------

        render_decision_intelligence(metrics)

        # ----------------------------------------------------
        # LIVE AGENT EVENT LOG
        # ----------------------------------------------------

        st.subheader("7. Agent Event Log")

        if sim.events:

            event_df = pd.DataFrame(sim.events)

            event_df = event_df.rename(
                columns={
                    "time": "Simulation Time (s)",
                    "event": "Agent Activity"
                }
            )

            st.dataframe(
                event_df.iloc[::-1],
                hide_index=True,
                use_container_width=True,
                height=280
            )

        # ----------------------------------------------------
        # FINAL JOURNEY REPORT
        # ----------------------------------------------------

        if status in ["Arrived", "Failed"]:

            st.divider()

            st.subheader("8. Final Journey Report")

            if memory_saved:
                st.success("Journey saved to agent memory.")

            report = pd.DataFrame(
                {
                    "Metric": [
                        "Journey Status",
                        "Final Algorithm",
                        "Original Distance",
                        "Actual Distance Travelled",
                        "Additional Distance",
                        "Driving Time",
                        "Rerouting Events",
                        "Blocked Directed Edges",
                        "Automatic Blockage Events",
                        "Successful DQN Plans",
                        "Failed DQN Plans",
                        "A* Fallbacks",
                        "Recorded AI Decisions",
                        "Unique Nodes Visited",
                        "Revisited Nodes"
                    ],
                    "Result": [
                        status,
                        metrics["algorithm"],
                        format_distance(
                            metrics["original_distance_m"]
                        ),
                        format_distance(
                            metrics["distance_travelled_m"]
                        ),
                        (
                            f"{metrics['additional_distance_m']:.2f} m"
                            if metrics["additional_distance_m"]
                            is not None
                            else "Unavailable"
                        ),
                        format_duration(
                            metrics["elapsed_time_sec"]
                        ),
                        str(metrics["reroute_count"]),
                        str(metrics["blocked_edges"]),
                        str(metrics["automatic_blockage_count"]),
                        str(metrics["dqn_success_count"]),
                        str(metrics["dqn_failure_count"]),
                        str(metrics["fallback_count"]),
                        str(metrics.get("decision_count", 0)),
                        str(metrics["unique_nodes_visited"]),
                        str(metrics["revisited_nodes"])
                    ]
                }
            )

            st.dataframe(
                report,
                hide_index=True,
                use_container_width=True
            )

            if status == "Arrived":

                comparison = pd.DataFrame(
                    {
                        "Route": [
                            "Original Planned Route",
                            "Actual Journey"
                        ],
                        "Distance (m)": [
                            metrics["original_distance_m"],
                            metrics["distance_travelled_m"]
                        ]
                    }
                )

                fig = px.bar(
                    comparison,
                    x="Route",
                    y="Distance (m)",
                    color="Route",
                    text_auto=".2f",
                    title="Road Blockage Impact on Journey",
                    color_discrete_sequence=[
                        "#9CA3AF",
                        "#00C853"
                    ]
                )

                fig.update_layout(
                    template="plotly_dark",
                    showlegend=False,
                    height=350
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="live_nav_final_chart"
                )

            st.download_button(
                "Download Journey Report",
                data=report.to_csv(index=False),
                file_name="navigation_journey_report.csv",
                mime="text/csv",
                key="live_nav_download_report"
            )

            st.download_button(
                "Download Agent Event Log",
                data=pd.DataFrame(
                    sim.events
                ).to_csv(index=False),
                file_name="navigation_event_log.csv",
                mime="text/csv",
                key="live_nav_download_events"
            )

    render_live_navigation()


# ============================================================
# SECTION 17 ENDS HERE
# ============================================================

# ============================================================
# JOURNEY HISTORY AND PERSISTENT AGENT MEMORY
# ============================================================

elif page == "Journey History":

    st.title("Agent Memory & Journey History")

    try:
        memory = load_agent_memory()
        summary = memory.get_summary()
        journeys = memory.get_journeys(limit=500)
    except Exception as exc:
        st.error(f"Unable to access agent memory: {exc}")
        st.stop()

    st.subheader("1. Agent Memory Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Journeys", summary["total_journeys"])
    c2.metric("Successful Journeys", summary["successful_journeys"])
    c3.metric("Failed Journeys", summary["failed_journeys"])
    c4.metric("Success Rate", f"{summary['success_rate_pct']:.2f}%")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recorded AI Decisions", summary["total_decisions"])
    c2.metric("Total Reroutes", summary["total_reroutes"])
    c3.metric("A* Fallbacks", summary["total_fallbacks"])
    c4.metric("Total Distance", f"{summary['total_distance_m'] / 1000:.2f} km")

    if not journeys:
        st.info(
            "No journeys have been recorded. Complete an AI navigation "
            "journey to initialize the agent's memory."
        )
        st.stop()

    history_df = pd.DataFrame(journeys)

    st.caption(
        "Overview metrics cover all stored dashboard journeys. "
        "Charts and history show the latest 500 records. "
        "Previously evaluated or abandoned journeys are not automatically imported."
    )

    st.divider()
    st.subheader("2. Historical Agent Performance")

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Average Successful Distance",
        f"{summary['avg_distance_m'] / 1000:.2f} km"
    )
    c2.metric(
        "Average Successful Journey Time",
        f"{summary['avg_journey_time_sec'] / 60:.2f} min"
    )
    c3.metric(
        "Estimated Cumulative Time Saved",
        f"{summary['total_estimated_time_saved_sec'] / 60:.2f} min"
    )

    col1, col2 = st.columns(2)

    with col1:
        status_counts = pd.DataFrame({
            "Status": ["Arrived", "Failed"],
            "Journeys": [
                summary["successful_journeys"],
                summary["failed_journeys"]
            ]
        })
        fig = px.pie(
            status_counts, names="Status", values="Journeys",
            hole=0.5, title="Journey Outcomes (All Records)",
            color="Status",
            color_discrete_map={"Arrived": "#22C55E", "Failed": "#EF4444"}
        )
        fig.update_layout(template="plotly_dark", height=350)
        st.plotly_chart(fig, use_container_width=True, key="memory_outcome_chart")

    with col2:
        algorithm_counts = (
            history_df["algorithm"].fillna("Unavailable")
            .value_counts().rename_axis("Algorithm")
            .reset_index(name="Journeys")
        )
        fig = px.bar(
            algorithm_counts, x="Algorithm", y="Journeys",
            color="Algorithm", title="Final Routing Algorithm", text_auto=True
        )
        fig.update_layout(template="plotly_dark", height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True, key="memory_algorithm_chart")

    st.subheader("3. Agent Performance Over Time")

    chart_df = history_df.copy()
    chart_df["created_at"] = pd.to_datetime(
        chart_df["created_at"], utc=True, errors="coerce"
    )
    chart_df = chart_df.sort_values("created_at")
    chart_df["Journey"] = range(1, len(chart_df) + 1)
    col1, col2 = st.columns(2)

    with col1:
        fig = px.line(
            chart_df, x="Journey", y="elapsed_time_sec",
            color="status", markers=True, title="Journey Duration History",
            color_discrete_map={"Arrived": "#22C55E", "Failed": "#EF4444"}
        )
        fig.update_layout(
            template="plotly_dark", yaxis_title="Driving time (seconds)", height=350
        )
        st.plotly_chart(fig, use_container_width=True, key="memory_duration_chart")

    with col2:
        fig = px.line(
            chart_df, x="Journey", y="reroute_count",
            markers=True, title="Rerouting History"
        )
        fig.update_layout(
            template="plotly_dark", yaxis_title="Rerouting events", height=350
        )
        st.plotly_chart(fig, use_container_width=True, key="memory_reroute_chart")

    st.divider()
    st.subheader("4. Stored Journey History")

    status_filter = st.selectbox(
        "Filter journey status", ["All Journeys", "Arrived", "Failed"],
        key="memory_status_filter"
    )

    filtered = (
        history_df if status_filter == "All Journeys"
        else history_df[history_df["status"] == status_filter]
    )

    display_columns = [
        "created_at", "status", "algorithm", "distance_m", "elapsed_time_sec",
        "reroute_count", "blocked_edges", "decision_count"
    ]

    labels = {
        "created_at": "Saved at (UTC)", "status": "Status",
        "algorithm": "Final Algorithm", "distance_m": "Distance (m)",
        "elapsed_time_sec": "Driving Time (s)", "reroute_count": "Reroutes",
        "blocked_edges": "Blocked Edges", "decision_count": "AI Decisions"
    }

    st.dataframe(
        filtered[display_columns].rename(columns=labels),
        use_container_width=True, hide_index=True
    )

    if not filtered.empty:

        st.subheader("5. Journey Memory Inspector")

        journey_labels = {
            row["journey_id"]: (
                f"{row['created_at']} | {row['status']} | "
                f"{row['distance_m']:.0f} m | {row['journey_id'][:8]}"
            )
            for _, row in filtered.iterrows()
        }

        selected_id = st.selectbox(
            "Select a historical journey", options=list(journey_labels),
            format_func=lambda journey_id: journey_labels[journey_id],
            key="memory_selected_journey"
        )

        try:
            journey = memory.get_journey(selected_id)
        except Exception as exc:
            journey = None
            st.warning(f"Unable to open selected journey: {exc}")

        if journey:

            c1, c2, c3 = st.columns(3)
            c1.metric("Journey Status", journey["status"])
            c2.metric("Distance Travelled", f"{journey['distance_m']:.2f} m")
            c3.metric("Total Decisions", journey["decision_count"])

            start_col, destination_col = st.columns(2)
            with start_col:
                st.markdown("**Starting location (projected coordinates)**")
                st.code(journey["start_node"], language=None)
            with destination_col:
                st.markdown("**Destination (projected coordinates)**")
                st.code(journey["destination_node"], language=None)

            with st.expander("Recorded AI Decisions", expanded=True):
                decisions = journey.get("decisions") or []
                if not decisions:
                    st.info("No decisions were recorded for this journey.")
                for decision in decisions:
                    st.markdown("**" + str(decision.get("category", "Decision")) + "**")
                    for field in ("algorithm", "trigger", "reason", "action", "outcome"):
                        st.write(f"**{field.title()}:**", decision.get(field, "Unavailable"))
                    if decision.get("evidence"):
                        st.json(decision["evidence"])
                    st.divider()

            with st.expander("Historical Navigation Event Log"):
                st.dataframe(
                    pd.DataFrame(journey.get("events") or []),
                    hide_index=True, use_container_width=True
                )

            with st.expander("Complete Journey Metrics"):
                st.json(journey.get("metrics") or {})

            st.download_button(
                "Export Selected Journey (JSON)",
                data=json.dumps(journey, indent=4, default=str),
                file_name="historical_journey.json", mime="application/json",
                key="memory_export_journey"
            )
    else:
        st.info("No journeys match the selected filter.")

    st.divider()
    st.subheader("6. Export Agent Memory")
    st.download_button(
        "Download Journey History (CSV)",
        data=filtered.to_csv(index=False),
        file_name="agent_journey_history.csv", mime="text/csv",
        key="memory_export_csv"
    )


# ============================================================
# 18. ROAD CLOSURES PAGE
# ============================================================

elif page == "Road Closures":

    st.title("🚧 Road Closure Simulation")

    st.write(
        "Simulate a road closure and observe how the routing "
        "system responds."
    )

    if G is None or map_data is None:

        st.error(
            "Road network unavailable."
        )

    else:

        graph = get_navigation_graph()

        if graph is None:

            st.error(
                "Navigation graph unavailable."
            )

        else:

            st.subheader(
                "Select a Road Connection"
            )

            edges = list(graph.edges)

            if not edges:

                st.warning(
                    "No road connections available."
                )

            else:

                edge_options = [
                    f"{index}: {u} → {v}"
                    for index, (u, v) in enumerate(edges)
                ]

                selected_index = st.selectbox(
                    "Select a directed road edge to close",
                    range(len(edges)),
                    format_func=lambda i: edge_options[i]
                )

                blocked_edge = edges[selected_index]

                col1, col2 = st.columns(2)

                col1.metric(
                    "Selected Road",
                    f"{blocked_edge[0]} → {blocked_edge[1]}"
                )

                col2.metric(
                    "Road Length",
                    f"{get_edge_weight(graph, *blocked_edge):.2f} m"
                )

                st.markdown("---")

                st.subheader(
                    "Select Start and Destination"
                )

                start = st.selectbox(
                    "Start Node",
                    get_valid_graph_nodes(graph),
                    key="closure_start"
                )

                destination = st.selectbox(
                    "Destination Node",
                    get_valid_graph_nodes(graph),
                    key="closure_destination"
                )

                if st.button(
                    "Simulate Road Closure",
                    type="primary",
                    use_container_width=True
                ):

                    if start == destination:

                        st.error(
                            "Choose different start and destination nodes."
                        )

                    else:

                        baseline = run_astar(
                            graph,
                            start,
                            destination
                        )

                        modified_graph = remove_blocked_edges(
                            graph,
                            [blocked_edge]
                        )

                        alternative = run_astar(
                            modified_graph,
                            start,
                            destination
                        )

                        st.session_state[
                            "closure_results"
                        ] = {
                            "baseline": baseline,
                            "alternative": alternative,
                            "edge": blocked_edge
                        }

                results = st.session_state.get(
                    "closure_results"
                )

                if results:

                    baseline = results["baseline"]
                    alternative = results["alternative"]

                    st.markdown("---")

                    st.subheader(
                        "Closure Impact"
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Original Distance",
                        (
                            f"{baseline['distance']:.2f} m"
                            if baseline["success"]
                            else "No route"
                        )
                    )

                    col2.metric(
                        "Alternative Distance",
                        (
                            f"{alternative['distance']:.2f} m"
                            if alternative["success"]
                            else "No route"
                        )
                    )

                    if baseline["success"] and alternative["success"]:

                        additional_distance = (
                            alternative["distance"] -
                            baseline["distance"]
                        )

                        st.metric(
                            "Additional Distance",
                            f"{additional_distance:.2f} m"
                        )

                    elif not alternative["success"]:

                        st.error(
                            "No alternative route exists after the closure."
                        )

                    route_map = create_base_map(
                        map_data["center_lat"],
                        map_data["center_lon"]
                    )

                    add_road_network_layer(
                        route_map,
                        map_data
                    )

                    add_closure_to_map(
                        route_map,
                        results["edge"]
                    )

                    if baseline["success"]:

                        add_route_to_map(
                            route_map,
                            baseline["path"],
                            color="#00FF00",
                            name="Original Route"
                        )

                    if alternative["success"]:

                        add_route_to_map(
                            route_map,
                            alternative["path"],
                            color="#FF8C00",
                            name="Alternative Route"
                        )

                    folium.LayerControl().add_to(route_map)

                    show_map(
                        route_map,
                        height=600,
                        key="closure_map"
                    )


# ============================================================
# 19. ALGORITHM COMPARISON PAGE
# ============================================================

elif page == "Algorithm Comparison":

    st.title("⚖️ Routing Algorithm Comparison")

    st.write(
        "Compare A*, Utility-Based Routing and the trained DQN "
        "on the same selected origin and destination."
    )

    if G is None:

        st.error(
            "Road network unavailable."
        )

    else:

        graph = get_navigation_graph()

        if graph is None:

            st.error(
                "Navigation graph unavailable."
            )

        else:

            nodes = get_valid_graph_nodes(graph)

            col1, col2 = st.columns(2)

            with col1:

                start = st.selectbox(
                    "Start Node",
                    nodes,
                    key="comparison_start"
                )

            with col2:

                destination = st.selectbox(
                    "Destination Node",
                    nodes,
                    key="comparison_destination"
                )

            closure_rate = st.slider(
                "Closure Rate (%)",
                min_value=0.0,
                max_value=5.0,
                value=0.0,
                step=0.5,
                key="comparison_closure"
            )

            if st.button(
                "Compare Algorithms",
                type="primary",
                use_container_width=True
            ):

                if start == destination:

                    st.error(
                        "Start and destination must differ."
                    )

                else:

                    results = {}

                    try:

                        # Apply one reproducible set of directed closures to
                        # A* and Utility; pass the same blocked edges to DQN.
                        import random
                        closure_count = int(
                            graph.number_of_edges() * (closure_rate / 100.0)
                        )
                        closure_rng = random.Random(20261103)
                        candidate_edges = [
                            edge for edge in graph.edges
                            if edge[0] != start and edge[1] != destination
                        ]
                        closure_count = min(closure_count, len(candidate_edges))
                        blocked_edges = (
                            closure_rng.sample(candidate_edges, closure_count)
                            if closure_count else []
                        )
                        comparison_graph = remove_blocked_edges(
                            graph, blocked_edges
                        )

                        results["A*"] = run_astar(
                            comparison_graph, start, destination
                        )
                        results["Utility"] = run_utility_router(
                            comparison_graph, start, destination
                        )

                        if MODEL_PATH.exists():
                            router = load_dqn_router()
                            st.session_state["dqn_router"] = router
                            results["DQN"] = run_dqn_router(
                                router, start, destination,
                                blocked_edges=blocked_edges
                            )

                        st.session_state["comparison_blocked_edges"] = blocked_edges

                        st.session_state[
                            "comparison_results"
                        ] = results

                    except Exception as exc:

                        st.error(
                            f"Comparison failed: {exc}"
                        )

            results = st.session_state.get(
                "comparison_results"
            )

            if results:

                st.markdown("---")

                rows = []

                for algorithm, result in results.items():

                    rows.append(
                        {
                            "Algorithm": algorithm,
                            "Success": result["success"],
                            "Distance (m)": round(
                                result["distance"], 2
                            ),
                            "Steps": result["steps"],
                            "Runtime (s)": round(
                                result["runtime"], 6
                            ),
                            "Reason": result["reason"]
                        }
                    )

                comparison_df = pd.DataFrame(rows)

                st.dataframe(
                    comparison_df,
                    use_container_width=True,
                    hide_index=True
                )

                successful = comparison_df[
                    comparison_df["Success"] == True
                ]

                if not successful.empty:

                    st.subheader(
                        "Distance Comparison"
                    )

                    fig = px.bar(
                        successful,
                        x="Algorithm",
                        y="Distance (m)",
                        color="Algorithm",
                        title="Route Distance by Algorithm"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.subheader(
                        "Execution Time Comparison"
                    )

                    fig = px.bar(
                        successful,
                        x="Algorithm",
                        y="Runtime (s)",
                        color="Algorithm",
                        title="Execution Time by Algorithm"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )


# ============================================================
# 20. PERFORMANCE ANALYTICS PAGE
# ============================================================

elif page == "Performance Analytics":

    st.title("📊 Performance Analytics")

    if evaluation_data is None:

        st.warning(
            "Evaluation CSV not found."
        )

        st.info(
            "Expected file: output/loop_aware_dqn_evaluation.csv"
        )

    else:

        st.subheader(
            "Evaluation Dataset"
        )

        st.dataframe(
            evaluation_data,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")

        numeric_columns = evaluation_data.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            selected_column = st.selectbox(
                "Select Performance Metric",
                numeric_columns
            )

            if "algorithm" in evaluation_data.columns:

                fig = px.box(
                    evaluation_data,
                    x="algorithm",
                    y=selected_column,
                    color="algorithm",
                    title=f"{selected_column} by Algorithm"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            elif "closure_rate" in evaluation_data.columns:

                fig = px.line(
                    evaluation_data,
                    x="closure_rate",
                    y=selected_column,
                    markers=True,
                    title=f"{selected_column} by Closure Rate"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "No recognized algorithm or closure-rate "
                    "column was found. Showing the selected metric."
                )

                fig = px.histogram(
                    evaluation_data,
                    x=selected_column,
                    title=f"Distribution of {selected_column}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


# ============================================================
# 21. TRAINING ANALYTICS PAGE
# ============================================================

elif page == "Training Analytics":

    st.title("🧠 DQN Training Analytics")

    if training_data is None:

        st.warning(
            "Training history CSV not found."
        )

        st.info(
            "Expected file: output/loop_aware_dqn_training_history.csv"
        )

    else:

        st.subheader(
            "Training History"
        )

        st.dataframe(
            training_data.tail(30),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")

        numeric_columns = training_data.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            st.subheader(
                "Training Metrics"
            )

            selected_metric = st.selectbox(
                "Select Training Metric",
                numeric_columns
            )

            x_axis = (
                "episode"
                if "episode" in training_data.columns
                else training_data.columns[0]
            )

            fig = px.line(
                training_data,
                x=x_axis,
                y=selected_metric,
                title=f"{selected_metric} During Training"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Show multiple training metrics where available.

            preferred_metrics = [
                "reward",
                "mean_reward",
                "loss",
                "epsilon",
                "steps",
                "success_rate"
            ]

            available_metrics = [
                column
                for column in preferred_metrics
                if column in training_data.columns
            ]

            if available_metrics:

                st.subheader(
                    "Additional Training Metrics"
                )

                for metric in available_metrics:

                    fig = px.line(
                        training_data,
                        x=x_axis,
                        y=metric,
                        title=metric.replace("_", " ").title()
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

        else:

            st.info(
                "No numeric training metrics were found."
            )


# ============================================================
# 22. FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "GDA + AI | Intelligent Road Network Navigation System"
)

st.caption(
    "Geospatial Analytics • Graph Algorithms • "
    "Deep Reinforcement Learning"
)