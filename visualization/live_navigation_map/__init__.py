
from pathlib import Path

import streamlit.components.v1 as components
from pyproj import Transformer


# ============================================================
# COMPONENT CONFIGURATION
# ============================================================

FRONTEND_DIR = (
    Path(__file__).resolve().parent / "frontend"
)

_component = components.declare_component(
    "live_navigation_map",
    path=str(FRONTEND_DIR)
)

_transformer = Transformer.from_crs(
    "EPSG:32643",
    "EPSG:4326",
    always_xy=True
)


# ============================================================
# COORDINATE CONVERSION
# ============================================================

def to_geographic(node):

    if node is None:
        return None

    longitude, latitude = _transformer.transform(
        float(node[0]),
        float(node[1])
    )

    return [latitude, longitude]


def convert_path(path):

    return [
        to_geographic(node)
        for node in path
    ]


# ============================================================
# TRAFFIC VISUALIZATION
# ============================================================

def get_traffic_segments(simulator):

    traffic_manager = simulator.traffic_manager

    segments = []

    for (u, v), condition in traffic_manager.traffic.items():

        if (u, v) in simulator.blocked_edges:
            continue

        segments.append({
            "coordinates": [
                to_geographic(u),
                to_geographic(v)
            ],

            "condition": condition,

            "color": traffic_manager.COLORS.get(
                condition,
                "#22C55E"
            )
        })

    return segments


# ============================================================
# LIVE NAVIGATION MAP
# ============================================================

def render_navigation_map(
    simulator,
    follow_vehicle=False,
    height=600,
    journey_id=0,
    key="persistent_navigation_map",
    show_traffic=False
):

    position = simulator.get_vehicle_position()

    travelled = list(simulator.travelled_path)

    remaining = list(simulator.route)

    if position is not None:

        if travelled and position != travelled[-1]:

            travelled.append(position)

        if remaining:

            remaining[0] = position

    payload = {

        "vehicle": to_geographic(position),

        "start": to_geographic(simulator.start),

        "destination": to_geographic(
            simulator.destination
        ),

        "original": convert_path(
            simulator.original_route
        ),

        "travelled": convert_path(travelled),

        "remaining": convert_path(remaining),

        "closures": [
            convert_path(edge)
            for edge in simulator.blocked_edges
        ],

        "status": simulator.status,

        "algorithm": simulator.algorithm,

        "follow": follow_vehicle,

        "height": height,

        "journey_id": journey_id,

        "animation_ms": 450,

        "show_traffic": show_traffic,

        "traffic_segments": (
            get_traffic_segments(simulator)
            if show_traffic
            else []
        )
    }

    return _component(
        data=payload,
        key=key,
        default=None
    )
