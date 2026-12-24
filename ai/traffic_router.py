
from __future__ import annotations

import math
import networkx as nx


class TrafficAwareRouter:

    def __init__(
        self,
        graph,
        traffic_manager,
        minimum_improvement=0.15,
        minimum_saving_seconds=10.0
    ):

        self.graph = graph
        self.traffic_manager = traffic_manager

        self.minimum_improvement = float(
            minimum_improvement
        )

        self.minimum_saving_seconds = float(
            minimum_saving_seconds
        )

    # ====================================================
    # ROUTE TRAVEL TIME
    # ====================================================

    def estimate_travel_time(
        self,
        path,
        base_speed,
        blocked_edges=None
    ):

        blocked_edges = set(blocked_edges or [])

        if not path:
            return math.inf

        total_time = 0.0

        for u, v in zip(path[:-1], path[1:]):

            if (u, v) in blocked_edges:
                return math.inf

            if not self.graph.has_edge(u, v):
                return math.inf

            total_time += (
                self.traffic_manager.get_travel_time(
                    u,
                    v,
                    base_speed
                )
            )

        return total_time

    # ====================================================
    # ROUTE DISTANCE
    # ====================================================

    def estimate_distance(self, path):

        return sum(
            float(self.graph[u][v]["weight"])
            for u, v in zip(path[:-1], path[1:])
        )

    # ====================================================
    # FASTEST AVAILABLE ROUTE
    # ====================================================

    def find_fastest_route(
        self,
        start,
        destination,
        base_speed,
        blocked_edges=None
    ):

        blocked_edges = set(blocked_edges or [])

        base_speed = float(base_speed)

        if (
            not math.isfinite(base_speed)
            or base_speed <= 0
        ):
            raise ValueError("Invalid base speed.")

        graph = nx.subgraph_view(
            self.graph,
            filter_edge=lambda u, v: (
                (u, v) not in blocked_edges
            )
        )

        def travel_time_weight(u, v, attributes):

            return self.traffic_manager.get_travel_time(
                u,
                v,
                base_speed
            )

        try:

            path = nx.astar_path(
                graph,
                start,
                destination,
                heuristic=lambda u, v: 0.0,
                weight=travel_time_weight
            )

            return {
                "success": True,
                "path": path,
                "distance_m": self.estimate_distance(path),
                "travel_time_sec": (
                    self.estimate_travel_time(
                        path,
                        base_speed,
                        blocked_edges
                    )
                ),
                "algorithm": "Traffic-Aware A*"
            }

        except (
            nx.NetworkXNoPath,
            nx.NodeNotFound
        ):

            return {
                "success": False,
                "path": [],
                "distance_m": None,
                "travel_time_sec": None,
                "reason": "No available route."
            }

    # ====================================================
    # INTELLIGENT ROUTE COMPARISON
    # ====================================================

    def compare_routes(
        self,
        current_route,
        start,
        destination,
        base_speed,
        blocked_edges=None
    ):

        if (
            not current_route
            or current_route[0] != start
            or current_route[-1] != destination
        ):

            return {
                "switch_route": False,
                "reason": "Invalid current route."
            }

        current_eta = self.estimate_travel_time(
            current_route,
            base_speed,
            blocked_edges
        )

        alternative = self.find_fastest_route(
            start,
            destination,
            base_speed,
            blocked_edges
        )

        if not alternative["success"]:

            return {
                "switch_route": False,
                "reason": "No alternative route."
            }

        if not math.isfinite(current_eta):

            return {
                "switch_route": False,
                "reason": (
                    "Current route is blocked. "
                    "Use the blockage rerouting system."
                )
            }

        alternative_eta = alternative[
            "travel_time_sec"
        ]

        saving = max(
            0.0,
            current_eta - alternative_eta
        )

        improvement = (
            saving / current_eta
            if current_eta > 0
            else 0.0
        )

        different_route = (
            alternative["path"] != list(current_route)
        )

        should_switch = (
            different_route
            and improvement >= self.minimum_improvement
            and saving >= self.minimum_saving_seconds
        )

        return {
            "switch_route": should_switch,
            "current_route": list(current_route),
            "alternative_route": alternative["path"],
            "current_eta_sec": round(current_eta, 2),
            "alternative_eta_sec": round(
                alternative_eta, 2
            ),
            "time_saved_sec": round(saving, 2),
            "improvement_percent": round(
                improvement * 100, 2
            ),
            "current_distance_m": (
                self.estimate_distance(current_route)
            ),
            "alternative_distance_m": (
                alternative["distance_m"]
            ),
            "algorithm": "Traffic-Aware A*",
            "reason": (
                "Alternative provides sufficient time savings."
                if should_switch
                else "Retaining current route."
            )
        }
