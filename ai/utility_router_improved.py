"""
IMPROVED UTILITY-BASED ROAD ROUTING ALGORITHM

Project:
    Road Network Extraction and AI-Based Navigation

Algorithm:
    Network-Distance-Aware Utility Routing with Loop Recovery

Improvements:
    1. Actual road-network distance instead of Euclidean distance.
    2. Stronger revisit and backtracking penalties.
    3. Preference for unvisited nodes.
    4. Loop detection and prevention.
    5. Shortest-path recovery when greedy decisions become inefficient.
    6. Route validation.

Compatible with:
    - NetworkX DiGraph
    - RoadNavigationEnv
    - Directed road networks
    - Blocked-edge routing graphs
"""

import math

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Optional, Hashable

import networkx as nx


# ============================================================
# TYPE DEFINITIONS
# ============================================================

Node = Hashable


# ============================================================
# ROUTE RESULT
# ============================================================

@dataclass
class UtilityRouteResult:

    path: list

    success: bool

    distance: float

    steps: int

    reason: str


# ============================================================
# IMPROVED UTILITY ROUTER
# ============================================================

class ImprovedUtilityRouter:

    """
    Network-Distance-Aware Utility-Based Router.

    Utility formula:

        U(v) = 0.45 * Progress
             + 0.25 * EdgeEfficiency
             + 0.20 * Connectivity
             - 0.35 * RevisitPenalty
             - 0.25 * BacktrackPenalty

    Progress is calculated using actual road-network distance.

    The router uses greedy utility selection first and shortest-path
    recovery when it cannot continue without revisiting nodes.
    """

    def __init__(
        self,
        graph: nx.DiGraph,

        progress_weight: float = 0.45,

        edge_weight: float = 0.25,

        connectivity_weight: float = 0.20,

        revisit_weight: float = 0.35,

        backtrack_weight: float = 0.25,

        edge_reference_length: float = 500.0,

    ):

        if graph is None or graph.number_of_nodes() == 0:

            raise ValueError(
                "A non-empty NetworkX graph is required."
            )

        if not graph.is_directed():

            raise ValueError(
                "ImprovedUtilityRouter requires a directed graph."
            )

        self.graph = graph

        self.progress_weight = progress_weight

        self.edge_weight = edge_weight

        self.connectivity_weight = connectivity_weight

        self.revisit_weight = revisit_weight

        self.backtrack_weight = backtrack_weight

        self.edge_reference_length = max(
            float(edge_reference_length),
            1.0
        )

        self.max_out_degree = max(
            (
                graph.out_degree(node)
                for node in graph.nodes
            ),
            default=1
        )

        self.connectivity_denominator = max(
            math.log1p(self.max_out_degree),
            1.0
        )

    # ========================================================
    # 1. EDGE COST
    # ========================================================

    def get_edge_cost(self, source, destination):

        edge_data = self.graph.get_edge_data(
            source,
            destination
        )

        if edge_data is None:

            return float("inf")

        # Support MultiDiGraph
        if self.graph.is_multigraph():

            costs = []

            for attributes in edge_data.values():

                cost = attributes.get(
                    "weight",
                    attributes.get("length", 1.0)
                )

                costs.append(float(cost))

            return min(costs) if costs else float("inf")

        cost = edge_data.get(
            "weight",
            edge_data.get("length", 1.0)
        )

        return float(cost)

    # ========================================================
    # 2. CALCULATE NETWORK DISTANCES
    # ========================================================

    def calculate_distance_to_goal(self, destination):

        """
        Calculate shortest directed road distance from every
        reachable node to the destination.

        Reverse-graph Dijkstra is used because the destination
        is the common endpoint.
        """

        reverse_graph = self.graph.reverse(copy=False)

        return nx.single_source_dijkstra_path_length(
            reverse_graph,
            destination,
            weight="weight"
        )

    # ========================================================
    # 3. NETWORK PROGRESS
    # ========================================================

    @staticmethod
    def calculate_progress(
        current,
        candidate,
        distance_to_goal
    ):

        """
        Measure progress using actual road-network distance.

        Positive:
            Candidate reduces remaining road distance.

        Negative:
            Candidate increases remaining road distance.
        """

        current_distance = distance_to_goal.get(
            current,
            float("inf")
        )

        candidate_distance = distance_to_goal.get(
            candidate,
            float("inf")
        )

        if not math.isfinite(current_distance):

            return 0.0

        if not math.isfinite(candidate_distance):

            return -1.0

        progress = (
            current_distance - candidate_distance
        ) / max(current_distance, 1.0)

        return max(
            -1.0,
            min(1.0, progress)
        )

    # ========================================================
    # 4. EDGE EFFICIENCY
    # ========================================================

    def calculate_edge_efficiency(
        self,
        current,
        candidate
    ):

        edge_cost = self.get_edge_cost(
            current,
            candidate
        )

        if (
            not math.isfinite(edge_cost)
            or edge_cost < 0
        ):

            return 0.0

        return 1.0 / (
            1.0
            + edge_cost / self.edge_reference_length
        )

    # ========================================================
    # 5. CONNECTIVITY
    # ========================================================

    def calculate_connectivity(
        self,
        candidate,
        distance_to_goal
    ):

        """
        Count outgoing connections that can reach the destination.
        """

        valid_neighbors = [

            neighbor

            for neighbor in self.graph.successors(candidate)

            if neighbor in distance_to_goal

        ]

        degree = len(valid_neighbors)

        connectivity = (
            math.log1p(degree)
            / self.connectivity_denominator
        )

        return max(
            0.0,
            min(1.0, connectivity)
        )

    # ========================================================
    # 6. REVISIT PENALTY
    # ========================================================

    @staticmethod
    def calculate_revisit_penalty(
        candidate,
        visit_counts
    ):

        visits = visit_counts[candidate]

        if visits == 0:

            return 0.0

        return min(
            visits / 2.0,
            1.0
        )

    # ========================================================
    # 7. BACKTRACKING PENALTY
    # ========================================================

    @staticmethod
    def calculate_backtrack_penalty(
        candidate,
        previous
    ):

        if previous is not None and candidate == previous:

            return 1.0

        return 0.0

    # ========================================================
    # 8. COMPLETE UTILITY SCORE
    # ========================================================

    def calculate_utility(
        self,
        current,
        candidate,
        distance_to_goal,
        visit_counts,
        previous=None
    ):

        progress = self.calculate_progress(
            current,
            candidate,
            distance_to_goal
        )

        edge_efficiency = self.calculate_edge_efficiency(
            current,
            candidate
        )

        connectivity = self.calculate_connectivity(
            candidate,
            distance_to_goal
        )

        revisit_penalty = self.calculate_revisit_penalty(
            candidate,
            visit_counts
        )

        backtrack_penalty = self.calculate_backtrack_penalty(
            candidate,
            previous
        )

        utility = (

            self.progress_weight * progress

            + self.edge_weight * edge_efficiency

            + self.connectivity_weight * connectivity

            - self.revisit_weight * revisit_penalty

            - self.backtrack_weight * backtrack_penalty

        )

        return float(utility)

    # ========================================================
    # 9. SELECT NEXT NODE
    # ========================================================

    def choose_next_node(
        self,
        current,
        candidates,
        distance_to_goal,
        visit_counts,
        previous=None
    ):

        if not candidates:

            return None

        # Prefer unvisited nodes whenever possible.
        unvisited = [

            node

            for node in candidates

            if visit_counts[node] == 0

        ]

        if unvisited:

            candidates = unvisited

        candidate_scores = []

        for candidate in candidates:

            utility = self.calculate_utility(

                current=current,

                candidate=candidate,

                distance_to_goal=distance_to_goal,

                visit_counts=visit_counts,

                previous=previous

            )

            candidate_scores.append(
                (utility, repr(candidate), candidate)
            )

        candidate_scores.sort(
            key=lambda item: (
                item[0],
                item[1]
            ),
            reverse=True
        )

        return candidate_scores[0][2]

    # ========================================================
    # 10. SHORTEST-PATH RECOVERY
    # ========================================================

    def recover_route(
        self,
        current,
        destination
    ):

        """
        Recover from greedy routing by calculating the shortest
        valid remaining path.

        The graph must already contain the active road closures.
        """

        try:

            recovery_path = nx.shortest_path(
                self.graph,
                source=current,
                target=destination,
                weight="weight",
                method="dijkstra"
            )

            return recovery_path

        except nx.NetworkXNoPath:

            return None

        except nx.NodeNotFound:

            return None

    # ========================================================
    # 11. RECOMPUTE ROUTE DISTANCE
    # ========================================================

    def calculate_route_distance(self, path):

        total_distance = 0.0

        for u, v in zip(path[:-1], path[1:]):

            edge_cost = self.get_edge_cost(u, v)

            if (
                not math.isfinite(edge_cost)
                or edge_cost < 0
            ):

                return float("inf")

            total_distance += edge_cost

        return total_distance

    # ========================================================
    # 12. ROUTE VALIDATION
    # ========================================================

    def validate_route(
        self,
        path,
        start,
        destination
    ):

        if not path:

            return False

        if path[0] != start:

            return False

        if path[-1] != destination:

            return False

        for u, v in zip(path[:-1], path[1:]):

            if not self.graph.has_edge(u, v):

                return False

        return True

    # ========================================================
    # 13. MAIN ROUTE FINDING
    # ========================================================

    def find_route(
        self,
        start: Node,
        destination: Node,

        neighbor_provider: Optional[
            Callable[[Node], list]
        ] = None,

        max_steps: int = 300

    ) -> UtilityRouteResult:

        """
        Generate a route using improved utility-based decisions.

        Parameters
        ----------
        start:
            Starting road-network node.

        destination:
            Target road-network node.

        neighbor_provider:
            Optional function returning valid outgoing neighbors.

            Useful for integrating with RoadNavigationEnv.

        max_steps:
            Maximum number of movements allowed.

        Returns
        -------
        UtilityRouteResult
        """

        # ----------------------------------------------------
        # Validate inputs
        # ----------------------------------------------------

        if start not in self.graph:

            return UtilityRouteResult(
                [], False, 0.0, 0,
                "start_not_in_graph"
            )

        if destination not in self.graph:

            return UtilityRouteResult(
                [], False, 0.0, 0,
                "destination_not_in_graph"
            )

        if max_steps <= 0:

            raise ValueError(
                "max_steps must be greater than zero."
            )

        if start == destination:

            return UtilityRouteResult(
                [start], True, 0.0, 0,
                "success"
            )

        # ----------------------------------------------------
        # Calculate network distances
        # ----------------------------------------------------

        distance_to_goal = self.calculate_distance_to_goal(
            destination
        )

        if start not in distance_to_goal:

            return UtilityRouteResult(
                [], False, 0.0, 0,
                "destination_unreachable"
            )

        # ----------------------------------------------------
        # Initialize routing
        # ----------------------------------------------------

        current = start

        previous = None

        route = [start]

        visit_counts = Counter()

        visit_counts[start] = 1

        total_distance = 0.0

        recovery_used = False

        # ----------------------------------------------------
        # Main greedy routing loop
        # ----------------------------------------------------

        for step in range(max_steps):

            if current == destination:

                return UtilityRouteResult(
                    route,
                    True,
                    total_distance,
                    len(route) - 1,
                    "success"
                )

            # Obtain valid neighbors
            if neighbor_provider is not None:

                candidates = list(
                    neighbor_provider(current)
                )

            else:

                candidates = list(
                    self.graph.successors(current)
                )

            # Validate outgoing connections
            candidates = [

                node

                for node in candidates

                if (
                    self.graph.has_edge(current, node)
                    and node in distance_to_goal
                )

            ]

            # Prefer unvisited candidates
            unvisited = [

                node

                for node in candidates

                if visit_counts[node] == 0

            ]

            # ------------------------------------------------
            # Recovery condition
            # ------------------------------------------------

            if not unvisited:

                recovery_path = self.recover_route(
                    current,
                    destination
                )

                if recovery_path is None:

                    return UtilityRouteResult(
                        route,
                        False,
                        total_distance,
                        len(route) - 1,
                        "recovery_failed"
                    )

                # Remove loops if recovery path intersects
                # previously visited route nodes.
                intersection_index = None

                for index, node in enumerate(route):

                    if node in recovery_path:

                        intersection_index = index

                        break

                if intersection_index is not None:

                    # Keep route only up to the intersection.
                    route = route[:intersection_index + 1]

                # Append recovery path after current position.
                if route[-1] in recovery_path:

                    recovery_index = recovery_path.index(
                        route[-1]
                    )

                    recovery_path = recovery_path[
                        recovery_index + 1:
                    ]

                route.extend(recovery_path)

                total_distance = self.calculate_route_distance(
                    route
                )

                recovery_used = True

                if not math.isfinite(total_distance):

                    return UtilityRouteResult(
                        route,
                        False,
                        total_distance,
                        len(route) - 1,
                        "invalid_recovery_route"
                    )

                if not self.validate_route(
                    route,
                    start,
                    destination
                ):

                    return UtilityRouteResult(
                        route,
                        False,
                        total_distance,
                        len(route) - 1,
                        "recovery_validation_failed"
                    )

                return UtilityRouteResult(
                    route,
                    True,
                    total_distance,
                    len(route) - 1,
                    "success_with_recovery"
                )

            # ------------------------------------------------
            # Select next node using utility
            # ------------------------------------------------

            next_node = self.choose_next_node(

                current=current,

                candidates=candidates,

                distance_to_goal=distance_to_goal,

                visit_counts=visit_counts,

                previous=previous

            )

            if next_node is None:

                return UtilityRouteResult(
                    route,
                    False,
                    total_distance,
                    len(route) - 1,
                    "no_valid_next_node"
                )

            # ------------------------------------------------
            # Validate edge cost
            # ------------------------------------------------

            edge_cost = self.get_edge_cost(
                current,
                next_node
            )

            if (
                not math.isfinite(edge_cost)
                or edge_cost < 0
            ):

                return UtilityRouteResult(
                    route,
                    False,
                    total_distance,
                    len(route) - 1,
                    "invalid_edge_cost"
                )

            # ------------------------------------------------
            # Move
            # ------------------------------------------------

            total_distance += edge_cost

            previous = current

            current = next_node

            route.append(current)

            visit_counts[current] += 1

            # ------------------------------------------------
            # Destination reached
            # ------------------------------------------------

            if current == destination:

                if not self.validate_route(
                    route,
                    start,
                    destination
                ):

                    return UtilityRouteResult(
                        route,
                        False,
                        total_distance,
                        len(route) - 1,
                        "route_validation_failed"
                    )

                return UtilityRouteResult(
                    route,
                    True,
                    total_distance,
                    len(route) - 1,
                    "success"
                )

        # ----------------------------------------------------
        # Maximum steps reached
        # ----------------------------------------------------

        return UtilityRouteResult(
            route,
            False,
            total_distance,
            len(route) - 1,
            "step_limit"
        )


# ============================================================
# BACKWARD-COMPATIBLE CLASS ALIAS
# ============================================================

UtilityRouter = ImprovedUtilityRouter


# ============================================================
# END OF IMPROVED UTILITY ROUTER
# ============================================================