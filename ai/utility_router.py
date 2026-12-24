"""
UTILITY-BASED ROAD ROUTING ALGORITHM

Project: Road Network Extraction and AI-Based Navigation

Purpose:
    Select a route through a directed road network using a utility-based
    decision-making approach.

This is a deterministic heuristic algorithm, NOT a trained ML model.

Utility factors:
    1. Progress towards destination
    2. Road travel cost
    3. Connectivity of the next road
    4. Previously visited nodes
    5. Immediate backtracking

Compatible with:
    - NetworkX DiGraph
    - RoadNavigationEnv
    - env.routing_graph
    - env.available_neighbors()

Usage:
    router = UtilityRouter(env.routing_graph)

    result = router.find_route(
        start=start,
        destination=destination,
        neighbor_provider=env.available_neighbors,
        max_steps=300
    )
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
# UTILITY-BASED ROUTER
# ============================================================

class UtilityRouter:

    """
    Greedy Utility-Based Route Selection.

    The algorithm evaluates available neighboring nodes and selects
    the node with the highest calculated utility score.

    Utility Formula:

        U(v) = 0.45 * Progress
             + 0.25 * EdgeEfficiency
             + 0.20 * Connectivity
             - 0.25 * RevisitPenalty
             - 0.15 * BacktrackPenalty

    The weights are heuristic design choices, not learned parameters.
    """

    def __init__(
        self,
        graph: nx.DiGraph,

        progress_weight: float = 0.45,

        edge_weight: float = 0.25,

        connectivity_weight: float = 0.20,

        revisit_weight: float = 0.25,

        backtrack_weight: float = 0.15,

        edge_reference_length: float = 500.0,
    ):

        if graph is None or graph.number_of_nodes() == 0:

            raise ValueError(
                "A non-empty NetworkX graph is required."
            )

        self.graph = graph

        # Utility weights
        self.progress_weight = progress_weight

        self.edge_weight = edge_weight

        self.connectivity_weight = connectivity_weight

        self.revisit_weight = revisit_weight

        self.backtrack_weight = backtrack_weight

        self.edge_reference_length = max(
            float(edge_reference_length),
            1.0
        )

        # Maximum outgoing degree for normalization
        self.max_out_degree = max(
            (
                self.graph.out_degree(node)
                for node in self.graph.nodes
            ),
            default=1
        )

        self.connectivity_denominator = max(
            math.log1p(self.max_out_degree),
            1.0
        )

    # ========================================================
    # 1. EUCLIDEAN DISTANCE
    # ========================================================

    @staticmethod
    def euclidean_distance(node_a, node_b):

        """
        Calculate straight-line distance between two coordinate nodes.

        Expected node format:
            (x, y)

        The graph uses projected coordinates in metres.
        """

        try:

            x1, y1 = float(node_a[0]), float(node_a[1])

            x2, y2 = float(node_b[0]), float(node_b[1])

            return math.hypot(
                x2 - x1,
                y2 - y1
            )

        except (TypeError, ValueError, IndexError):

            return None

    # ========================================================
    # 2. EDGE COST
    # ========================================================

    def get_edge_cost(self, source, destination):

        """
        Retrieve road travel cost.

        Your navigation environment stores road distance
        in the 'weight' edge attribute.

        Falls back to 'length' if weight is unavailable.
        """

        edge_data = self.graph.get_edge_data(
            source,
            destination
        )

        if edge_data is None:

            return float("inf")

        # Handle MultiDiGraph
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
    # 3. DESTINATION PROGRESS
    # ========================================================

    def calculate_progress(
        self,
        current,
        candidate,
        destination
    ):

        """
        Measures whether moving to the candidate node
        brings the agent closer to its destination.

        Positive value:
            Candidate is closer.

        Negative value:
            Candidate is farther away.

        Range:
            [-1, 1]
        """

        current_distance = self.euclidean_distance(
            current,
            destination
        )

        candidate_distance = self.euclidean_distance(
            candidate,
            destination
        )

        if (
            current_distance is None
            or candidate_distance is None
        ):

            return 0.0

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

        """
        Prefer shorter road segments.

        Formula:

            EdgeEfficiency = 1 / (1 + EdgeCost / ReferenceLength)

        The result lies between 0 and 1 for non-negative costs.
        """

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

    def calculate_connectivity(self, candidate):

        """
        Prefer nodes having more outgoing road connections.

        A higher outgoing degree can provide more future
        routing choices.

        Connectivity is normalized using logarithms.
        """

        degree = self.graph.out_degree(candidate)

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

        """
        Penalize previously visited nodes.

        The penalty increases with repeated visits
        and is capped at 1.
        """

        visits = visit_counts[candidate]

        return min(
            visits / 3.0,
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

        """
        Penalize immediately returning to the previous node.
        """

        if previous is not None and candidate == previous:

            return 1.0

        return 0.0

    # ========================================================
    # 8. UTILITY SCORE
    # ========================================================

    def calculate_utility(
        self,
        current,
        candidate,
        destination,
        visit_counts,
        previous=None
    ):

        """
        Calculate the total utility of selecting a candidate node.
        """

        progress = self.calculate_progress(
            current,
            candidate,
            destination
        )

        edge_efficiency = self.calculate_edge_efficiency(
            current,
            candidate
        )

        connectivity = self.calculate_connectivity(
            candidate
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
    # 9. SELECT BEST NEXT NODE
    # ========================================================

    def choose_next_node(
        self,
        current,
        destination,
        candidates,
        visit_counts,
        previous=None
    ):

        """
        Evaluate all available neighboring nodes.

        Select the candidate with the highest utility.

        repr(node) provides a deterministic tie-break.
        """

        if not candidates:

            return None

        candidate_scores = []

        for candidate in candidates:

            utility = self.calculate_utility(

                current=current,

                candidate=candidate,

                destination=destination,

                visit_counts=visit_counts,

                previous=previous

            )

            candidate_scores.append(
                (utility, repr(candidate), candidate)
            )

        # Highest utility first
        candidate_scores.sort(
            key=lambda item: (
                item[0],
                item[1]
            ),
            reverse=True
        )

        best_candidate = candidate_scores[0][2]

        return best_candidate

    # ========================================================
    # 10. COMPLETE ROUTE FINDING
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
        Generate a complete route using utility-based decisions.

        Parameters
        ----------
        start:
            Starting road-network node.

        destination:
            Target road-network node.

        neighbor_provider:
            Usually env.available_neighbors.

            This ensures that only currently available,
            destination-reachable neighbors are considered.

        max_steps:
            Maximum number of movements allowed.

        Returns
        -------
        UtilityRouteResult:
            path
            success
            distance
            steps
            reason
        """

        if start not in self.graph:

            return UtilityRouteResult(
                [],
                False,
                0.0,
                0,
                "start_not_in_graph"
            )

        if destination not in self.graph:

            return UtilityRouteResult(
                [],
                False,
                0.0,
                0,
                "destination_not_in_graph"
            )

        if start == destination:

            return UtilityRouteResult(
                [start],
                True,
                0.0,
                0,
                "success"
            )

        if max_steps <= 0:

            raise ValueError(
                "max_steps must be greater than zero."
            )

        # Use environment-provided neighbors when available.
        if neighbor_provider is None:

            def get_neighbors(node):

                return sorted(
                    self.graph.successors(node),
                    key=repr
                )

        else:

            get_neighbors = neighbor_provider

        # Initialize route
        current = start

        previous = None

        route = [start]

        visit_counts = Counter()

        visit_counts[start] = 1

        total_distance = 0.0

        # ====================================================
        # ROUTE CONSTRUCTION LOOP
        # ====================================================

        for step in range(max_steps):

            # Get available neighboring nodes
            candidates = list(
                get_neighbors(current)
            )

            # Ensure candidates are valid outgoing edges
            candidates = [

                node

                for node in candidates

                if self.graph.has_edge(
                    current,
                    node
                )

            ]

            # No available road
            if not candidates:

                return UtilityRouteResult(

                    route,

                    False,

                    total_distance,

                    len(route) - 1,

                    "no_available_neighbor"

                )

            # Select highest-utility node
            next_node = self.choose_next_node(

                current=current,

                destination=destination,

                candidates=candidates,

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

            # Calculate road distance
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

            # Update route distance
            total_distance += edge_cost

            # Move to next node
            previous = current

            current = next_node

            route.append(current)

            visit_counts[current] += 1

            # Destination reached
            if current == destination:

                return UtilityRouteResult(

                    route,

                    True,

                    total_distance,

                    len(route) - 1,

                    "success"

                )

        # Maximum steps exceeded
        return UtilityRouteResult(

            route,

            False,

            total_distance,

            len(route) - 1,

            "step_limit"

        )


# ============================================================
# END OF UTILITY ROUTER
# ============================================================