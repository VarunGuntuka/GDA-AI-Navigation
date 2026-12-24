import ast
from collections import Counter
from pathlib import Path

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPH_FILE = PROJECT_ROOT / "output" / "directed_navigation_graph.graphml"


class RoadNavigationEnv(gym.Env):
    """
    Loop-aware directed road-routing environment.

    Features:
    - Directed road network from OpenStreetMap.
    - Random directed road closures.
    - Four-level curriculum learning.
    - Shortest-road-distance calculation using reverse Dijkstra.
    - Dynamic action masking.
    - Visit-history observations.
    - Revisit and immediate-backtracking penalties.
    - Potential-based reward shaping.
    """

    metadata = {"render_modes": []}

    # Initial experimental reward parameters.
    REVISIT_PENALTY = 0.15
    BACKTRACK_PENALTY = 0.35
    VISIT_COUNT_SCALE = 10.0

    def __init__(self, max_steps=300):
        super().__init__()

        if not GRAPH_FILE.exists():
            raise FileNotFoundError(
                f"Road graph not found: {GRAPH_FILE}"
            )

        print("Loading road network:", GRAPH_FILE)

        raw_graph = nx.read_graphml(GRAPH_FILE)
        self.graph = nx.DiGraph()

        for node, data in raw_graph.nodes(data=True):
            self.graph.add_node(
                tuple(ast.literal_eval(node)),
                **data
            )

        for u, v, data in raw_graph.edges(data=True):
            self.graph.add_edge(
                ast.literal_eval(u),
                ast.literal_eval(v),
                **data
            )

        # Validate edge weights.
        for u, v, data in self.graph.edges(data=True):

            weight = float(data.get("weight", 1.0))

            if not np.isfinite(weight) or weight <= 0:
                raise ValueError(
                    f"Invalid edge weight: {u} -> {v}"
                )

            data["weight"] = weight

        if self.graph.number_of_nodes() == 0:
            raise ValueError("The road graph contains no nodes.")

        # Largest strongly connected component.
        self.main_component = max(
            nx.strongly_connected_components(self.graph),
            key=len
        )

        self.valid_nodes = list(self.main_component)

        self.max_actions = max(
            sum(
                1
                for v in self.graph.successors(u)
                if v in self.main_component
            )
            for u in self.valid_nodes
        )

        # 9 global features + 8 features per possible action.
        self.observation_size = 9 + 8 * self.max_actions

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_size,),
            dtype=np.float32
        )

        self.action_space = spaces.Discrete(
            self.max_actions
        )

        self.max_steps = int(max_steps)

        if self.max_steps <= 0:
            raise ValueError(
                "max_steps must be a positive integer."
            )

        self.gamma = 0.99

        self.curriculum_ranges = {
            1: (100.0, 300.0),
            2: (300.0, 700.0),
            3: (700.0, 1500.0),
            4: (1500.0, float("inf")),
        }

        self.curriculum_level = 1

        self.current_node = None
        self.destination = None
        self.destination_node = None

        self.blocked_edges = set()
        self.steps = 0

        self.routing_graph = None
        self.distance_to_goal = {}

        self.shortest_path_distance = None
        self.curriculum_fallback = False
        self.closure_rate = 0.0

        # Episode-local movement history.
        self.visit_counts = Counter()
        self.previous_node = None

        print("Graph nodes:", self.graph.number_of_nodes())
        print("Graph directed edges:", self.graph.number_of_edges())
        print("Largest SCC nodes:", len(self.main_component))
        print("Maximum actions:", self.max_actions)
        print("Observation dimensions:", self.observation_size)

    # =========================================================
    # DISTANCE FUNCTIONS
    # =========================================================

    @staticmethod
    def euclidean_distance(a, b):

        return float(
            np.linalg.norm(
                np.asarray(a, dtype=np.float64)
                - np.asarray(b, dtype=np.float64)
            )
        )

    def _scaled_visit_count(self, count):
        """
        Convert visit count into a bounded feature in [0, 1].
        """

        count = max(0, int(count))

        return float(
            min(
                np.log1p(count)
                / np.log1p(self.VISIT_COUNT_SCALE),
                1.0
            )
        )

    # =========================================================
    # CURRICULUM
    # =========================================================

    def set_curriculum_level(self, level):

        if level not in self.curriculum_ranges:
            raise ValueError(
                "Curriculum level must be between 1 and 4."
            )

        self.curriculum_level = int(level)

    # =========================================================
    # GRAPH MANAGEMENT
    # =========================================================

    def _make_routing_graph(self):

        graph = self.graph.subgraph(
            self.main_component
        ).copy()

        graph.remove_edges_from(
            self.blocked_edges
        )

        return graph

    def _distances_to_destination(
        self,
        graph,
        destination
    ):

        # Reverse-graph Dijkstra calculates directed
        # shortest distances from every node to destination.

        reverse_graph = graph.reverse(copy=False)

        return nx.single_source_dijkstra_path_length(
            reverse_graph,
            destination,
            weight="weight"
        )

    # =========================================================
    # ROAD CLOSURES
    # =========================================================

    def _generate_closures(self, rate):

        rate = float(rate)

        if not 0.0 <= rate < 0.25:
            raise ValueError(
                "closure_rate must be in [0.0, 0.25)."
            )

        candidates = list(
            self.graph.subgraph(
                self.main_component
            ).edges()
        )

        count = int(
            round(len(candidates) * rate)
        )

        if count == 0:
            return set()

        indices = self.np_random.choice(
            len(candidates),
            size=min(count, len(candidates)),
            replace=False
        )

        return {
            candidates[int(i)]
            for i in indices
        }

    # =========================================================
    # START AND DESTINATION SAMPLING
    # =========================================================

    def _sample_route(
        self,
        graph,
        level,
        attempts=80
    ):

        minimum, maximum = self.curriculum_ranges[level]

        self.curriculum_fallback = False

        for _ in range(attempts):

            start = self.valid_nodes[
                int(
                    self.np_random.integers(
                        len(self.valid_nodes)
                    )
                )
            ]

            distances = nx.single_source_dijkstra_path_length(
                graph,
                start,
                weight="weight"
            )

            candidates = [
                (node, dist)
                for node, dist in distances.items()
                if node != start
                and minimum <= dist <= maximum
            ]

            if candidates:

                destination, distance = candidates[
                    int(
                        self.np_random.integers(
                            len(candidates)
                        )
                    )
                ]

                return start, destination, float(distance)

        # Fallback sampling.
        self.curriculum_fallback = True

        for _ in range(attempts):

            start = self.valid_nodes[
                int(
                    self.np_random.integers(
                        len(self.valid_nodes)
                    )
                )
            ]

            distances = nx.single_source_dijkstra_path_length(
                graph,
                start,
                weight="weight"
            )

            candidates = [
                (n, d)
                for n, d in distances.items()
                if n != start
            ]

            if candidates:

                target = (
                    minimum * 1.5
                    if not np.isfinite(maximum)
                    else (minimum + maximum) / 2
                )

                destination, distance = min(
                    candidates,
                    key=lambda item: abs(item[1] - target)
                )

                return start, destination, float(distance)

        raise RuntimeError(
            "Could not sample a reachable route after road closures."
        )

    # =========================================================
    # AVAILABLE NEIGHBOURS
    # =========================================================

    def available_neighbors(self, node):

        if node is None or self.routing_graph is None:
            return []

        neighbors = [
            v
            for v in self.routing_graph.successors(node)
            if v in self.distance_to_goal
        ]

        return sorted(neighbors)

    # =========================================================
    # ACTION MASKING
    # =========================================================

    def action_masks(self):

        mask = np.zeros(
            self.max_actions,
            dtype=bool
        )

        if self.current_node is None:
            return mask

        neighbors = self.available_neighbors(
            self.current_node
        )

        mask[:len(neighbors)] = True

        return mask

    # =========================================================
    # OBSERVATION GENERATION
    # =========================================================

    def get_observation(self):

        current = self.current_node
        destination = self.destination

        if current is None or destination is None:
            raise RuntimeError(
                "Cannot construct an observation before reset()."
            )

        dx = destination[0] - current[0]
        dy = destination[1] - current[1]

        euclidean = self.euclidean_distance(
            current,
            destination
        )

        road_distance = self.distance_to_goal.get(
            current,
            self.shortest_path_distance
        )

        neighbors = self.available_neighbors(current)

        current_visit_count = self.visit_counts.get(
            current,
            0
        )

        # -----------------------------------------------------
        # GLOBAL FEATURES: 9
        # -----------------------------------------------------

        state = [

            current[0] / 1_000_000.0,

            current[1] / 2_000_000.0,

            destination[0] / 1_000_000.0,

            destination[1] / 2_000_000.0,

            dx / 5_000.0,

            dy / 5_000.0,

            euclidean / 5_000.0,

            min(
                float(road_distance),
                20_000.0
            ) / 20_000.0,

            # Current intersection visit history.
            self._scaled_visit_count(
                current_visit_count
            )

        ]

        # -----------------------------------------------------
        # NEIGHBOUR FEATURES: 8 PER ACTION
        # -----------------------------------------------------

        for i in range(self.max_actions):

            if i < len(neighbors):

                neighbor = neighbors[i]

                edge_distance = float(
                    self.routing_graph[current][neighbor]["weight"]
                )

                neighbor_euclidean = self.euclidean_distance(
                    neighbor,
                    destination
                )

                neighbor_road = float(
                    self.distance_to_goal[neighbor]
                )

                neighbor_visit_count = self.visit_counts.get(
                    neighbor,
                    0
                )

                is_previous_node = (
                    neighbor == self.previous_node
                )

                state.extend([

                    # Original six features.
                    (neighbor[0] - current[0]) / 1_000.0,

                    (neighbor[1] - current[1]) / 1_000.0,

                    edge_distance / 1_000.0,

                    neighbor_euclidean / 5_000.0,

                    min(
                        neighbor_road,
                        20_000.0
                    ) / 20_000.0,

                    1.0,

                    # New visit-history feature.
                    self._scaled_visit_count(
                        neighbor_visit_count
                    ),

                    # New immediate-backtracking feature.
                    float(is_previous_node)

                ])

            else:

                state.extend([0.0] * 8)

        observation = np.asarray(
            state,
            dtype=np.float32
        )

        if (
            observation.shape != (self.observation_size,)
            or not np.all(np.isfinite(observation))
        ):

            raise RuntimeError(
                "Environment generated an invalid observation."
            )

        return observation

    # =========================================================
    # RESET
    # =========================================================

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        options = options or {}

        if "curriculum_level" in options:

            self.set_curriculum_level(
                options["curriculum_level"]
            )

        self.closure_rate = float(
            options.get("closure_rate", 0.0)
        )

        requested_edges = options.get(
            "blocked_edges"
        )

        self.blocked_edges = (
            set(requested_edges)
            if requested_edges is not None
            else self._generate_closures(
                self.closure_rate
            )
        )

        # Keep only valid directed edges.
        self.blocked_edges = {

            (u, v)

            for u, v in self.blocked_edges

            if self.graph.has_edge(u, v)
            and u in self.main_component
            and v in self.main_component

        }

        # Retry if closures prevent route sampling.
        for attempt in range(12):

            self.routing_graph = self._make_routing_graph()

            try:

                (
                    self.current_node,
                    self.destination,
                    shortest
                ) = self._sample_route(
                    self.routing_graph,
                    self.curriculum_level
                )

                self.shortest_path_distance = shortest

                break

            except RuntimeError:

                if (
                    requested_edges is not None
                    or self.closure_rate == 0
                ):
                    raise

                self.blocked_edges = self._generate_closures(
                    self.closure_rate
                )

        else:

            raise RuntimeError(
                "Unable to create a reachable episode after closure retries."
            )

        self.destination_node = self.destination

        self.distance_to_goal = self._distances_to_destination(
            self.routing_graph,
            self.destination
        )

        self.steps = 0

        # Reset movement history for every episode.
        self.previous_node = None

        self.visit_counts = Counter()

        self.visit_counts[self.current_node] = 1

        if self.current_node not in self.distance_to_goal:

            raise RuntimeError(
                "Sampled start cannot reach destination."
            )

        observation = self.get_observation()

        info = {

            "start": self.current_node,

            "destination": self.destination,

            "curriculum_level": self.curriculum_level,

            "curriculum_fallback": self.curriculum_fallback,

            "shortest_path_distance": self.shortest_path_distance,

            "blocked_edge_count": len(self.blocked_edges),

            "closure_rate": self.closure_rate

        }

        if not np.any(self.action_masks()):

            raise RuntimeError(
                "Starting node has no valid actions."
            )

        return observation, info

    # =========================================================
    # STEP
    # =========================================================

    def step(self, action):

        neighbors = self.available_neighbors(
            self.current_node
        )

        if not neighbors:

            return (
                self.get_observation(),
                -5.0,
                True,
                False,
                {
                    "dead_end": True,
                    "reached_destination": False
                }
            )

        if (
            not self.action_space.contains(action)
            or int(action) >= len(neighbors)
            or int(action) < 0
        ):

            raise ValueError(
                f"Invalid action {action}; "
                f"valid actions are 0..{len(neighbors) - 1}."
            )

        previous = self.current_node

        next_node = neighbors[int(action)]

        edge_distance = float(
            self.routing_graph[previous][next_node]["weight"]
        )

        previous_potential = (
            -float(self.distance_to_goal[previous]) / 1000.0
        )

        # -----------------------------------------------------
        # VISIT HISTORY BEFORE MOVEMENT
        # -----------------------------------------------------

        visit_count_before = self.visit_counts.get(
            next_node,
            0
        )

        is_revisit = visit_count_before > 0

        is_immediate_backtrack = (
            next_node == self.previous_node
        )

        # -----------------------------------------------------
        # UPDATE POSITION AND HISTORY
        # -----------------------------------------------------

        self.previous_node = previous

        self.current_node = next_node

        self.visit_counts[next_node] += 1

        self.steps += 1

        reached = (
            self.current_node == self.destination
        )

        # -----------------------------------------------------
        # POTENTIAL-BASED REWARD SHAPING
        # -----------------------------------------------------

        if reached:

            next_potential = 0.0

        else:

            next_potential = (
                -float(
                    self.distance_to_goal[self.current_node]
                ) / 1000.0
            )

        shaping = (
            self.gamma * next_potential
            - previous_potential
        )

        # -----------------------------------------------------
        # LOOP-PREVENTION PENALTIES
        # -----------------------------------------------------

        # Do not double-count immediate backtracking.
        revisit_penalty = (

            self.REVISIT_PENALTY

            if is_revisit and not is_immediate_backtrack

            else 0.0

        )

        backtrack_penalty = (

            self.BACKTRACK_PENALTY

            if is_immediate_backtrack

            else 0.0

        )

        # -----------------------------------------------------
        # FINAL REWARD
        # -----------------------------------------------------

        reward = (

            -edge_distance / 1000.0

            + shaping

            - revisit_penalty

            - backtrack_penalty

        )

        if reached:

            reward += 10.0

        terminated = bool(reached)

        truncated = (
            self.steps >= self.max_steps
            and not terminated
        )

        if truncated:

            reward -= 5.0

        observation = self.get_observation()

        info = {

            "current_node": self.current_node,

            "destination": self.destination,

            "distance_remaining": self.euclidean_distance(
                self.current_node,
                self.destination
            ),

            "road_distance_remaining": (
                0.0
                if reached
                else float(
                    self.distance_to_goal[self.current_node]
                )
            ),

            "edge_distance": edge_distance,

            "steps": self.steps,

            "reached_destination": reached,

            "dead_end": False,

            "curriculum_level": self.curriculum_level,

            "blocked_edge_count": len(self.blocked_edges),

            # New diagnostic information.
            "visit_count": self.visit_counts[self.current_node],

            "is_revisit": is_revisit,

            "is_immediate_backtrack": is_immediate_backtrack,

            "revisit_penalty": revisit_penalty,

            "backtrack_penalty": backtrack_penalty

        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    def close(self):
        """No external resources currently need closing."""
        return None