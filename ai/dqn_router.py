"""
Loop-Aware Double DQN inference router.

Run a route query from the project root:
    python -c "from ai.dqn_router import DQNRouter; r=DQNRouter(); print(r.find_route((x1, y1), (x2, y2)))"

The project-level main.py is intentionally not modified.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Hashable, Iterable
import sys

import numpy as np
import torch

AI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AI_DIR.parent
MODEL_PATH = AI_DIR / "models" / "loop_aware_double_dqn.pth"

if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

from navigation_env import RoadNavigationEnv
from dqn_agent import DQNAgent


class DQNRouter:
    """Greedy inference wrapper around the trained Loop-Aware Double DQN."""

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        max_steps: int = 300,
    ):
        self.model_path = Path(model_path)
        self.max_steps = int(max_steps)

        if self.max_steps <= 0:
            raise ValueError("max_steps must be a positive integer.")

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained Loop-Aware DQN checkpoint not found:\n{self.model_path}"
            )

        self.env = RoadNavigationEnv(max_steps=self.max_steps)

        self.agent = DQNAgent(
            state_size=self.env.observation_space.shape[0],
            action_size=self.env.action_space.n,
        )
        self.agent.load(str(self.model_path), load_optimizer=False)
        self.agent.epsilon = 0.0
        self.agent.policy_network.eval()
        self.agent.target_network.eval()

        self._closed = False

        print("Loop-Aware DQN router ready.")
        print("Checkpoint:", self.model_path)
        print("Observation size:", self.env.observation_space.shape[0])
        print("Action size:", self.env.action_space.n)

    @staticmethod
    def _validate_node(node: Hashable, label: str) -> tuple:
        """Accept coordinate nodes represented as (x, y) tuples/lists."""
        if not isinstance(node, (tuple, list)) or len(node) != 2:
            raise ValueError(
                f"{label} must be a coordinate pair (x, y); received {node!r}."
            )
        try:
            return (float(node[0]), float(node[1]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must contain numeric coordinates.") from exc

    def find_route(
        self,
        start: Hashable,
        destination: Hashable,
        *,
        closure_rate: float = 0.0,
        blocked_edges: Iterable[tuple] | None = None,
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> dict:
        """
        Find a route between explicit graph nodes.

        Args:
            start: Start coordinate node, e.g. (x, y).
            destination: Destination coordinate node, e.g. (x, y).
            closure_rate: Random directed-edge closure fraction in [0, 0.25).
            blocked_edges: Optional iterable of directed (u, v) edges to close.
                           If supplied, it overrides random closure generation.
            seed: Optional seed for reproducible random closures.
            max_steps: Optional per-query step limit.

        Returns:
            Dictionary containing success, path, distance, steps, route stretch,
            reason, blocked-edge count, and shortest-path distance.
        """
        if self._closed:
            raise RuntimeError("This DQNRouter has been closed.")

        start = self._validate_node(start, "start")
        destination = self._validate_node(destination, "destination")

        if start == destination:
            return {
                "success": True,
                "path": [start],
                "distance_m": 0.0,
                "shortest_path_distance_m": 0.0,
                "route_stretch": 1.0,
                "steps": 0,
                "reason": "start_is_destination",
                "blocked_edge_count": 0,
            }

        if start not in self.env.main_component:
            raise ValueError("Start node is not in the navigation graph's largest SCC.")
        if destination not in self.env.main_component:
            raise ValueError(
                "Destination node is not in the navigation graph's largest SCC."
            )

        step_limit = self.max_steps if max_steps is None else int(max_steps)
        if step_limit <= 0:
            raise ValueError("max_steps must be a positive integer.")

        options = {
            "curriculum_level": 3,
            "closure_rate": float(closure_rate),
        }
        if blocked_edges is not None:
            options["blocked_edges"] = set(blocked_edges)
            options["closure_rate"] = 0.0

        # Reset builds the closure-filtered routing graph and its RNG.
        self.env.max_steps = step_limit
        self.env.reset(seed=seed, options=options)

        if not self.env.routing_graph.has_node(start):
            raise ValueError("Start node is unavailable in the active routing graph.")
        if not self.env.routing_graph.has_node(destination):
            raise ValueError(
                "Destination node is unavailable in the active routing graph."
            )

        # Configure this episode with the caller's explicit OD pair.
        self.env.current_node = start
        self.env.destination = destination
        self.env.destination_node = destination
        self.env.distance_to_goal = self.env._distances_to_destination(
            self.env.routing_graph, destination
        )

        if start not in self.env.distance_to_goal:
            raise ValueError(
                "No directed route exists from start to destination after closures."
            )

        shortest_distance = float(self.env.distance_to_goal[start])
        self.env.shortest_path_distance = shortest_distance
        self.env.steps = 0
        self.env.previous_node = None
        self.env.visit_counts = Counter({start: 1})

        state = self.env.get_observation()
        path = [start]
        total_distance = 0.0
        reason = "step_limit"
        success = False
        movements = 0

        for _ in range(step_limit):
            action_mask = self.env.action_masks()

            if not np.any(action_mask):
                reason = "no_valid_action"
                break

            action = self.agent.select_action(state, action_mask)
            next_state, reward, terminated, truncated, info = self.env.step(action)

            next_node = self.env.current_node
            edge_distance = float(info.get("edge_distance", 0.0))

            total_distance += edge_distance
            movements += 1
            path.append(next_node)
            state = next_state

            if next_node == destination:
                success = True
                reason = "success"
                break

            if terminated:
                reason = "terminated_without_reaching_destination"
                break

            if truncated:
                reason = "environment_truncated"
                break

        stretch = (
            total_distance / shortest_distance
            if success and shortest_distance > 0
            else None
        )

        return {
            "success": success,
            "path": path,
            "distance_m": float(total_distance),
            "shortest_path_distance_m": shortest_distance,
            "route_stretch": float(stretch) if stretch is not None else None,
            "steps": movements,
            "reason": reason,
            "blocked_edge_count": len(self.env.blocked_edges),
            "start": start,
            "destination": destination,
        }

    def close(self) -> None:
        if not self._closed:
            self.env.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
