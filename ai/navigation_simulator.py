from __future__ import annotations

import random
import time
import math
from collections import Counter

import networkx as nx

from ai.decision_explainer import DecisionExplainer
from ai.traffic_manager import TrafficManager
from ai.traffic_router import TrafficAwareRouter


class NavigationSimulator:

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(
        self,
        router,
        speed_kmh=30,
        max_steps=300,
        allow_fallback=True
    ):

        self.router = router

        self.graph = router.env.graph.subgraph(
            router.env.main_component
        ).copy()

        self.speed_kmh = float(speed_kmh)
        self.max_steps = int(max_steps)
        self.allow_fallback = allow_fallback

        if (
            not math.isfinite(self.speed_kmh)
            or self.speed_kmh <= 0
        ):
            raise ValueError(
                "Speed must be positive and finite."
            )

        if self.max_steps <= 0:
            raise ValueError(
                "Maximum steps must be positive."
            )

        # ----------------------------------------------------
        # TRAFFIC MANAGEMENT
        # ----------------------------------------------------

        self.traffic_manager = TrafficManager(
            self.graph
        )

        self.minimum_traffic_improvement = 0.15

        self.traffic_router = TrafficAwareRouter(
            graph=self.graph,
            traffic_manager=self.traffic_manager,
            minimum_improvement=(
                self.minimum_traffic_improvement
            ),
            minimum_saving_seconds=10.0
        )

        self.traffic_routing_enabled = False

        self.traffic_check_interval = 30.0

        self.traffic_reroute_cooldown = 60.0

        # ----------------------------------------------------
        # EXPLAINABLE AI ENGINE
        # ----------------------------------------------------

        self.explainer = DecisionExplainer()

        self.reset()

    # ========================================================
    # RESET JOURNEY
    # ========================================================

    def reset(self):

        self.start = None
        self.destination = None
        self.current_node = None

        self.original_route = []
        self.route = []
        self.travelled_path = []

        self.blocked_edges = set()
        self.visit_counts = Counter()

        self.distance_travelled = 0.0
        self.original_distance = 0.0

        self.elapsed_time = 0.0
        self.segment_progress = 0.0

        self.reroute_count = 0

        self.automatic_blockage_count = 0
        self.last_automatic_blockage_time = 0.0

        self.traffic_reroute_count = 0
        self.traffic_evaluation_count = 0

        self.last_traffic_check = float("-inf")
        self.last_traffic_reroute = float("-inf")

        self.estimated_time_saved = 0.0
        self.last_traffic_decision = None

        self.dqn_success_count = 0
        self.dqn_failure_count = 0
        self.fallback_count = 0

        self.algorithm = "Double DQN"
        self.status = "Idle"

        self.events = []

        # Reset the explanation history.
        self.explainer.reset()

        self.completion_recorded = False

        self.last_planning_failure = None

    # ========================================================
    # EVENT LOGGING
    # ========================================================

    def log(self, message):

        self.events.append({
            "time": round(self.elapsed_time, 2),
            "event": message
        })

    # ========================================================
    # JOURNEY COMPLETION EXPLANATION
    # ========================================================

    def record_journey_completion(self):

        if self.completion_recorded:
            return

        if self.status not in ("Arrived", "Failed"):
            return

        self.explainer.explain_completion(
            simulation_time=self.elapsed_time,
            algorithm=self.algorithm,
            distance_m=self.distance_travelled,
            reroute_count=self.reroute_count,
            success=self.status == "Arrived"
        )

        self.completion_recorded = True

    # ========================================================
    # DISTANCE CALCULATION
    # ========================================================

    def edge_distance(self, u, v):

        return float(
            self.graph[u][v]["weight"]
        )

    def route_distance(self, path):

        return sum(
            self.edge_distance(u, v)
            for u, v in zip(
                path[:-1],
                path[1:]
            )
        )

    # ========================================================
    # ACTIVE ENVIRONMENT
    # ========================================================

    def active_graph(self):

        graph = self.graph.copy()

        graph.remove_edges_from(
            self.blocked_edges
        )

        return graph

    # ========================================================
    # ROUTE VALIDATION
    # ========================================================

    def validate_route(self, path, start):

        if not path:
            return False

        if path[0] != start:
            return False

        if path[-1] != self.destination:
            return False

        return all(

            self.graph.has_edge(u, v)

            and (u, v) not in self.blocked_edges

            for u, v in zip(
                path[:-1],
                path[1:]
            )
        )

    # ========================================================
    # DOUBLE DQN ROUTE PLANNING
    # ========================================================

    def plan_route(self, start):

        self.last_planning_failure = None

        if start == self.destination:
            return [start]

        graph = self.active_graph()

        # ----------------------------------------------------
        # DESTINATION REACHABILITY CHECK
        # ----------------------------------------------------

        if not nx.has_path(
            graph,
            start,
            self.destination
        ):

            self.last_planning_failure = (
                "Destination unreachable after road closures."
            )

            self.log(
                self.last_planning_failure
            )

            self.explainer.record(
                simulation_time=self.elapsed_time,
                category="Route Planning",
                algorithm="Navigation Simulator",
                trigger="Destination reachability check",
                reason=(
                    "The active directed road network "
                    "contains no viable path to the destination."
                ),
                action="Reject route planning request",
                outcome="Failed",
                evidence={
                    "blocked_edges": len(
                        self.blocked_edges
                    )
                }
            )

            return []

        started = time.perf_counter()

        # ----------------------------------------------------
        # PRIMARY DOUBLE DQN ROUTING
        # ----------------------------------------------------

        try:

            result = self.router.find_route(
                start=start,
                destination=self.destination,
                closure_rate=0.0,
                blocked_edges=list(
                    self.blocked_edges
                ),
                max_steps=self.max_steps
            )

            path = result.get("path", [])

            if (
                result.get("success")
                and self.validate_route(path, start)
            ):

                self.algorithm = "Double DQN"

                self.dqn_success_count += 1

                runtime = (
                    time.perf_counter()
                    - started
                )

                self.log(
                    f"DQN route generated in "
                    f"{runtime:.4f} seconds."
                )

                self.explainer.record(
                    simulation_time=self.elapsed_time,
                    category="Route Planning",
                    algorithm="Double DQN",
                    trigger="Route generation requested",
                    reason=(
                        "The trained Double DQN policy "
                        "generated a valid directed route "
                        "while respecting road closures."
                    ),
                    action="Accept DQN-generated route",
                    outcome="Success",
                    evidence={
                        "distance_m": round(
                            self.route_distance(path), 2
                        ),
                        "road_segments": len(path) - 1,
                        "planning_time_sec": round(
                            runtime, 4
                        ),
                        "blocked_edges": len(
                            self.blocked_edges
                        ),
                        "route_stretch": result.get(
                            "route_stretch"
                        )
                    }
                )

                return list(path)

            if result.get("success"):

                failure_reason = (
                    "DQN generated an invalid route."
                )

            else:

                failure_reason = str(
                    result.get(
                        "reason",
                        "Unknown DQN routing failure"
                    )
                )

            self.log(
                f"DQN route failed: {failure_reason}"
            )

        except Exception as exc:

            failure_reason = (
                f"DQN routing exception: {exc}"
            )

            self.log(failure_reason)

        self.dqn_failure_count += 1

        self.last_planning_failure = failure_reason

        self.explainer.record(
            simulation_time=self.elapsed_time,
            category="Route Planning",
            algorithm="Double DQN",
            trigger="DQN route generation",
            reason=failure_reason,
            action=(
                "Attempt A* fallback"
                if self.allow_fallback
                else "Terminate route planning"
            ),
            outcome="Failed",
            evidence={
                "maximum_steps": self.max_steps,
                "blocked_edges": len(
                    self.blocked_edges
                ),
                "fallback_enabled": self.allow_fallback
            }
        )

        if not self.allow_fallback:
            return []

        # ----------------------------------------------------
        # A* FALLBACK
        # ----------------------------------------------------

        try:

            path = nx.astar_path(
                graph,
                start,
                self.destination,
                heuristic=lambda u, v: 0.0,
                weight="weight"
            )

            if self.validate_route(path, start):

                self.algorithm = "A* Fallback"

                self.fallback_count += 1

                self.last_planning_failure = None

                self.log(
                    "A* fallback route generated."
                )

                self.explainer.explain_fallback(
                    simulation_time=self.elapsed_time,
                    failure_reason=failure_reason,
                    success=True
                )

                return list(path)

            self.last_planning_failure = (
                "A* fallback generated an invalid route."
            )

        except (
            nx.NetworkXNoPath,
            nx.NodeNotFound
        ):

            self.last_planning_failure = (
                "Fallback could not find a route."
            )

        self.log(
            self.last_planning_failure
            or "Fallback failed."
        )

        self.explainer.explain_fallback(
            simulation_time=self.elapsed_time,
            failure_reason=failure_reason,
            success=False
        )

        return []

    # ========================================================
    # START NAVIGATION
    # ========================================================

    def start_navigation(
        self,
        start,
        destination
    ):

        self.reset()

        start = tuple(start)
        destination = tuple(destination)

        if (
            start not in self.graph
            or destination not in self.graph
        ):

            self.status = "Failed"

            self.algorithm = "Navigation Simulator"

            self.log(
                "Selected nodes are outside "
                "the DQN navigation component."
            )

            self.explainer.record(
                simulation_time=self.elapsed_time,
                category="Journey Initialization",
                algorithm="Navigation Simulator",
                trigger="Start and destination selection",
                reason=(
                    "Selected nodes are outside the "
                    "supported navigation component."
                ),
                action="Reject invalid journey",
                outcome="Failed"
            )

            self.record_journey_completion()

            return False

        self.start = start
        self.destination = destination

        self.current_node = start
        self.travelled_path = [start]

        self.visit_counts[start] = 1

        planning_started = time.perf_counter()

        self.route = self.plan_route(start)

        planning_time = (
            time.perf_counter()
            - planning_started
        )

        if not self.route:

            self.status = "Failed"

            self.record_journey_completion()

            return False

        self.original_route = self.route.copy()

        self.original_distance = (
            self.route_distance(self.route)
        )

        self.status = (
            "Arrived"
            if start == destination
            else "Navigating"
        )

        self.log(
            f"Navigation started using "
            f"{self.algorithm}."
        )

        # Initial route explanation.
        self.explainer.explain_initial_route(
            simulation_time=self.elapsed_time,
            algorithm=self.algorithm,
            distance_m=self.original_distance,
            road_segments=len(self.route) - 1,
            planning_time_sec=planning_time
        )

        if self.status == "Navigating":

            self.evaluate_traffic_route(
                force=True
            )

        self.record_journey_completion()

        return True

    # ========================================================
    # DYNAMIC ROAD BLOCKAGE
    # ========================================================

    def add_blockage(
        self,
        u,
        v,
        both_directions=False,
        automatic=False
    ):

        if not self.graph.has_edge(u, v):
            return False

        if (u, v) in self.blocked_edges:
            return False

        # Never close an occupied road segment.
        if (
            self.segment_progress > 0
            and len(self.route) >= 2
        ):

            active_edge = (
                self.route[0],
                self.route[1]
            )

            if (
                active_edge == (u, v)
                or (
                    both_directions
                    and active_edge == (v, u)
                )
            ):

                self.log(
                    "Cannot close the occupied segment."
                )

                return False

        newly_blocked = {(u, v)}

        if (
            both_directions
            and self.graph.has_edge(v, u)
        ):

            newly_blocked.add((v, u))

        self.blocked_edges.update(
            newly_blocked
        )

        self.log(
            f"Road blockage detected: {u} -> {v}"
        )

        remaining_edges = set(
            zip(
                self.route[:-1],
                self.route[1:]
            )
        )

        affects_route = bool(
            remaining_edges & newly_blocked
        )

        # Explain the detected road blockage.
        self.explainer.explain_blockage(
            simulation_time=self.elapsed_time,
            edge=(u, v),
            affects_route=affects_route,
            automatic=automatic
        )

        if remaining_edges & self.blocked_edges:

            if self.segment_progress > 0:

                self.log(
                    "Rerouting deferred until "
                    "the next intersection."
                )

                self.explainer.record(
                    simulation_time=self.elapsed_time,
                    category="Rerouting",
                    algorithm="Navigation Simulator",
                    trigger="Road blockage ahead",
                    reason=(
                        "The vehicle is currently "
                        "travelling along a road segment."
                    ),
                    action=(
                        "Continue to the next intersection "
                        "before replanning"
                    ),
                    outcome="Deferred"
                )

                return True

            if self.status in (
                "Navigating",
                "Paused"
            ):

                return self.reroute()

        return True

    # ========================================================
    # MANUAL ROAD BLOCKAGE AHEAD
    # ========================================================

    def block_road_ahead(
        self,
        lookahead=3,
        both_directions=False
    ):

        if len(self.route) < 2:
            return False

        index = min(
            max(0, int(lookahead)),
            len(self.route) - 2
        )

        return self.add_blockage(
            self.route[index],
            self.route[index + 1],
            both_directions=both_directions,
            automatic=False
        )

    # ========================================================
    # RANDOM AUTOMATIC ROAD BLOCKAGE
    # ========================================================

    def generate_random_blockage(
        self,
        minimum_lookahead=1,
        maximum_lookahead=8,
        both_directions=False
    ):

        if self.status != "Navigating":
            return False

        if len(self.route) < 3:
            return False

        candidates = []

        first_index = max(
            1,
            int(minimum_lookahead)
        )

        last_index = min(
            int(maximum_lookahead),
            len(self.route) - 2
        )

        for index in range(
            first_index,
            last_index + 1
        ):

            u = self.route[index]
            v = self.route[index + 1]

            if (u, v) in self.blocked_edges:
                continue

            if not self.graph.has_edge(u, v):
                continue

            if self.segment_progress > 0:

                occupied = (
                    self.route[0],
                    self.route[1]
                )

                if (u, v) == occupied:
                    continue

                if (
                    both_directions
                    and (v, u) == occupied
                ):
                    continue

            candidates.append((u, v))

        if not candidates:
            return False

        u, v = random.choice(candidates)

        previous_count = len(
            self.blocked_edges
        )

        self.add_blockage(
            u,
            v,
            both_directions=both_directions,
            automatic=True
        )

        if len(self.blocked_edges) > previous_count:

            self.automatic_blockage_count += 1

            self.last_automatic_blockage_time = (
                self.elapsed_time
            )

            self.log(
                f"Automatic blockage "
                f"#{self.automatic_blockage_count} "
                f"generated."
            )

            return True

        return False

    # ========================================================
    # AUTONOMOUS REROUTING
    # ========================================================

    def reroute(self):

        if self.segment_progress > 0:
            return False

        if self.status not in (
            "Navigating",
            "Paused"
        ):
            return False

        previous_status = self.status

        previous_distance = (
            self.route_distance(self.route)
        )

        self.status = "Rerouting"

        self.reroute_count += 1

        self.log(
            "Replanning from the current intersection."
        )

        alternative = self.plan_route(
            self.current_node
        )

        if not alternative:

            self.route = []

            self.status = "Failed"

            reason = (
                self.last_planning_failure
                or "No valid alternative route available."
            )

            self.log(reason)

            self.explainer.explain_reroute(
                simulation_time=self.elapsed_time,
                algorithm="Navigation Simulator",
                success=False,
                reason=reason,
                previous_distance_m=previous_distance,
                new_distance_m=None
            )

            self.record_journey_completion()

            return False

        self.route = list(alternative)

        new_distance = self.route_distance(
            self.route
        )

        self.status = (
            "Paused"
            if previous_status == "Paused"
            else "Navigating"
        )

        self.log(
            f"Rerouting successful: "
            f"{self.algorithm}"
        )

        self.explainer.explain_reroute(
            simulation_time=self.elapsed_time,
            algorithm=self.algorithm,
            success=True,
            reason=(
                "A valid alternative route was "
                "generated from the current intersection "
                "without using blocked roads."
            ),
            previous_distance_m=previous_distance,
            new_distance_m=new_distance
        )

        return True

    # ========================================================
    # INTELLIGENT TRAFFIC REROUTING
    # ========================================================

    def evaluate_traffic_route(
        self,
        force=False
    ):

        if not self.traffic_routing_enabled:
            return False

        if self.status != "Navigating":
            return False

        if len(self.route) < 2:
            return False

        if self.segment_progress > 0:
            return False

        remaining_edges = set(
            zip(
                self.route[:-1],
                self.route[1:]
            )
        )

        # Road closures have higher priority.
        if remaining_edges & self.blocked_edges:
            return False

        if not force:

            if (
                self.elapsed_time
                - self.last_traffic_check
                < self.traffic_check_interval
            ):
                return False

            if (
                self.elapsed_time
                - self.last_traffic_reroute
                < self.traffic_reroute_cooldown
            ):
                return False

        self.last_traffic_check = (
            self.elapsed_time
        )

        self.traffic_evaluation_count += 1

        # ----------------------------------------------------
        # TRAFFIC ROUTE COMPARISON
        # ----------------------------------------------------

        try:

            decision = self.traffic_router.compare_routes(
                current_route=self.route,
                start=self.current_node,
                destination=self.destination,
                base_speed=self.speed_kmh,
                blocked_edges=self.blocked_edges
            )

        except Exception as exc:

            self.last_traffic_decision = None

            self.log(
                f"Traffic evaluation failed: {exc}"
            )

            self.explainer.record(
                simulation_time=self.elapsed_time,
                category="Traffic Evaluation",
                algorithm="Traffic-Aware A*",
                trigger="Periodic traffic evaluation",
                reason=str(exc),
                action="Retain the existing valid route",
                outcome="Evaluation Failed"
            )

            return False

        self.last_traffic_decision = decision

        # ----------------------------------------------------
        # CURRENT ROUTE RETAINED
        # ----------------------------------------------------

        if not decision.get(
            "switch_route",
            False
        ):

            self.log(
                "Traffic evaluation: "
                + decision.get(
                    "reason",
                    "Current route retained."
                )
            )

            self.explainer.explain_traffic_decision(
                simulation_time=self.elapsed_time,
                decision=decision,
                minimum_improvement=(
                    self.minimum_traffic_improvement
                ),
                route_switched=False
            )

            return False

        alternative = decision.get(
            "alternative_route",
            []
        )

        # ----------------------------------------------------
        # INVALID ALTERNATIVE REJECTED
        # ----------------------------------------------------

        if not self.validate_route(
            alternative,
            self.current_node
        ):

            self.log(
                "Traffic alternative rejected: invalid route."
            )

            self.last_traffic_decision = {
                **decision,
                "switch_route": False,
                "reason": "Alternative route failed validation."
            }

            self.explainer.explain_traffic_decision(
                simulation_time=self.elapsed_time,
                decision=self.last_traffic_decision,
                minimum_improvement=(
                    self.minimum_traffic_improvement
                ),
                route_switched=False
            )

            return False

        # ----------------------------------------------------
        # TRAFFIC ALTERNATIVE ACCEPTED
        # ----------------------------------------------------

        self.route = list(alternative)

        self.algorithm = "Traffic-Aware A*"

        self.reroute_count += 1

        self.traffic_reroute_count += 1

        self.last_traffic_reroute = (
            self.elapsed_time
        )

        self.estimated_time_saved += (
            decision["time_saved_sec"]
        )

        self.log(
            "Traffic-aware rerouting successful."
        )

        self.log(
            f"Previous ETA: "
            f"{decision['current_eta_sec']:.1f}s | "
            f"New ETA: "
            f"{decision['alternative_eta_sec']:.1f}s"
        )

        self.log(
            f"Estimated time saving: "
            f"{decision['time_saved_sec']:.1f}s "
            f"({decision['improvement_percent']:.1f}%)."
        )

        # Explain why the traffic alternative was accepted.
        self.explainer.explain_traffic_decision(
            simulation_time=self.elapsed_time,
            decision=decision,
            minimum_improvement=(
                self.minimum_traffic_improvement
            ),
            route_switched=True
        )

        return True

    # ========================================================
    # VEHICLE MOVEMENT
    # ========================================================

    def advance(
        self,
        delta_seconds=1.0
    ):

        if self.status != "Navigating":
            return

        delta_seconds = float(delta_seconds)

        if not math.isfinite(delta_seconds):

            raise ValueError(
                "Invalid time interval."
            )

        if delta_seconds <= 0:
            return

        time_budget = delta_seconds

        while (
            time_budget > 1e-8
            and self.status == "Navigating"
        ):

            # ------------------------------------------------
            # DESTINATION CHECK
            # ------------------------------------------------

            if self.current_node == self.destination:

                self.status = "Arrived"

                self.log(
                    "Destination reached successfully."
                )

                break

            if len(self.route) < 2:

                self.status = "Failed"

                self.log(
                    "Navigation failed: No remaining route."
                )

                break

            # ------------------------------------------------
            # ROAD BLOCKAGE CHECK
            # ------------------------------------------------

            if self.segment_progress == 0:

                remaining_edges = set(
                    zip(
                        self.route[:-1],
                        self.route[1:]
                    )
                )

                if remaining_edges & self.blocked_edges:

                    if not self.reroute():
                        break

            # ------------------------------------------------
            # TRAFFIC EVALUATION
            # ------------------------------------------------

            if self.segment_progress == 0:

                self.evaluate_traffic_route()

            if len(self.route) < 2:

                self.status = "Failed"

                break

            # ------------------------------------------------
            # CURRENT ROAD SEGMENT
            # ------------------------------------------------

            u = self.route[0]
            v = self.route[1]

            edge_length = self.edge_distance(
                u, v
            )

            speed_mps = (
                self.traffic_manager.get_effective_speed(
                    u,
                    v,
                    self.speed_kmh
                ) / 3.6
            )

            if (
                not math.isfinite(speed_mps)
                or speed_mps <= 0
            ):

                self.status = "Failed"

                self.log(
                    "Invalid effective vehicle speed."
                )

                break

            remaining = max(
                0.0,
                edge_length
                - self.segment_progress
            )

            consumed_time = min(
                time_budget,
                remaining / speed_mps
            )

            movement = min(
                remaining,
                speed_mps * consumed_time
            )

            self.segment_progress += movement

            self.distance_travelled += movement

            self.elapsed_time += consumed_time

            time_budget -= consumed_time

            # ------------------------------------------------
            # REACHED NEXT INTERSECTION
            # ------------------------------------------------

            if (
                self.segment_progress
                >= edge_length - 1e-8
            ):

                self.current_node = v

                self.travelled_path.append(v)

                self.visit_counts[v] += 1

                self.route.pop(0)

                self.segment_progress = 0.0

                if v == self.destination:

                    self.status = "Arrived"

                    self.log(
                        "Destination reached successfully."
                    )

        # Record terminal outcome exactly once.
        self.record_journey_completion()

    # ========================================================
    # CONTINUOUS VEHICLE POSITION
    # ========================================================

    def get_vehicle_position(self):

        if self.current_node is None:
            return None

        if len(self.route) < 2:
            return self.current_node

        u = self.route[0]
        v = self.route[1]

        length = self.edge_distance(
            u, v
        )

        if length <= 0:
            return u

        fraction = min(
            1.0,
            self.segment_progress / length
        )

        x = u[0] + fraction * (
            v[0] - u[0]
        )

        y = u[1] + fraction * (
            v[1] - u[1]
        )

        return (x, y)

    # ========================================================
    # NAVIGATION CONTROLS
    # ========================================================

    def pause(self):

        if self.status == "Navigating":

            self.status = "Paused"

            self.log(
                "Navigation paused."
            )

    def resume(self):

        if self.status == "Paused":

            self.status = "Navigating"

            self.log(
                "Navigation resumed."
            )

    def set_speed(
        self,
        speed_kmh
    ):

        speed_kmh = float(speed_kmh)

        if (
            not math.isfinite(speed_kmh)
            or speed_kmh <= 0
        ):

            raise ValueError(
                "Speed must be positive and finite."
            )

        self.speed_kmh = speed_kmh

    # ========================================================
    # TRAFFIC-AWARE ETA
    # ========================================================

    def get_traffic_eta(self):

        if self.status == "Failed":
            return None

        total = 0.0

        for index, (u, v) in enumerate(
            zip(
                self.route[:-1],
                self.route[1:]
            )
        ):

            # ETA is unavailable until a blocked
            # remaining route has been replanned.
            if (u, v) in self.blocked_edges:
                return None

            distance = self.edge_distance(
                u, v
            )

            if index == 0:

                distance = max(
                    0.0,
                    distance
                    - self.segment_progress
                )

            speed = (
                self.traffic_manager.get_effective_speed(
                    u,
                    v,
                    self.speed_kmh
                )
            )

            if (
                not math.isfinite(speed)
                or speed <= 0
            ):
                return None

            total += distance / (
                speed / 3.6
            )

        return total

    # ========================================================
    # CURRENT VEHICLE SPEED
    # ========================================================

    def get_current_speed(self):

        if (
            self.status != "Navigating"
            or len(self.route) < 2
        ):
            return 0.0

        return self.traffic_manager.get_effective_speed(
            self.route[0],
            self.route[1],
            self.speed_kmh
        )

    # ========================================================
    # CURRENT TRAFFIC CONDITION
    # ========================================================

    def get_current_traffic(self):

        if len(self.route) < 2:
            return "Unavailable"

        return self.traffic_manager.get_condition(
            self.route[0],
            self.route[1]
        )

    # ========================================================
    # EXPLAINABLE AI ACCESS METHODS
    # ========================================================

    def get_latest_decision(self):

        return self.explainer.get_latest_decision()

    def get_decision_history(self):

        return self.explainer.get_history()

    def get_decision_summary(self):

        return self.explainer.get_summary()

    # ========================================================
    # LIVE JOURNEY METRICS
    # ========================================================

    def get_metrics(self):

        self.record_journey_completion()

        remaining = max(
            0.0,
            self.route_distance(self.route)
            - self.segment_progress
        )

        total_distance = (
            self.distance_travelled
            + remaining
        )

        progress = (
            self.distance_travelled
            / total_distance * 100
            if total_distance > 0
            else 0.0
        )

        if self.status == "Arrived":
            progress = 100.0

        failed = self.status == "Failed"

        traffic_eta = self.get_traffic_eta()

        return {

            # ------------------------------------------------
            # GENERAL NAVIGATION
            # ------------------------------------------------

            "status":
                self.status,

            "algorithm":
                self.algorithm,

            "speed_kmh":
                self.speed_kmh,

            "vehicle_position":
                self.get_vehicle_position(),

            "progress_percent":
                None if failed
                else round(progress, 2),

            # ------------------------------------------------
            # DISTANCE METRICS
            # ------------------------------------------------

            "distance_travelled_m":
                round(self.distance_travelled, 2),

            "remaining_distance_m":
                None if failed
                else round(remaining, 2),

            "original_distance_m":
                round(self.original_distance, 2),

            "estimated_total_distance_m":
                None if failed
                else round(total_distance, 2),

            "additional_distance_m":
                None if failed
                else round(
                    total_distance
                    - self.original_distance,
                    2
                ),

            # ------------------------------------------------
            # TIME AND SPEED METRICS
            # ------------------------------------------------

            "elapsed_time_sec":
                round(self.elapsed_time, 2),

            "remaining_time_sec":
                None if traffic_eta is None
                else round(traffic_eta, 2),

            "effective_speed_kmh":
                round(self.get_current_speed(), 2),

            # ------------------------------------------------
            # REROUTING METRICS
            # ------------------------------------------------

            "reroute_count":
                self.reroute_count,

            "blocked_edges":
                len(self.blocked_edges),

            "automatic_blockage_count":
                self.automatic_blockage_count,

            "last_automatic_blockage_time":
                self.last_automatic_blockage_time,

            # ------------------------------------------------
            # DOUBLE DQN PERFORMANCE
            # ------------------------------------------------

            "dqn_success_count":
                self.dqn_success_count,

            "dqn_failure_count":
                self.dqn_failure_count,

            "fallback_count":
                self.fallback_count,

            "unique_nodes_visited":
                len(self.visit_counts),

            "revisited_nodes":
                sum(
                    count - 1
                    for count in
                    self.visit_counts.values()
                ),

            # ------------------------------------------------
            # TRAFFIC INTELLIGENCE
            # ------------------------------------------------

            "traffic_condition":
                self.get_current_traffic(),

            "traffic_routing_enabled":
                self.traffic_routing_enabled,

            "traffic_reroute_count":
                self.traffic_reroute_count,

            "traffic_evaluation_count":
                self.traffic_evaluation_count,

            "estimated_time_saved_sec":
                round(
                    self.estimated_time_saved,
                    2
                ),

            "last_traffic_decision":
                self.last_traffic_decision,

            # ------------------------------------------------
            # EXPLAINABLE AI METRICS
            # ------------------------------------------------

            "decision_count":
                self.explainer.decision_count,

            "latest_decision":
                self.explainer.get_latest_decision(),

            "decision_history":
                self.explainer.get_history(),

            "decision_summary":
                self.explainer.get_summary()
        }