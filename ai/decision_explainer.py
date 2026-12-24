
from __future__ import annotations

from collections import Counter
from copy import deepcopy


class DecisionExplainer:

    """
    Structured decision explainability engine for
    autonomous road navigation.

    Records observable navigation decisions,
    supporting evidence and decision outcomes.
    """

    def __init__(self):

        self.reset()

    # ========================================================
    # RESET DECISION HISTORY
    # ========================================================

    def reset(self):

        self.decisions = []

        self.decision_count = 0

    # ========================================================
    # RECORD A DECISION
    # ========================================================

    def record(
        self,
        simulation_time,
        category,
        algorithm,
        trigger,
        reason,
        action,
        outcome,
        evidence=None
    ):

        self.decision_count += 1

        decision = {

            "decision_id": self.decision_count,

            "simulation_time_sec": round(
                float(simulation_time), 2
            ),

            "category": str(category),

            "algorithm": str(algorithm),

            "trigger": str(trigger),

            "reason": str(reason),

            "action": str(action),

            "outcome": str(outcome),

            "evidence": deepcopy(
                evidence or {}
            )
        }

        self.decisions.append(decision)

        return deepcopy(decision)

    # ========================================================
    # INITIAL ROUTE EXPLANATION
    # ========================================================

    def explain_initial_route(
        self,
        simulation_time,
        algorithm,
        distance_m,
        road_segments,
        planning_time_sec
    ):

        return self.record(

            simulation_time=simulation_time,

            category="Initial Route",

            algorithm=algorithm,

            trigger="New navigation journey",

            reason=(
                "The selected planner generated "
                "a valid route connecting the "
                "start and destination."
            ),

            action="Accept initial route",

            outcome="Success",

            evidence={

                "distance_m": round(
                    float(distance_m), 2
                ),

                "road_segments": int(
                    road_segments
                ),

                "planning_time_sec": round(
                    float(planning_time_sec), 6
                )
            }
        )

    # ========================================================
    # ROAD BLOCKAGE EXPLANATION
    # ========================================================

    def explain_blockage(
        self,
        simulation_time,
        edge,
        affects_route,
        automatic=False
    ):

        reason = (

            "The blocked road intersects "
            "the remaining navigation route."

            if affects_route

            else

            "The blocked road does not intersect "
            "the remaining navigation route."
        )

        return self.record(

            simulation_time=simulation_time,

            category="Road Blockage",

            algorithm="Navigation Simulator",

            trigger=(
                "Automatic road blockage"
                if automatic
                else "Manual road blockage"
            ),

            reason=reason,

            action=(
                "Request route replanning"
                if affects_route
                else "Continue current route"
            ),

            outcome="Detected",

            evidence={

                "blocked_edge": str(edge),

                "affects_route": bool(
                    affects_route
                ),

                "automatic": bool(automatic)
            }
        )

    # ========================================================
    # REROUTING EXPLANATION
    # ========================================================

    def explain_reroute(
        self,
        simulation_time,
        algorithm,
        success,
        reason,
        previous_distance_m=None,
        new_distance_m=None
    ):

        evidence = {

            "previous_distance_m":
                previous_distance_m,

            "new_distance_m":
                new_distance_m
        }

        if (
            previous_distance_m is not None
            and new_distance_m is not None
        ):

            evidence["distance_change_m"] = round(

                new_distance_m
                - previous_distance_m,

                2
            )

        return self.record(

            simulation_time=simulation_time,

            category="Route Replanning",

            algorithm=algorithm,

            trigger="Current route disrupted",

            reason=reason,

            action=(
                "Accept alternative route"
                if success
                else "Report replanning failure"
            ),

            outcome=(
                "Success"
                if success
                else "Failed"
            ),

            evidence=evidence
        )

    # ========================================================
    # TRAFFIC OPTIMIZATION EXPLANATION
    # ========================================================

    def explain_traffic_decision(
        self,
        simulation_time,
        decision,
        minimum_improvement,
        route_switched
    ):

        if route_switched:

            action = "Switch to faster route"

            outcome = "Route Changed"

            reason = decision.get(
                "reason",
                "Alternative route accepted."
            )

        elif decision.get("switch_route", False):

            action = "Reject proposed alternative"

            outcome = "Route Retained"

            reason = (
                "An alternative was proposed "
                "but was not applied by the simulator."
            )

        else:

            action = "Retain current route"

            outcome = "Route Retained"

            reason = decision.get(
                "reason",
                "No sufficient improvement."
            )

        return self.record(

            simulation_time=simulation_time,

            category="Traffic Optimization",

            algorithm="Traffic-Aware A*",

            trigger="Traffic route evaluation",

            reason=reason,

            action=action,

            outcome=outcome,

            evidence={

                "current_eta_sec":
                    decision.get(
                        "current_eta_sec"
                    ),

                "alternative_eta_sec":
                    decision.get(
                        "alternative_eta_sec"
                    ),

                "time_saved_sec":
                    decision.get(
                        "time_saved_sec"
                    ),

                "improvement_percent":
                    decision.get(
                        "improvement_percent"
                    ),

                "minimum_improvement_percent":
                    round(
                        minimum_improvement * 100,
                        2
                    )
            }
        )

    # ========================================================
    # FALLBACK EXPLANATION
    # ========================================================

    def explain_fallback(
        self,
        simulation_time,
        failure_reason,
        success
    ):

        return self.record(

            simulation_time=simulation_time,

            category="Fallback Routing",

            algorithm="A* Fallback",

            trigger="Double DQN route failure",

            reason=str(failure_reason),

            action="Attempt classical pathfinding",

            outcome=(
                "Success"
                if success
                else "Failed"
            )
        )

    # ========================================================
    # JOURNEY COMPLETION
    # ========================================================

    def explain_completion(
        self,
        simulation_time,
        algorithm,
        distance_m,
        reroute_count,
        success
    ):

        return self.record(

            simulation_time=simulation_time,

            category="Journey Completion",

            algorithm=algorithm,

            trigger="Terminal navigation state",

            reason=(
                "Vehicle reached its destination."
                if success
                else "Navigation could not continue."
            ),

            action="Stop vehicle simulation",

            outcome=(
                "Arrived"
                if success
                else "Failed"
            ),

            evidence={

                "distance_travelled_m":
                    round(float(distance_m), 2),

                "reroute_count":
                    int(reroute_count)
            }
        )

    # ========================================================
    # GET LATEST DECISION
    # ========================================================

    def get_latest_decision(self):

        if not self.decisions:

            return None

        return deepcopy(
            self.decisions[-1]
        )

    # ========================================================
    # GET COMPLETE DECISION HISTORY
    # ========================================================

    def get_history(self):

        return deepcopy(
            self.decisions
        )

    # ========================================================
    # GET DECISION STATISTICS
    # ========================================================

    def get_summary(self):

        categories = Counter(

            decision["category"]

            for decision in self.decisions
        )

        outcomes = Counter(

            decision["outcome"]

            for decision in self.decisions
        )

        algorithms = Counter(

            decision["algorithm"]

            for decision in self.decisions
        )

        return {

            "total_decisions":
                len(self.decisions),

            "categories":
                dict(categories),

            "outcomes":
                dict(outcomes),

            "algorithms":
                dict(algorithms)
        }
