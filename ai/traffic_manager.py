
import random
import math


class TrafficManager:

    CONDITIONS = {
        "Free Flow": 1.00,
        "Moderate": 0.75,
        "Heavy": 0.40,
        "Severe": 0.15
    }

    COLORS = {
        "Free Flow": "#22C55E",
        "Moderate": "#EAB308",
        "Heavy": "#F97316",
        "Severe": "#EF4444"
    }

    PROFILES = {
        "Normal": [0.70, 0.20, 0.08, 0.02],
        "Peak Hours": [0.20, 0.35, 0.30, 0.15],
        "Severe Congestion": [0.10, 0.20, 0.40, 0.30]
    }

    def __init__(self, graph, seed=42):

        self.graph = graph
        self.rng = random.Random(seed)
        self.traffic = {}
        self.profile = "Normal"

        self.reset()

    def reset(self):

        self.traffic = {
            edge: "Free Flow"
            for edge in self.graph.edges
        }

    def generate_traffic(self, profile="Normal"):

        if profile not in self.PROFILES:
            raise ValueError("Invalid traffic profile.")

        self.profile = profile

        conditions = list(self.CONDITIONS)
        probabilities = self.PROFILES[profile]

        for edge in self.graph.edges:

            self.traffic[edge] = self.rng.choices(
                conditions,
                weights=probabilities,
                k=1
            )[0]

    def set_condition(self, u, v, condition):

        if not self.graph.has_edge(u, v):
            return False

        if condition not in self.CONDITIONS:
            raise ValueError("Invalid traffic condition.")

        self.traffic[(u, v)] = condition

        return True

    def get_condition(self, u, v):

        return self.traffic.get(
            (u, v), "Free Flow"
        )

    def get_multiplier(self, u, v):

        return self.CONDITIONS[
            self.get_condition(u, v)
        ]

    def get_effective_speed(self, u, v, base_speed):

        base_speed = float(base_speed)

        if not math.isfinite(base_speed) or base_speed <= 0:
            raise ValueError("Invalid base speed.")

        return (
            base_speed
            * self.get_multiplier(u, v)
        )

    def get_travel_time(self, u, v, base_speed):

        distance = float(
            self.graph[u][v]["weight"]
        )

        speed = self.get_effective_speed(
            u, v, base_speed
        )

        return distance / (speed / 3.6)

    def update_traffic(self, change_rate=0.05):

        change_rate = float(change_rate)

        if not 0 <= change_rate <= 1:
            raise ValueError("Invalid change rate.")

        edges = list(self.graph.edges)

        count = int(len(edges) * change_rate)

        selected = self.rng.sample(
            edges, count
        )

        conditions = list(self.CONDITIONS)

        for edge in selected:

            self.traffic[edge] = self.rng.choices(
                conditions,
                weights=self.PROFILES[self.profile],
                k=1
            )[0]

        return selected

    def get_statistics(self):

        counts = {
            condition: 0
            for condition in self.CONDITIONS
        }

        for condition in self.traffic.values():
            counts[condition] += 1

        return counts
