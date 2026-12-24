from __future__ import annotations

import json
import sqlite3

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_PATH = (
    PROJECT_ROOT
    / "output"
    / "agent_memory.db"
)


class AgentMemory:

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(self, database_path=DATABASE_PATH):

        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()

    def connect(self):

        connection = sqlite3.connect(
            str(self.database_path),
            timeout=10
        )

        connection.row_factory = sqlite3.Row

        return connection

    # ========================================================
    # DATABASE SCHEMA
    # ========================================================

    def initialize_database(self):

        with closing(self.connect()) as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS journeys (

                    journey_id TEXT PRIMARY KEY,

                    created_at TEXT NOT NULL,

                    start_node TEXT,

                    destination_node TEXT,

                    status TEXT NOT NULL,

                    algorithm TEXT,

                    distance_m REAL,

                    original_distance_m REAL,

                    elapsed_time_sec REAL,

                    reroute_count INTEGER,

                    blocked_edges INTEGER,

                    traffic_reroutes INTEGER,

                    estimated_time_saved_sec REAL,

                    dqn_success_count INTEGER,

                    dqn_failure_count INTEGER,

                    fallback_count INTEGER,

                    revisited_nodes INTEGER,

                    decision_count INTEGER,

                    metrics_json TEXT,

                    decisions_json TEXT,

                    events_json TEXT

                )
            """)

            connection.commit()

    # ========================================================
    # SAVE COMPLETED JOURNEY
    # ========================================================

    def save_journey(
        self,
        journey_id,
        simulator
    ):

        metrics = simulator.get_metrics()

        if metrics["status"] not in (
            "Arrived",
            "Failed"
        ):

            return False

        values = (

            str(journey_id),

            datetime.now(
                timezone.utc
            ).isoformat(),

            json.dumps(
                simulator.start,
                default=str
            ),

            json.dumps(
                simulator.destination,
                default=str
            ),

            metrics["status"],

            metrics["algorithm"],

            metrics["distance_travelled_m"],

            metrics["original_distance_m"],

            metrics["elapsed_time_sec"],

            metrics["reroute_count"],

            metrics["blocked_edges"],

            metrics.get(
                "traffic_reroute_count", 0
            ),

            metrics.get(
                "estimated_time_saved_sec", 0
            ),

            metrics["dqn_success_count"],

            metrics["dqn_failure_count"],

            metrics["fallback_count"],

            metrics["revisited_nodes"],

            metrics.get("decision_count", 0),

            json.dumps(
                metrics,
                default=str
            ),

            json.dumps(
                simulator.get_decision_history(),
                default=str
            ),

            json.dumps(
                simulator.events,
                default=str
            )
        )

        with closing(self.connect()) as connection:

            cursor = connection.execute("""

                INSERT INTO journeys VALUES (

                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?

                )

                ON CONFLICT(journey_id) DO NOTHING

            """, values)

            connection.commit()

            return cursor.rowcount > 0

    # ========================================================
    # RETRIEVE JOURNEY HISTORY
    # ========================================================

    def get_journeys(self, limit=100):

        with closing(self.connect()) as connection:

            rows = connection.execute("""

                SELECT

                    journey_id,
                    created_at,
                    start_node,
                    destination_node,
                    status,
                    algorithm,
                    distance_m,
                    original_distance_m,
                    elapsed_time_sec,
                    reroute_count,
                    blocked_edges,
                    traffic_reroutes,
                    estimated_time_saved_sec,
                    dqn_success_count,
                    dqn_failure_count,
                    fallback_count,
                    revisited_nodes,
                    decision_count

                FROM journeys

                ORDER BY created_at DESC

                LIMIT ?

            """, (max(1, int(limit)),)).fetchall()

            return [
                dict(row)
                for row in rows
            ]

    # ========================================================
    # RETRIEVE INDIVIDUAL JOURNEY
    # ========================================================

    def get_journey(self, journey_id):

        with closing(self.connect()) as connection:

            row = connection.execute("""

                SELECT *

                FROM journeys

                WHERE journey_id = ?

            """, (str(journey_id),)).fetchone()

            if row is None:
                return None

            journey = dict(row)

            journey["metrics"] = json.loads(
                journey.pop("metrics_json")
            )

            journey["decisions"] = json.loads(
                journey.pop("decisions_json")
            )

            journey["events"] = json.loads(
                journey.pop("events_json")
            )

            return journey

    # ========================================================
    # AGGREGATED MEMORY STATISTICS
    # ========================================================

    def get_summary(self):

        with closing(self.connect()) as connection:

            row = connection.execute("""

                SELECT

                    COUNT(*) AS total_journeys,

                    SUM(
                        CASE WHEN status = 'Arrived'
                        THEN 1 ELSE 0 END
                    ) AS successful_journeys,

                    SUM(
                        CASE WHEN status = 'Failed'
                        THEN 1 ELSE 0 END
                    ) AS failed_journeys,

                    AVG(
                        CASE WHEN status = 'Arrived'
                        THEN distance_m END
                    ) AS avg_distance_m,

                    AVG(
                        CASE WHEN status = 'Arrived'
                        THEN elapsed_time_sec END
                    ) AS avg_journey_time_sec,

                    SUM(distance_m)
                        AS total_distance_m,

                    SUM(reroute_count)
                        AS total_reroutes,

                    SUM(blocked_edges)
                        AS total_blocked_edges,

                    SUM(traffic_reroutes)
                        AS total_traffic_reroutes,

                    SUM(estimated_time_saved_sec)
                        AS total_estimated_time_saved_sec,

                    SUM(dqn_success_count)
                        AS total_dqn_successes,

                    SUM(dqn_failure_count)
                        AS total_dqn_failures,

                    SUM(fallback_count)
                        AS total_fallbacks,

                    SUM(decision_count)
                        AS total_decisions

                FROM journeys

            """).fetchone()

            summary = dict(row)

            summary = {
                key: (
                    value
                    if value is not None
                    else 0
                )
                for key, value in summary.items()
            }

            total = summary["total_journeys"]

            summary["success_rate_pct"] = (

                round(
                    summary["successful_journeys"]
                    / total * 100,
                    2
                )

                if total > 0

                else 0.0
            )

            return summary