# GDA-AI-Project
# GDA + AI — Intelligent Autonomous Road Navigation

An intelligent geospatial navigation system integrating Geographic
Data Analysis (GDA), graph-based routing, Deep Reinforcement Learning,
autonomous decision-making and Explainable AI.

The system simulates vehicle navigation across the real-world road
network of Indiranagar, Bengaluru, using OpenStreetMap data.

## Key Features

- OpenStreetMap road network extraction and preprocessing.
- Directed road graph construction with one-way road constraints.
- A* and Utility-Based routing.
- Loop-Aware Double Deep Q-Network (Double DQN).
- Interactive vehicle navigation on a geographical map.
- Autonomous rerouting during road closures.
- Dynamic simulated traffic conditions.
- Traffic-aware travel time optimization.
- Explainable AI decision intelligence.
- Persistent journey memory using SQLite.
- Historical performance analytics and downloadable journey reports.

## System Architecture

```mermaid
flowchart TD
    A[OpenStreetMap Dataset] --> B[Geospatial Data Processing]
    B --> C[Directed Road Network Graph]
    C --> D[Road Navigation Environment]
    D --> E[Loop-Aware Double DQN Agent]
    E --> F[Autonomous Navigation Simulator]
    G[Road Blockages] --> F
    H[Traffic Manager] --> F
    F --> I[Traffic-Aware A* Router]
    F --> J[Decision Explainer]
    F --> K[A* Fallback]
    F --> L[Persistent Agent Memory]
    F --> M[Interactive Streamlit Dashboard]
    J --> M
    L --> M
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep reinforcement learning | PyTorch |
| Reinforcement learning environment | Gymnasium |
| Geospatial processing | GeoPandas, Shapely, PyProj |
| Road network analysis | NetworkX |
| Dashboard | Streamlit |
| Interactive maps | Folium, Leaflet |
| Data analysis | NumPy, Pandas |
| Visualization | Plotly, Matplotlib |
| Persistent memory | SQLite |
| Road network dataset | OpenStreetMap |

## Study Area

**Indiranagar, Bengaluru, Karnataka, India**

The road network was extracted from OpenStreetMap and transformed
into a metric coordinate reference system (EPSG:32643) for accurate
projected distance calculations.

### Road Network Statistics

| Metric | Value |
|---|---:|
| Extracted road features | 1,180 |
| Graph nodes | 3,543 |
| Directed edges | 7,422 |
| Largest strongly connected component | 3,316 nodes |
| Navigation component directed edges | 7,141 |

## Navigation Algorithms

### 1. A* Search

Traditional graph-based routing using road distance as the
optimization objective.

### 2. Utility-Based Routing

A heuristic routing approach that evaluates candidate road
segments using a utility function.

### 3. Loop-Aware Double DQN

A trained reinforcement learning agent that selects navigation
actions based on the current road environment and destination.

The model incorporates loop-aware navigation features to reduce
repeated node visits.

| Model configuration | Value |
|---|---:|
| Observation dimensions | 49 |
| Maximum available actions | 5 |
| Inference strategy | Greedy |
| Default maximum steps | 300 |

### 4. Traffic-Aware A*

An adaptive routing mechanism that evaluates alternative routes
using estimated travel time under simulated traffic conditions.

## Autonomous Navigation Agent

The navigation system follows a perception-decision-action cycle:

1. Observe the current navigation environment.
2. Generate a route using the trained Double DQN model.
3. Execute vehicle movement.
4. Detect road closures and traffic changes.
5. Evaluate whether rerouting is necessary.
6. Generate and validate alternative routes.
7. Explain the resulting decisions.
8. Store terminal journey outcomes in persistent memory.

A* fallback is available when the primary DQN route planner fails
and a valid alternative directed route exists.

## Explainable AI

The Decision Explainer records:

- Decision category.
- Selected routing algorithm.
- Decision trigger.
- Reason for the decision.
- Selected action.
- Decision outcome.
- Supporting numerical evidence.

The explanations describe system-level decisions and observed
routing outcomes rather than internal neural-network feature
attribution.

## Persistent Agent Memory

A SQLite database stores historical navigation journeys,
including:

- Start and destination coordinates.
- Successful and failed journey outcomes.
- Travel distance and driving time.
- Road closures and rerouting events.
- DQN performance and fallback usage.
- AI decision history.
- Historical event logs.

The database provides persistent episodic memory and performance
analytics. It does not automatically retrain the DQN model.

## Evaluation Results

The complete autonomous navigation agent was evaluated across
100 journeys, with 20 journeys in each of five scenarios.

| Scenario | Successful Journeys | Success Rate |
|---|---:|---:|
| Normal Navigation | 20/20 | 100% |
| Dynamic Road Closure | 16/20 | 80% |
| Congested Navigation | 19/20 | 95% |
| Intelligent Navigation | 20/20 | 100% |
| Complex Environment | 17/20 | 85% |
| **Overall** | **92/100** | **92%** |

### Agent Performance

- Overall journey success rate: 92%.
- DQN planning success among attempted plans: 100%.
- Journeys using A* fallback during this evaluation: 0%.
- Average repeated node visits in intelligent navigation: 0.
- Final system integration tests: 10/10 passed.

### Traffic Optimization

| Navigation Strategy | Average Successful Journey Time |
|---|---:|
| Congested Navigation | 899.36 seconds |
| Intelligent Navigation | 537.12 seconds |

Intelligent traffic routing achieved a 40.28% lower average
successful journey time in this evaluation.

This is a descriptive comparison; the successful journey
subsets differ between the two scenarios.

## Project Structure

```text
GDA-AI-Project/
├── ai/
│   ├── models/
│   │   └── loop_aware_double_dqn.pth
│   ├── navigation_env.py
│   ├── dqn_agent.py
│   ├── dqn_router.py
│   ├── navigation_simulator.py
│   ├── traffic_manager.py
│   ├── traffic_router.py
│   ├── decision_explainer.py
│   ├── agent_memory.py
│   ├── evaluate_navigation_agent.py
│   └── test_final_integration.py
├── data/
├── diagnostics/
├── gda/
├── output/
├── tests/
├── visualization/
│   └── live_navigation_map/
├── dashboard.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Create and activate a Python virtual environment, or activate
an existing Conda environment.

```bash
conda activate gda_ai
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

Ensure the following navigation artifacts are available:

```text
output/directed_navigation_graph.graphml
ai/models/loop_aware_double_dqn.pth
```

## Running the Application

```bash
streamlit run dashboard.py
```

## Running the Evaluation

```bash
python -m ai.evaluate_navigation_agent
```

## Running Integration Tests

```bash
python -m ai.test_final_integration
```

## Dashboard Modules

- Overview
- Road Network
- Route Planning
- AI Navigation
- Journey History
- Road Closures
- Algorithm Comparison
- Performance Analytics
- Training Analytics

## Limitations

- Navigation is restricted to the extracted study area.
- Traffic and road closures are simulated rather than obtained
  from live traffic services.
- Vehicle motion is simulated and does not control a real vehicle.
- Road closures may make destinations unreachable.
- The trained model does not guarantee globally optimal routes.
- Traffic-aware rerouting uses classical graph search.
- Persistent memory records experiences but does not perform
  continuous reinforcement learning.
- The system has not been validated for real-world safety-critical
  navigation.

## Future Enhancements

- Real-time traffic data integration.
- Larger geographical coverage.
- Personalized routing preferences.
- Continuous reinforcement learning.
- Multi-agent traffic coordination.
- Cloud deployment with durable database storage.

## Dataset Attribution

Road network data: © OpenStreetMap contributors.

https://www.openstreetmap.org/copyright