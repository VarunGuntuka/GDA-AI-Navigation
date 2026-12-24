
from ai.dqn_router import DQNRouter
from ai.navigation_simulator import NavigationSimulator

router = DQNRouter()

simulator = NavigationSimulator(
    router=router,
    speed_kmh=30,
    max_steps=300,
    allow_fallback=True
)

try:

    # Select a reachable journey from the environment.
    _, info = router.env.reset(
        seed=42,
        options={
            "curriculum_level": 3,
            "closure_rate": 0.0
        }
    )

    start = info["start"]
    destination = info["destination"]

    print("\nSTART:", start)
    print("DESTINATION:", destination)

    success = simulator.start_navigation(
        start,
        destination
    )

    if not success:
        raise RuntimeError("Initial planning failed.")

    print("\nINITIAL METRICS")
    print(simulator.get_metrics())

    blockage_triggered = False

    for tick in range(2000):

        if simulator.status != "Navigating":
            break

        simulator.advance(delta_seconds=2)

        metrics = simulator.get_metrics()

        # Trigger blockage after 25% of the journey.
        if (
            simulator.status == "Navigating"
            and not blockage_triggered
            and metrics["progress_percent"] >= 25
        ):

            print("\nROAD BLOCKAGE TRIGGERED")

            simulator.block_road_ahead(
                lookahead=3
            )

            blockage_triggered = True

        if tick % 10 == 0:

            print(
                "Status:", metrics["status"],
                "| Progress:",
                metrics["progress_percent"],
                "| Distance:",
                metrics["distance_travelled_m"]
            )

    print("\nFINAL JOURNEY METRICS")

    for key, value in simulator.get_metrics().items():
        print(f"{key}: {value}")

    print("\nNAVIGATION EVENT LOG")

    for event in simulator.events:
        print(event)

finally:

    router.close()
