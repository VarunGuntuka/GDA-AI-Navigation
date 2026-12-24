from navigation_env import RoadNavigationEnv

env = RoadNavigationEnv()

print("\n========== CURRICULUM TEST ==========")

for level in range(1, 5):

    env.set_curriculum_level(level)

    state, info = env.reset()

    start = info["start"]
    destination = info["destination"]

    distance = env.euclidean_distance(
        start,
        destination
    )

    print(f"\nCurriculum Level: {level}")
    print("Start:", start)
    print("Destination:", destination)
    print("Euclidean Distance:", round(distance, 2), "metres")
    print("Fallback Used:", info["curriculum_fallback"])
    print("State Shape:", state.shape)
    print("Available Actions:", env.action_masks())

    assert state.shape == env.observation_space.shape
    assert env.action_masks().any()

print("\nCurriculum test completed successfully!")