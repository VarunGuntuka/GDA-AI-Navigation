from navigation_env import RoadNavigationEnv

# Initialize environment.
env = RoadNavigationEnv()

# Start an episode.
state, info = env.reset()

print("\n========== ENVIRONMENT TEST ==========")

print("Start:", info["start"])
print("Destination:", info["destination"])

print("\nState shape:", state.shape)
print("Action space:", env.action_space)
print("Observation space:", env.observation_space)

print("\nAvailable actions:", env.action_masks())

# Simulate a few random valid actions.
for step in range(10):

    valid_actions = env.action_masks().nonzero()[0]

    if len(valid_actions) == 0:
        print("No available actions.")
        break

    action = int(env.np_random.choice(valid_actions))

    state, reward, terminated, truncated, info = env.step(action)

    print(
        f"Step {step + 1}: "
        f"Reward={reward:.3f}, "
        f"Euclidean Distance={info['distance_remaining']:.2f}m, "
        f"Road Distance={info['road_distance_remaining']:.2f}m"
    )

    if terminated or truncated:
        print("Episode finished.")
        break

print("\nEnvironment test completed!")