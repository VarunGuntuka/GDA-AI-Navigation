import random
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from navigation_env import RoadNavigationEnv
from dqn_agent import DQNAgent


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "ai" / "models"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "output"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# New model. Original checkpoint will NOT be overwritten.
MODEL_PATH = MODEL_DIR / "loop_aware_double_dqn.pth"

EVALUATION_PATH = OUTPUT_DIR / "loop_aware_dqn_evaluation.csv"

HISTORY_PATH = OUTPUT_DIR / "loop_aware_dqn_training_history.csv"


# ============================================================
# 2. HYPERPARAMETERS
# ============================================================

EPISODES = 800
MAX_STEPS = 300

LEARNING_RATE = 0.0002
GAMMA = 0.99

BATCH_SIZE = 64
BUFFER_CAPACITY = 50000

EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.997

TARGET_UPDATE_FREQUENCY = 500
CHECKPOINT_INTERVAL = 100

EVALUATION_EPISODES = 25

RANDOM_SEED = 42


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# 4. DEVICE INFORMATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\n========== DEVICE INFORMATION ==========")
print("Training device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("GPU unavailable. Using CPU.")


# ============================================================
# 5. CURRICULUM LEARNING
# ============================================================

def curriculum(episode):

    if episode <= 150:

        level = 1

        closure_rate = random.choice([
            0.0, 0.002, 0.005
        ])

    elif episode <= 300:

        level = random.choice([1, 2])

        closure_rate = random.choice([
            0.0, 0.002, 0.005, 0.01
        ])

    elif episode <= 500:

        level = random.choice([1, 2, 3])

        closure_rate = random.choice([
            0.002, 0.005, 0.01, 0.015
        ])

    else:

        level = random.choice([1, 2, 3, 4])

        closure_rate = random.choice([
            0.0, 0.005, 0.01, 0.015, 0.02
        ])

    return level, closure_rate


# ============================================================
# 6. EVALUATION FUNCTION
# ============================================================

def evaluate(env, agent, closure_rate, label):

    old_epsilon = agent.epsilon

    agent.epsilon = 0.0

    successes = 0

    rewards = []
    distances = []
    stretches = []
    steps_all = []

    try:

        for level in range(1, 5):

            for episode in range(EVALUATION_EPISODES):

                seed = (
                    50000
                    + int(closure_rate * 100000)
                    + level * 1000
                    + episode
                )

                state, reset_info = env.reset(
                    seed=seed,
                    options={
                        "curriculum_level": level,
                        "closure_rate": closure_rate
                    }
                )

                total_reward = 0.0
                total_distance = 0.0

                steps = 0
                success = False

                for _ in range(MAX_STEPS):

                    action = agent.select_action(
                        state,
                        env.action_masks()
                    )

                    (
                        next_state,
                        reward,
                        terminated,
                        truncated,
                        info
                    ) = env.step(action)

                    state = next_state

                    total_reward += reward

                    total_distance += info.get(
                        "edge_distance", 0.0
                    )

                    steps += 1

                    if info.get("reached_destination", False):

                        success = True
                        break

                    if terminated or truncated:
                        break

                successes += int(success)

                rewards.append(total_reward)
                distances.append(total_distance)
                steps_all.append(steps)

                shortest_distance = reset_info.get(
                    "shortest_path_distance", 0.0
                )

                if success and shortest_distance > 0:

                    stretches.append(
                        total_distance / shortest_distance
                    )

    finally:

        agent.epsilon = old_epsilon

    total_episodes = 4 * EVALUATION_EPISODES

    return {

        "label": label,

        "closure_rate": closure_rate,

        "successes": successes,

        "total": total_episodes,

        "success_rate": (
            100.0 * successes / total_episodes
        ),

        "avg_reward": float(np.mean(rewards)),

        "avg_distance": float(np.mean(distances)),

        "avg_steps": float(np.mean(steps_all)),

        "avg_stretch": (
            float(np.mean(stretches))
            if stretches else None
        )
    }


# ============================================================
# 7. SAVE TRAINING HISTORY
# ============================================================

def save_training_history(
    rewards,
    losses,
    successes,
    steps_history
):

    with HISTORY_PATH.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "episode",
            "reward",
            "loss",
            "success",
            "steps"
        ])

        for i in range(len(rewards)):

            writer.writerow([
                i + 1,
                rewards[i],
                losses[i],
                successes[i],
                steps_history[i]
            ])

    print("Training history saved:", HISTORY_PATH)


# ============================================================
# 8. SAVE EVALUATION RESULTS
# ============================================================

def save_evaluation_results(results):

    with EVALUATION_PATH.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("Evaluation results saved:", EVALUATION_PATH)


# ============================================================
# 9. SAVE TRAINING PLOTS
# ============================================================

def save_training_plots(
    rewards,
    losses,
    successes,
    steps_history
):

    plots = [

        (
            rewards,
            "Episode reward",
            "Loop-Aware DQN Rewards",
            "loop_aware_dqn_rewards.png"
        ),

        (
            losses,
            "Mean loss",
            "Loop-Aware DQN Loss",
            "loop_aware_dqn_loss.png"
        ),

        (
            steps_history,
            "Steps",
            "Loop-Aware DQN Episode Steps",
            "loop_aware_dqn_steps.png"
        ),

        (
            np.asarray(successes) * 100,
            "Success (%)",
            "Loop-Aware DQN Episode Success",
            "loop_aware_dqn_success.png"
        )
    ]

    for values, ylabel, title, filename in plots:

        plt.figure(figsize=(10, 5))

        plt.plot(values)

        plt.xlabel("Episode")
        plt.ylabel(ylabel)

        plt.title(title)

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(OUTPUT_DIR / filename)

        plt.close()

    print("Training plots saved:", OUTPUT_DIR)


# ============================================================
# 10. MAIN TRAINING FUNCTION
# ============================================================

def main():

    env = RoadNavigationEnv(max_steps=MAX_STEPS)

    try:

        # ----------------------------------------------------
        # ENVIRONMENT INFORMATION
        # ----------------------------------------------------

        state_size = env.observation_space.shape[0]
        action_size = env.action_space.n

        print("\n========== ENVIRONMENT INFORMATION ==========")

        print("Observation size:", state_size)
        print("Action size:", action_size)

        if state_size != 49:

            raise ValueError(
                f"Expected observation size 49, "
                f"received {state_size}. "
                f"Check navigation_env.py."
            )

        # ----------------------------------------------------
        # INITIALIZE DQN AGENT
        # ----------------------------------------------------

        agent = DQNAgent(

            state_size=state_size,

            action_size=action_size,

            learning_rate=LEARNING_RATE,

            gamma=GAMMA,

            epsilon=EPSILON_START,

            epsilon_min=EPSILON_MIN,

            epsilon_decay=EPSILON_DECAY,

            batch_size=BATCH_SIZE,

            buffer_capacity=BUFFER_CAPACITY,

            target_update_frequency=TARGET_UPDATE_FREQUENCY
        )

        # ----------------------------------------------------
        # TRAINING METRICS
        # ----------------------------------------------------

        rewards = []
        losses = []
        successes = []
        steps_history = []

        success_count = 0
        timeout_count = 0

        rolling_success = []

        # ----------------------------------------------------
        # TRAINING START
        # ----------------------------------------------------

        print("\n==============================================")
        print("       LOOP-AWARE DOUBLE DQN TRAINING")
        print("==============================================")

        print("Episodes:", EPISODES)
        print("Maximum steps:", MAX_STEPS)
        print("Learning rate:", LEARNING_RATE)
        print("Gamma:", GAMMA)
        print("Batch size:", BATCH_SIZE)
        print("Replay buffer:", BUFFER_CAPACITY)
        print("Epsilon decay:", EPSILON_DECAY)

        print("\nNew model:", MODEL_PATH)
        print("Original checkpoint will remain untouched.")

        # ====================================================
        # TRAINING LOOP
        # ====================================================

        for episode in range(1, EPISODES + 1):

            level, closure_rate = curriculum(episode)

            state, reset_info = env.reset(
                options={
                    "curriculum_level": level,
                    "closure_rate": closure_rate
                }
            )

            total_reward = 0.0
            total_distance = 0.0

            episode_losses = []

            success = False
            timeout = False

            episode_steps = 0

            # ------------------------------------------------
            # EPISODE STEPS
            # ------------------------------------------------

            for _ in range(MAX_STEPS):

                action = agent.select_action(
                    state,
                    env.action_masks()
                )

                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                # Store experience.
                # Keep original terminal/truncation handling.
                next_action_mask = env.action_masks()

                agent.remember(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated,
                    next_action_mask
                )

                # Update neural network.
                loss = agent.train_step()

                if loss is not None:
                    episode_losses.append(loss)

                # Update state and metrics.
                state = next_state

                total_reward += reward

                total_distance += info.get(
                    "edge_distance", 0.0
                )

                episode_steps += 1

                # Check success.
                if info.get("reached_destination", False):
                    success = True

                if truncated:
                    timeout = True

                if terminated or truncated:
                    break

            # ------------------------------------------------
            # END OF EPISODE
            # ------------------------------------------------

            agent.decay_epsilon()

            mean_loss = (
                float(np.mean(episode_losses))
                if episode_losses else 0.0
            )

            rewards.append(total_reward)
            losses.append(mean_loss)

            successes.append(int(success))
            steps_history.append(episode_steps)

            success_count += int(success)
            timeout_count += int(timeout)

            rolling_success.append(success)

            # ------------------------------------------------
            # PROGRESS REPORT
            # ------------------------------------------------

            if episode % 10 == 0:

                recent_success = (
                    np.mean(rolling_success[-20:]) * 100
                )

                recent_reward = np.mean(rewards[-10:])

                recent_steps = np.mean(steps_history[-10:])

                print(

                    f"Episode {episode}/{EPISODES} | "

                    f"Level {level} | "

                    f"Closures {len(env.blocked_edges)} "
                    f"({closure_rate:.3%}) | "

                    f"Recent success {recent_success:.1f}% | "

                    f"Reward {recent_reward:.3f} | "

                    f"Steps {recent_steps:.1f} | "

                    f"Epsilon {agent.epsilon:.4f} | "

                    f"Loss {mean_loss:.5f}"
                )

            # ------------------------------------------------
            # PERIODIC CHECKPOINTS
            # ------------------------------------------------

            if episode % CHECKPOINT_INTERVAL == 0:

                checkpoint_path = (
                    CHECKPOINT_DIR
                    / f"loop_aware_dqn_{episode}.pth"
                )

                agent.save(str(checkpoint_path))

        # ====================================================
        # SAVE FINAL MODEL
        # ====================================================

        agent.save(str(MODEL_PATH))

        # ====================================================
        # TRAINING SUMMARY
        # ====================================================

        print("\n==============================================")
        print("             TRAINING SUMMARY")
        print("==============================================")

        print(
            "Successful episodes:",
            success_count,
            "/",
            EPISODES
        )

        print(
            "Training success rate:",
            f"{100 * success_count / EPISODES:.2f}%"
        )

        print("Timeout episodes:", timeout_count)

        print(
            "Mean reward:",
            f"{np.mean(rewards):.3f}"
        )

        print(
            "Mean steps:",
            f"{np.mean(steps_history):.2f}"
        )

        print(
            "Final epsilon:",
            f"{agent.epsilon:.4f}"
        )

        # ====================================================
        # SAVE TRAINING HISTORY
        # ====================================================

        save_training_history(
            rewards,
            losses,
            successes,
            steps_history
        )

        # ====================================================
        # GREEDY EVALUATION
        # ====================================================

        print("\n==============================================")
        print("              GREEDY EVALUATION")
        print("==============================================")

        evaluation_results = []

        evaluation_conditions = [

            (0.0, "No closures"),

            (0.005, "Light closures"),

            (0.01, "Moderate closures"),

            (0.02, "Heavy closures")
        ]

        for rate, label in evaluation_conditions:

            result = evaluate(
                env,
                agent,
                rate,
                label
            )

            evaluation_results.append(result)

            print(

                f"\n{label} ({rate:.2%}) | "

                f"Success {result['successes']}/"
                f"{result['total']} "

                f"({result['success_rate']:.1f}%) | "

                f"Reward {result['avg_reward']:.3f} | "

                f"Distance {result['avg_distance']:.1f} m | "

                f"Steps {result['avg_steps']:.1f} | "

                f"Successful stretch "
                f"{result['avg_stretch']}"
            )

        # ====================================================
        # SAVE EVALUATION RESULTS
        # ====================================================

        save_evaluation_results(
            evaluation_results
        )

        # ====================================================
        # SAVE TRAINING PLOTS
        # ====================================================

        save_training_plots(
            rewards,
            losses,
            successes,
            steps_history
        )

        # ====================================================
        # FINAL OUTPUT
        # ====================================================

        print("\n==============================================")
        print("             EXPERIMENT COMPLETED")
        print("==============================================")

        print("Final model:", MODEL_PATH)

        print("Training history:", HISTORY_PATH)

        print("Evaluation results:", EVALUATION_PATH)

        print("Plots directory:", OUTPUT_DIR)

        print("Checkpoints directory:", CHECKPOINT_DIR)

    finally:

        env.close()


# ============================================================
# 11. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()