import random
from collections import deque

import numpy as np


class ReplayBuffer:
    """Stores transitions for experience replay."""

    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=int(capacity))

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_action_mask
    ):
        state = np.asarray(state, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        next_action_mask = np.asarray(next_action_mask, dtype=bool)

        if state.ndim != 1 or next_state.ndim != 1:
            raise ValueError("States must be one-dimensional arrays.")

        if state.shape != next_state.shape:
            raise ValueError(
                f"State shape mismatch: {state.shape} vs {next_state.shape}"
            )

        if not np.all(np.isfinite(state)):
            raise ValueError("State contains NaN or infinite values.")

        if not np.all(np.isfinite(next_state)):
            raise ValueError("Next state contains NaN or infinite values.")

        if not np.isfinite(reward):
            raise ValueError("Reward must be finite.")

        self.buffer.append((
            state.copy(),
            int(action),
            float(reward),
            next_state.copy(),
            float(done),
            next_action_mask.copy()
        ))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones, next_masks = zip(
            *batch
        )

        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            np.asarray(next_masks, dtype=bool)
        )

    def __len__(self):
        return len(self.buffer)
