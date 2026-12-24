import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from replay_buffer import ReplayBuffer


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DQN Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_size),
        )

    def forward(self, state):
        return self.network(state)


class DQNAgent:
    """Double DQN with masked actions, replay, and gradient clipping."""

    def __init__(
        self,
        state_size,
        action_size,
        learning_rate=0.0002,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.997,
        batch_size=64,
        buffer_capacity=50000,
        target_update_frequency=500,
    ):
        self.state_size = int(state_size)
        self.action_size = int(action_size)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.batch_size = int(batch_size)
        self.target_update_frequency = int(target_update_frequency)
        self.training_steps = 0

        self.policy_network = QNetwork(self.state_size, self.action_size).to(DEVICE)
        self.target_network = QNetwork(self.state_size, self.action_size).to(DEVICE)
        self.target_network.load_state_dict(self.policy_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=float(learning_rate),
        )
        self.loss_function = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(buffer_capacity)

    def select_action(self, state, action_mask):
        state = np.asarray(state, dtype=np.float32)
        action_mask = np.asarray(action_mask, dtype=bool)

        if state.shape != (self.state_size,):
            raise ValueError(
                f"Expected state shape ({self.state_size},), received {state.shape}."
            )
        if action_mask.shape != (self.action_size,):
            raise ValueError(
                f"Expected action mask shape ({self.action_size},), received {action_mask.shape}."
            )
        if not np.all(np.isfinite(state)):
            raise ValueError("Observation contains NaN or infinite values.")

        valid_actions = np.flatnonzero(action_mask)
        if len(valid_actions) == 0:
            raise ValueError("No valid actions available.")

        if random.random() < self.epsilon:
            return int(random.choice(valid_actions))

        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=DEVICE
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_network(state_tensor)
            mask_tensor = torch.as_tensor(
                action_mask, dtype=torch.bool, device=DEVICE
            ).unsqueeze(0)
            q_values = q_values.masked_fill(~mask_tensor, -torch.inf)
            return int(q_values.argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, done, next_action_mask):
        self.memory.push(
            state, action, reward, next_state, done, next_action_mask
        )

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, next_masks = (
            self.memory.sample(self.batch_size)
        )

        states = torch.as_tensor(states, dtype=torch.float32, device=DEVICE)
        actions = torch.as_tensor(actions, dtype=torch.long, device=DEVICE).unsqueeze(1)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=DEVICE)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=DEVICE)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=DEVICE)
        next_masks = torch.as_tensor(next_masks, dtype=torch.bool, device=DEVICE)

        current_q = self.policy_network(states).gather(1, actions).squeeze(1)

        with torch.no_grad():
            # Double DQN: policy network chooses; target network evaluates.
            next_policy_q = self.policy_network(next_states)
            next_policy_q = next_policy_q.masked_fill(~next_masks, -torch.inf)
            has_valid_next = next_masks.any(dim=1)
            next_actions = next_policy_q.argmax(dim=1, keepdim=True)

            next_target_q = self.target_network(next_states)
            next_q = next_target_q.gather(1, next_actions).squeeze(1)
            next_q = torch.where(has_valid_next, next_q, torch.zeros_like(next_q))

            targets = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.loss_function(current_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.training_steps += 1
        if self.training_steps % self.target_update_frequency == 0:
            self.target_network.load_state_dict(self.policy_network.state_dict())

        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath):
        checkpoint = {
            "state_size": self.state_size,
            "action_size": self.action_size,
            "policy_network": self.policy_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "training_steps": self.training_steps,
        }
        torch.save(checkpoint, filepath)
        print("Model saved:", filepath)

    def load(self, filepath, load_optimizer=True):
        checkpoint = torch.load(filepath, map_location=DEVICE, weights_only=True)
        if checkpoint.get("state_size") != self.state_size:
            raise ValueError(
                f"Checkpoint state size {checkpoint.get('state_size')} "
                f"does not match environment state size {self.state_size}."
            )
        if checkpoint.get("action_size") != self.action_size:
            raise ValueError("Checkpoint action size does not match the environment.")

        self.policy_network.load_state_dict(checkpoint["policy_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        if load_optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])

        self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
        self.training_steps = int(checkpoint.get("training_steps", 0))
        print("Model loaded:", filepath)
