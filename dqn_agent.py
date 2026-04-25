"""
Deep Q-Network agent for Snake.

Architecture : 11-dim state → Linear(256) → ReLU → Linear(256) → ReLU → Linear(3)
Training     : experience replay + hard-update target network (standard DQN)
Exploration  : ε-greedy with exponential decay
"""

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# State / action sizes must match encode_state() in snake.py
STATE_DIM  = 11   # 3 danger + 4 direction + 4 food-relative
ACTION_DIM = 3    # 0 = straight, 1 = turn right, 2 = turn left


# ── replay buffer ─────────────────────────────────────────────────────────────

@dataclass(slots=True)
class Transition:
    state:      np.ndarray
    action:     int
    reward:     float
    next_state: np.ndarray
    done:       bool


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000) -> None:
        self._buf: deque[Transition] = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self._buf.append(Transition(state, action, reward, next_state, done))

    def sample(self, n: int) -> list[Transition]:
        return random.sample(self._buf, n)

    def __len__(self) -> int:
        return len(self._buf)


# ── Q-network ─────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM,
                 action_dim: int = ACTION_DIM,
                 hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── agent ─────────────────────────────────────────────────────────────────────

class DQNAgent:
    """
    Standard DQN with:
      • ε-greedy exploration (exponential decay per learning step)
      • experience replay (uniform sampling)
      • target network (hard sync every `target_update` gradient steps)
      • Huber (SmoothL1) loss + gradient clipping
    """

    def __init__(
        self,
        state_dim:     int   = STATE_DIM,
        action_dim:    int   = ACTION_DIM,
        lr:            float = 1e-3,
        gamma:         float = 0.9,       # discount — short horizon suits Snake
        epsilon:       float = 1.0,
        epsilon_min:   float = 0.01,
        epsilon_decay: float = 0.995,     # applied once per gradient step
        batch_size:    int   = 64,
        target_update: int   = 200,       # gradient steps between target syncs
        device:        str   = "auto",
    ) -> None:

        self.action_dim    = action_dim
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size    = batch_size
        self.target_update = target_update
        self._grad_steps   = 0

        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else
                "mps"  if torch.backends.mps.is_available() else
                "cpu"
            )
        else:
            self.device = torch.device(device)

        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self._sync_target()
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn   = nn.SmoothL1Loss()   # Huber — less sensitive to outlier rewards
        self.memory    = ReplayBuffer()

    # ── public API ──────────────────────────────────────────────────────────

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        """
        Select an action.
        greedy=True  → argmax Q (used at inference / watch time)
        greedy=False → ε-greedy (used during training)
        """
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32,
                             device=self.device).unsqueeze(0)
            return int(self.policy_net(s).argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, done) -> None:
        """Store a transition in the replay buffer."""
        self.memory.push(state, action, reward, next_state, done)

    def learn(self) -> float | None:
        """
        Sample a mini-batch, compute the DQN loss, and take one gradient step.
        Returns the loss value, or None if the buffer is still too small.
        """
        if len(self.memory) < self.batch_size:
            return None

        batch      = self.memory.sample(self.batch_size)
        states     = torch.tensor(np.array([t.state      for t in batch]),
                                  dtype=torch.float32, device=self.device)
        actions    = torch.tensor([t.action for t in batch],
                                  dtype=torch.long,    device=self.device).unsqueeze(1)
        rewards    = torch.tensor([t.reward for t in batch],
                                  dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(np.array([t.next_state for t in batch]),
                                   dtype=torch.float32, device=self.device)
        dones      = torch.tensor([t.done for t in batch],
                                  dtype=torch.float32, device=self.device).unsqueeze(1)

        # Q(s, a)  — only the value for the chosen action
        current_q = self.policy_net(states).gather(1, actions)

        # r + γ · max_a' Q̂(s', a')   — target net; zero out terminal steps
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1, keepdim=True).values
            target_q   = rewards + self.gamma * max_next_q * (1.0 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        # decay exploration after each gradient update
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # periodically copy policy weights into target network
        self._grad_steps += 1
        if self._grad_steps % self.target_update == 0:
            self._sync_target()

        return loss.item()

    def save(self, path: str) -> None:
        torch.save({
            "policy": self.policy_net.state_dict(),
            "optim":  self.optimizer.state_dict(),
            "eps":    self.epsilon,
            "steps":  self._grad_steps,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(ckpt["policy"])
        self._sync_target()
        self.optimizer.load_state_dict(ckpt["optim"])
        self.epsilon     = ckpt["eps"]
        self._grad_steps = ckpt["steps"]
        print(f"Loaded checkpoint '{path}'  (eps={self.epsilon:.4f}, "
              f"grad_steps={self._grad_steps:,})")

    # ── private ─────────────────────────────────────────────────────────────

    def _sync_target(self) -> None:
        self.target_net.load_state_dict(self.policy_net.state_dict())
