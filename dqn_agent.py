"""
Deep Q-Network agent for Snake.

Architecture : 11-dim state → Linear(256) → ReLU → Linear(256) → ReLU → Linear(3)
Training     : experience replay + hard-update target network (standard DQN)
Exploration  : ε-greedy with exponential decay per gradient step

Recommended hyperparameters
────────────────────────────
Vector DQN (dqn-linear)  — defaults set here:
  lr=5e-4  gamma=0.95  epsilon_decay=0.999  epsilon_min=0.02
  batch=128  target_update=100  buffer=50_000

CNN DQN (dqn-cnn)  — use DQNAgent.for_cnn() factory:
  lr=1e-4  gamma=0.95  epsilon_decay=0.9997  epsilon_min=0.02
  batch=64  target_update=500  buffer=100_000
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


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
    """Fixed-capacity circular buffer for experience replay."""

    def __init__(self, capacity: int = 50_000) -> None:
        self._buf: deque[Transition] = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self._buf.append(Transition(
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done),
        ))

    def sample(self, n: int) -> list[Transition]:
        # Guard: never request more samples than the buffer holds.
        return random.sample(self._buf, min(n, len(self._buf)))

    def __len__(self) -> int:
        return len(self._buf)


# ── networks ──────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """MLP Q-network for low-dimensional vector observations."""

    def __init__(
        self,
        state_dim:  int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden:     int = 256,
    ) -> None:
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


class CNNQNetwork(nn.Module):
    """
    Convolutional Q-network for board-shaped visual observations.

    The linear head size is computed from a dummy forward pass so this
    is board-size-agnostic — no hardcoded spatial dimension products.
    BatchNorm after the first conv stabilises training on sparse inputs.
    Dropout before the final linear reduces overfitting.
    """

    def __init__(
        self,
        input_shape: tuple[int, int, int],
        action_dim:  int = ACTION_DIM,
        hidden:      int = 128,
    ) -> None:
        super().__init__()
        channels, _, _ = input_shape

        self.features = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Infer flat feature dimension at build time — never hardcode.
        with torch.no_grad():
            flat_size = int(self.features(torch.zeros(1, *input_shape)).flatten(1).shape[1])

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


# ── agent ─────────────────────────────────────────────────────────────────────

class DQNAgent:
    """
    Standard DQN with:
      • ε-greedy exploration (exponential decay per gradient step)
      • Experience replay with uniform sampling
      • Hard target-network sync every `target_update` gradient steps
      • Huber loss + gradient-norm clipping
    """

    def __init__(
        self,
        state_dim:       int   = STATE_DIM,
        action_dim:      int   = ACTION_DIM,
        lr:              float = 5e-4,      # 5e-4 more stable than 1e-3
        gamma:           float = 0.95,      # slightly longer horizon than 0.9
        epsilon:         float = 1.0,
        epsilon_min:     float = 0.02,      # 2% floor keeps live exploration
        epsilon_decay:   float = 0.999,     # per gradient step
        batch_size:      int   = 128,
        target_update:   int   = 100,       # fast sync for small MLP
        buffer_capacity: int   = 50_000,
        # !! "auto" resolved at __init__ time, NOT at module import time.
        # The old default `"cuda" if torch.cuda.is_available() else "cpu"`
        # was evaluated once when the module loaded, silently ignoring MPS.
        device:          str   = "auto",
        network_type:    str   = "vector",
        input_shape:     tuple[int, ...] | None = None,
    ) -> None:

        if network_type not in ("vector", "cnn"):
            raise ValueError("network_type must be 'vector' or 'cnn'")
        if network_type == "cnn" and input_shape is None:
            raise ValueError("input_shape required for network_type='cnn'")

        self.state_dim      = state_dim
        self.action_dim     = action_dim
        self.lr             = lr
        self.gamma          = gamma
        self.epsilon        = epsilon
        self.epsilon_min    = epsilon_min
        self.epsilon_decay  = epsilon_decay
        self.batch_size     = batch_size
        self.target_update  = target_update
        self.network_type   = network_type
        self.input_shape    = tuple(input_shape) if input_shape is not None else (state_dim,)
        self._grad_steps    = 0

        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else
                "mps"  if torch.backends.mps.is_available() else
                "cpu"
            )
        else:
            self.device = torch.device(device)

        self.policy_net = self._build_network().to(self.device)
        self.target_net = self._build_network().to(self.device)
        self._sync_target()
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.loss_fn   = nn.SmoothL1Loss()
        self.memory    = ReplayBuffer(capacity=buffer_capacity)

    # ── factory ─────────────────────────────────────────────────────────────

    @classmethod
    def for_cnn(
        cls,
        input_shape: tuple[int, int, int],
        **kwargs,
    ) -> "DQNAgent":
        """
        Factory with CNN-appropriate defaults. Override via kwargs.
          lr=1e-4, batch_size=64, target_update=500, buffer=100_000
        """
        defaults: dict = dict(
            lr=1e-4,
            epsilon_decay=0.9997,
            batch_size=64,
            target_update=500,
            buffer_capacity=100_000,
            network_type="cnn",
            input_shape=input_shape,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    # ── public API ──────────────────────────────────────────────────────────

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        """greedy=False → ε-greedy (train), greedy=True → argmax Q (watch)."""
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32,
                                device=self.device).unsqueeze(0)
            return int(self.policy_net(s).argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, done) -> None:
        self.memory.push(state, action, reward, next_state, done)

    def learn(self) -> float | None:
        """One gradient step. Returns loss or None if buffer is too small."""
        if len(self.memory) < self.batch_size:
            return None

        batch       = self.memory.sample(self.batch_size)
        states      = torch.tensor(np.array([t.state      for t in batch]),
                                   dtype=torch.float32, device=self.device)
        actions     = torch.tensor([t.action for t in batch],
                                   dtype=torch.long,    device=self.device).unsqueeze(1)
        rewards     = torch.tensor([t.reward for t in batch],
                                   dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(np.array([t.next_state for t in batch]),
                                   dtype=torch.float32, device=self.device)
        dones       = torch.tensor([t.done  for t in batch],
                                   dtype=torch.float32, device=self.device).unsqueeze(1)

        current_q = self.policy_net(states).gather(1, actions)

        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1, keepdim=True).values
            target_q   = rewards + self.gamma * max_next_q * (1.0 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self._grad_steps += 1
        if self._grad_steps % self.target_update == 0:
            self._sync_target()

        return loss.item()

    def save(self, path: str) -> None:
        torch.save({
            "policy":       self.policy_net.state_dict(),
            "optim":        self.optimizer.state_dict(),
            "eps":          self.epsilon,
            "grad_steps":   self._grad_steps,
            "network_type": self.network_type,
            "input_shape":  self.input_shape,
            "state_dim":    self.state_dim,
            "action_dim":   self.action_dim,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)

        ck_type   = ckpt.get("network_type", "vector")
        ck_shape  = tuple(ckpt.get("input_shape", (ckpt.get("state_dim", STATE_DIM),)))
        ck_sdim   = int(ckpt.get("state_dim",
                        ck_shape[0] if ck_type == "vector" else STATE_DIM))
        ck_adim   = int(ckpt.get("action_dim", ACTION_DIM))

        arch_changed = (
            ck_type  != self.network_type or
            ck_shape != self.input_shape  or
            ck_sdim  != self.state_dim    or
            ck_adim  != self.action_dim
        )

        if arch_changed:
            self.network_type = ck_type
            self.input_shape  = ck_shape
            self.state_dim    = ck_sdim
            self.action_dim   = ck_adim
            self.policy_net   = self._build_network().to(self.device)
            self.target_net   = self._build_network().to(self.device)
            # Do NOT load old optimizer state — it belongs to the old
            # parameter groups and would silently corrupt momentum buffers.
            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)

        self.policy_net.load_state_dict(ckpt["policy"])
        self._sync_target()
        self.target_net.eval()

        if not arch_changed:
            self.optimizer.load_state_dict(ckpt["optim"])

        self.epsilon     = ckpt["eps"]
        self._grad_steps = ckpt.get("grad_steps", ckpt.get("steps", 0))
        print(f"Loaded '{path}'  ({self.network_type}, "
              f"ε={self.epsilon:.4f}, grad_steps={self._grad_steps:,})")

    # ── private ─────────────────────────────────────────────────────────────

    def _sync_target(self) -> None:
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def _build_network(self) -> nn.Module:
        if self.network_type == "cnn":
            if len(self.input_shape) != 3:
                raise ValueError("CNN input_shape must be (channels, rows, cols)")
            return CNNQNetwork(
                input_shape=self.input_shape,   # type: ignore[arg-type]
                action_dim=self.action_dim,
            )
        return QNetwork(self.state_dim, self.action_dim)