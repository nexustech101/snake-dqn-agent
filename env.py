"""RL environment and observation encoder for Snake experiments."""

from __future__ import annotations

from collections import deque

import numpy as np

from rewards import BaselineReward, RewardContext, RewardStrategy
from snake import (
    COLS,
    ROWS,
    Snake,
    Vec,
    action_to_dir,
    encode_state,
    encode_visual_state,
    random_food,
)


class SnakeEnvironment:
    """
    Headless Snake environment for RL training.

    Observations:
      vector → np.ndarray shape (11,),          dtype float32
      visual → np.ndarray shape (3, ROWS, COLS), dtype float32

    BFS note
    ────────
    BFS (shortest_path_length) is O(COLS × ROWS) ≈ 1200 cells per call.
    At 100K+ training steps that becomes a significant bottleneck.
    This class only calls BFS when the reward strategy declares
    needs_path_info = True (currently only PathProgressReward).
    Strategies that only need the cached value from food placement
    (EfficiencyBonusReward) set needs_path_info = False and pay zero
    per-step BFS cost.
    """

    STEPS_PER_SEG = 80   # timeout = STEPS_PER_SEG × snake length

    def __init__(
        self,
        observation_mode: str = "vector",
        reward_strategy:  RewardStrategy | None = None,
    ) -> None:
        if observation_mode not in ("vector", "visual"):
            raise ValueError("observation_mode must be 'vector' or 'visual'")

        self.observation_mode = observation_mode
        self.reward_strategy  = reward_strategy or BaselineReward()
        self._needs_bfs       = getattr(self.reward_strategy, "needs_path_info", False)

        self.snake  = Snake()
        self.food   = random_food(self.snake)
        self.score  = 0
        self._steps = 0
        self._steps_to_food = 0
        self._cached_shortest: int | None = None
        self._reset_food_stats()

    @property
    def observation_shape(self) -> tuple[int, ...]:
        if self.observation_mode == "visual":
            return (3, ROWS, COLS)
        return (11,)

    # ── gym-style interface ───────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        self.snake  = Snake()
        self.food   = random_food(self.snake)
        self.score  = 0
        self._steps = 0
        self._steps_to_food = 0
        self._reset_food_stats()
        return self._obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        """Return (next_state, reward, done)."""
        self._steps         += 1
        self._steps_to_food += 1

        prev_manhattan = self._manhattan()

        # BFS is skipped unless the active strategy explicitly needs it.
        prev_shortest  = self._bfs() if self._needs_bfs else None

        self.snake.buffer_dir(action_to_dir(self.snake.dir, action))
        new_head = self.snake.step()

        # ── collision ────────────────────────────────────────────────────────
        if self.snake.out_of_bounds(new_head) or self.snake.collides_self(new_head):
            ctx = self._ctx("collision", prev_manhattan, prev_manhattan,
                            prev_shortest, prev_shortest)
            return self._obs(), self.reward_strategy.reward(ctx), True

        # ── food ─────────────────────────────────────────────────────────────
        if new_head == self.food:
            self.snake.grow(new_head)
            self.score += 1
            ctx    = self._ctx("food", prev_manhattan, 0, prev_shortest, 0)
            reward = self.reward_strategy.reward(ctx)
            self._steps         = 0
            self._steps_to_food = 0
            self.food           = random_food(self.snake)
            self._reset_food_stats()
            return self._obs(), reward, False

        # ── normal step ──────────────────────────────────────────────────────
        self.snake.move(new_head)
        new_manhattan = self._manhattan()
        new_shortest  = self._bfs() if self._needs_bfs else None

        timeout = self._steps > self.STEPS_PER_SEG * len(self.snake.body)
        event   = "timeout" if timeout else "move"
        ctx     = self._ctx(event, prev_manhattan, new_manhattan,
                            prev_shortest, new_shortest)
        return self._obs(), self.reward_strategy.reward(ctx), timeout

    # ── helpers ───────────────────────────────────────────────────────────────

    def _obs(self) -> np.ndarray:
        if self.observation_mode == "visual":
            return encode_visual_state(self.snake, self.food)
        return encode_state(self.snake, self.food)

    def _manhattan(self) -> int:
        return abs(self.snake.head.x - self.food.x) + abs(self.snake.head.y - self.food.y)

    def _bfs(self) -> int | None:
        return shortest_path_length(self.snake, self.food)

    def _reset_food_stats(self) -> None:
        # One BFS when food is placed — always cheap enough.
        self._cached_shortest = shortest_path_length(self.snake, self.food)

    def _ctx(
        self,
        event:         str,
        prev_manhattan: int,
        new_manhattan:  int,
        prev_shortest:  int | None,
        new_shortest:   int | None,
    ) -> RewardContext:
        return RewardContext(
            event=event,
            prev_manhattan=prev_manhattan,
            new_manhattan=new_manhattan,
            prev_shortest_path=prev_shortest,
            new_shortest_path=new_shortest,
            shortest_path_to_food=self._cached_shortest,
            steps_to_food=self._steps_to_food,
        )


# ── BFS ───────────────────────────────────────────────────────────────────────

def shortest_path_length(snake: Snake, food: Vec) -> int | None:
    """BFS distance from snake head to food, avoiding walls and body."""
    start = snake.head
    if start == food:
        return 0

    blocked = {(s.x, s.y) for s in snake.body}
    blocked.discard((start.x, start.y))
    blocked.discard((food.x, food.y))

    queue: deque[tuple[Vec, int]] = deque([(start, 0)])
    seen  = {(start.x, start.y)}

    while queue:
        pos, dist = queue.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nxt = Vec(pos.x + dx, pos.y + dy)
            key = (nxt.x, nxt.y)
            if not (0 <= nxt.x < COLS and 0 <= nxt.y < ROWS):
                continue
            if key in seen or key in blocked:
                continue
            if nxt == food:
                return dist + 1
            seen.add(key)
            queue.append((nxt, dist + 1))

    return None   # food is unreachable (fully enclosed)