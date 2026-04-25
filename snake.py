"""
Minimalist Snake — pygame
Run: python snake.py          (human play)
     python train.py train    (train AI with live pygame window)
     python train.py --watch  (watch trained AI)
"""

import os
import warnings

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

import pygame
import random
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

# ── constants ────────────────────────────────────────────────────────────────

CELL        = 20
COLS        = 40
ROWS        = 30
WIDTH       = COLS * CELL
HEIGHT      = ROWS * CELL
BASE_SPEED  = 10        # ticks per second at score 0
MAX_SPEED   = 20        # cap

# colour palette
BG          = (15,  15,  15)
GRID        = (25,  25,  25)
HEAD        = (230, 230, 230)
BODY_START  = (160, 160, 160)
BODY_END    = (60,  60,  60)
FOOD_COLOR  = (210, 80,  50)
TEXT_COLOR  = (200, 200, 200)
DIM_COLOR   = (100, 100, 100)

# directions as (dx, dy)
UP    = ( 0, -1)
DOWN  = ( 0,  1)
LEFT  = (-1,  0)
RIGHT = ( 1,  0)
OPPOSITES  = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}
TURN_RIGHT = {UP: RIGHT, RIGHT: DOWN, DOWN: LEFT,  LEFT: UP}
TURN_LEFT  = {UP: LEFT,  LEFT: DOWN, DOWN: RIGHT, RIGHT: UP}


# ── core data ─────────────────────────────────────────────────────────────────

@dataclass
class Vec:
    x: int
    y: int

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Vec) and self.x == other.x and self.y == other.y

    def __hash__(self) -> int:            # needed for `in` checks on body list
        return hash((self.x, self.y))


class Snake:
    def __init__(self) -> None:
        cx, cy = COLS // 2, ROWS // 2
        self.body   = [Vec(cx, cy), Vec(cx - 1, cy), Vec(cx - 2, cy)]
        self.dir    = RIGHT
        self.queued: Optional[tuple] = None

    @property
    def head(self) -> Vec:
        return self.body[0]

    def buffer_dir(self, new_dir: tuple) -> None:
        """Accept a direction change only if it isn't a 180° reversal."""
        if new_dir != OPPOSITES.get(self.dir):
            self.queued = new_dir

    def step(self) -> Vec:
        """Commit the queued direction and return the new head position."""
        if self.queued:
            self.dir    = self.queued
            self.queued = None
        dx, dy = self.dir
        return Vec(self.head.x + dx, self.head.y + dy)

    def grow(self, new_head: Vec) -> None:
        self.body.insert(0, new_head)

    def move(self, new_head: Vec) -> None:
        self.body.insert(0, new_head)
        self.body.pop()

    def collides_self(self, pos: Vec) -> bool:
        return pos in self.body

    def out_of_bounds(self, pos: Vec) -> bool:
        return not (0 <= pos.x < COLS and 0 <= pos.y < ROWS)


def random_food(snake: Snake) -> Vec:
    occupied = {(s.x, s.y) for s in snake.body}
    choices  = [(x, y) for x in range(COLS) for y in range(ROWS)
                if (x, y) not in occupied]
    x, y = random.choice(choices)
    return Vec(x, y)


# ── RL environment ────────────────────────────────────────────────────────────

def encode_state(snake: Snake, food: Vec) -> np.ndarray:
    """
    Build the 11-dim boolean state vector consumed by DQNAgent.

    Index  Meaning
    ─────  ──────────────────────────────────────────
    0      danger straight (wall or self one step ahead)
    1      danger on the right relative turn
    2      danger on the left  relative turn
    3      heading left
    4      heading right
    5      heading up
    6      heading down
    7      food is left  of head
    8      food is right of head
    9      food is above head   (y = 0 is the top)
    10     food is below head
    """
    head = snake.head
    d    = snake.dir

    def danger(direction: tuple) -> int:
        dx, dy = direction
        nxt = Vec(head.x + dx, head.y + dy)
        return int(snake.out_of_bounds(nxt) or snake.collides_self(nxt))

    return np.array([
        danger(d),
        danger(TURN_RIGHT[d]),
        danger(TURN_LEFT[d]),
        int(d == LEFT),
        int(d == RIGHT),
        int(d == UP),
        int(d == DOWN),
        int(food.x < head.x),
        int(food.x > head.x),
        int(food.y < head.y),
        int(food.y > head.y),
    ], dtype=np.float32)


def action_to_dir(current: tuple, action: int) -> tuple:
    """Map a relative action (0=straight, 1=right, 2=left) to an absolute direction."""
    if action == 1:
        return TURN_RIGHT[current]
    if action == 2:
        return TURN_LEFT[current]
    return current   # 0 = straight


class SnakeEnv:
    """
    Headless Snake environment for RL training — no pygame required.

    Observations : encode_state() → np.ndarray shape (11,), dtype float32
    Actions      : int  0=straight  1=turn right  2=turn left
    Rewards      :
        +10    ate food
        -10    hit wall or self
        +0.1   moved closer to food (Manhattan distance)
        -0.1   moved farther from food
        -10    episode timeout (snake is stuck in a loop)
    """

    STEPS_PER_SEG = 80   # timeout = this × current snake length

    def __init__(self) -> None:
        self.snake  = Snake()
        self.food   = random_food(self.snake)
        self.score  = 0
        self._steps = 0   # steps since last food; resets on each food eaten

    # ── gym-style interface ──────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        self.snake  = Snake()
        self.food   = random_food(self.snake)
        self.score  = 0
        self._steps = 0
        return encode_state(self.snake, self.food)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        """Return (next_state, reward, done)."""
        self._steps += 1
        prev_dist = (abs(self.snake.head.x - self.food.x) +
                     abs(self.snake.head.y - self.food.y))

        # apply the chosen relative action
        self.snake.buffer_dir(action_to_dir(self.snake.dir, action))
        new_head = self.snake.step()

        # ── collision → episode ends ──
        if self.snake.out_of_bounds(new_head) or self.snake.collides_self(new_head):
            return encode_state(self.snake, self.food), -10.0, True

        # ── food ──
        if new_head == self.food:
            self.snake.grow(new_head)
            self.score  += 1
            self._steps  = 0
            self.food    = random_food(self.snake)
            return encode_state(self.snake, self.food), 10.0, False

        # ── normal move ──
        self.snake.move(new_head)
        new_dist = (abs(self.snake.head.x - self.food.x) +
                    abs(self.snake.head.y - self.food.y))
        reward   = 0.1 if new_dist < prev_dist else -0.1

        # ── loop timeout ──
        if self._steps > self.STEPS_PER_SEG * len(self.snake.body):
            return encode_state(self.snake, self.food), -10.0, True

        return encode_state(self.snake, self.food), reward, False


# ── rendering helpers ─────────────────────────────────────────────────────────

def lerp_color(c1: tuple, c2: tuple, t: float) -> tuple:
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def draw_grid(surface: pygame.Surface) -> None:
    surface.fill(BG)
    for x in range(0, WIDTH, CELL):
        pygame.draw.line(surface, GRID, (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, CELL):
        pygame.draw.line(surface, GRID, (0, y), (WIDTH, y))


def draw_cell(surface: pygame.Surface, pos: Vec,
              color: tuple, radius: int = 3) -> None:
    pad  = 2
    rect = pygame.Rect(pos.x * CELL + pad, pos.y * CELL + pad,
                       CELL - pad * 2, CELL - pad * 2)
    pygame.draw.rect(surface, color, rect, border_radius=radius)


def draw_snake(surface: pygame.Surface, snake: Snake) -> None:
    length = len(snake.body)
    for i, seg in enumerate(snake.body):
        t     = i / max(length - 1, 1)
        color = HEAD if i == 0 else lerp_color(BODY_START, BODY_END, t)
        draw_cell(surface, seg, color, radius=4 if i == 0 else 3)


def draw_food(surface: pygame.Surface, food: Vec, tick: int) -> None:
    pulse = 0.85 + 0.15 * abs((tick % 40) / 20 - 1)
    r     = int((CELL // 2 - 3) * pulse)
    cx    = food.x * CELL + CELL // 2
    cy    = food.y * CELL + CELL // 2
    pygame.draw.circle(surface, FOOD_COLOR, (cx, cy), r)
    pygame.draw.circle(surface, (255, 200, 180), (cx - 2, cy - 2),
                       max(1, r // 3))


def draw_hud(surface: pygame.Surface, font: pygame.font.Font,
             score: int, best: int, label: str = "") -> None:
    sc = font.render(f"{score}",       True, TEXT_COLOR)
    bs = font.render(f"best {best}",   True, DIM_COLOR)
    lb = font.render(label,            True, DIM_COLOR)
    surface.blit(sc, (8, 6))
    surface.blit(lb, (WIDTH // 2 - lb.get_width() // 2, 6))
    surface.blit(bs, (WIDTH - bs.get_width() - 8, 6))


def draw_overlay(surface: pygame.Surface, font: pygame.font.Font,
                 big_font: pygame.font.Font,
                 title: str, subtitle: str) -> None:
    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 160))
    surface.blit(overlay, (0, 0))
    t = big_font.render(title,    True, TEXT_COLOR)
    s = font.render(subtitle,     True, DIM_COLOR)
    surface.blit(t, t.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 18)))
    surface.blit(s, s.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 14)))


# ── human play ────────────────────────────────────────────────────────────────

# --- training visualization ---

class TrainingRenderer:
    """Small pygame renderer for live DQN training episodes."""

    def __init__(self, speed: int = 30) -> None:
        pygame.init()
        pygame.display.set_caption("snake - training")
        self.screen   = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock    = pygame.time.Clock()
        self.font     = pygame.font.SysFont("monospace", 14)
        self.big_font = pygame.font.SysFont("monospace", 28, bold=True)
        self.tick     = 0
        self.paused   = False
        self.enabled  = True
        self.speed    = 1
        self.step_ms  = 0
        self._last    = 0
        self.set_speed(speed)

    def set_speed(self, speed: int) -> None:
        self.speed   = max(1, min(120, speed))
        self.step_ms = max(1, 1000 // self.speed)

    def close(self) -> None:
        if self.enabled:
            self.enabled = False
            pygame.quit()

    def _handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.close()
                    return False
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                if event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    self.set_speed(self.speed + 5)
                if event.key == pygame.K_MINUS:
                    self.set_speed(self.speed - 5)
        return True

    def _draw_stats(self, avg100: float, epsilon: float) -> None:
        left  = self.font.render(f"eps {epsilon:.3f}", True, DIM_COLOR)
        mid   = self.font.render(f"{self.speed} steps/s", True, DIM_COLOR)
        right = self.font.render(f"avg100 {avg100:.2f}", True, DIM_COLOR)
        y = HEIGHT - 22
        self.screen.blit(left, (8, y))
        self.screen.blit(mid, (WIDTH // 2 - mid.get_width() // 2, y))
        self.screen.blit(right, (WIDTH - right.get_width() - 8, y))

    def render(
        self,
        env: SnakeEnv,
        episode: int,
        best_score: int,
        avg100: float,
        epsilon: float,
    ) -> bool:
        if not self.enabled:
            return False

        if not self._handle_events():
            return False

        while self.paused and self.enabled:
            if not self._handle_events():
                return False
            self._draw(env, episode, best_score, avg100, epsilon)
            draw_overlay(self.screen, self.font, self.big_font,
                         "paused", "space resumes - esc hides window")
            pygame.display.flip()
            self.clock.tick(15)

        now = pygame.time.get_ticks()
        wait_ms = self.step_ms - (now - self._last)
        if wait_ms > 0:
            pygame.time.wait(wait_ms)
        self._last = pygame.time.get_ticks()

        self._draw(env, episode, best_score, avg100, epsilon)
        pygame.display.flip()
        self.clock.tick(60)
        return True

    def _draw(
        self,
        env: SnakeEnv,
        episode: int,
        best_score: int,
        avg100: float,
        epsilon: float,
    ) -> None:
        self.tick += 1
        draw_grid(self.screen)
        draw_food(self.screen, env.food, self.tick)
        draw_snake(self.screen, env.snake)
        draw_hud(self.screen, self.font, env.score, best_score,
                 label=f"train ep {episode}")
        self._draw_stats(avg100, epsilon)


# --- human play ---

def main() -> None:
    pygame.init()
    pygame.display.set_caption("snake")
    screen   = pygame.display.set_mode((WIDTH, HEIGHT))
    clock    = pygame.time.Clock()
    font     = pygame.font.SysFont("monospace", 14)
    big_font = pygame.font.SysFont("monospace", 28, bold=True)

    snake = Snake()
    food  = random_food(snake)
    score = 0
    best  = 0
    tick  = 0
    state = "idle"
    _last = 0

    KEY_DIR = {
        pygame.K_UP: UP,    pygame.K_w: UP,
        pygame.K_DOWN: DOWN, pygame.K_s: DOWN,
        pygame.K_LEFT: LEFT, pygame.K_a: LEFT,
        pygame.K_RIGHT: RIGHT, pygame.K_d: RIGHT,
    }

    def restart() -> None:
        nonlocal snake, food, score, tick, state, _last
        snake = Snake()
        food  = random_food(snake)
        score = 0
        tick  = 0
        state = "running"
        _last = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()
                if state in ("idle", "dead"):
                    if event.key in (pygame.K_RETURN, pygame.K_SPACE,
                                     *KEY_DIR.keys()):
                        restart()
                        if event.key in KEY_DIR:
                            snake.buffer_dir(KEY_DIR[event.key])
                elif state == "running" and event.key in KEY_DIR:
                    snake.buffer_dir(KEY_DIR[event.key])

        if state == "running":
            speed   = min(MAX_SPEED, BASE_SPEED + score // 3)
            step_ms = 1000 // speed
            now     = pygame.time.get_ticks()
            if now - _last >= step_ms:
                _last    = now
                new_head = snake.step()
                if snake.out_of_bounds(new_head) or snake.collides_self(new_head):
                    best  = max(best, score)
                    state = "dead"
                elif new_head == food:
                    snake.grow(new_head)
                    score += 1
                    food   = random_food(snake)
                else:
                    snake.move(new_head)
            tick += 1

        draw_grid(screen)
        draw_food(screen, food, tick)
        draw_snake(screen, snake)
        draw_hud(screen, font, score, best)

        if state == "idle":
            draw_overlay(screen, font, big_font,
                         "snake", "arrows · wasd · enter to start")
        elif state == "dead":
            draw_overlay(screen, font, big_font,
                         "game over", f"score {score} · enter to restart")

        pygame.display.flip()
        clock.tick(60)


# ── AI watch mode (called from train.py) ─────────────────────────────────────

def watch_ai(model_path: str = "snake_dqn.pth", speed: int = 12) -> None:
    """Render a trained DQNAgent playing Snake."""
    from dqn_agent import DQNAgent   # local import — avoids circular import

    agent         = DQNAgent()
    agent.load(model_path)
    agent.epsilon = 0.0   # pure greedy at watch time

    pygame.init()
    pygame.display.set_caption("snake — ai")
    screen   = pygame.display.set_mode((WIDTH, HEIGHT))
    clock    = pygame.time.Clock()
    font     = pygame.font.SysFont("monospace", 14)
    big_font = pygame.font.SysFont("monospace", 28, bold=True)

    env     = SnakeEnv()
    obs     = env.reset()
    episode = 1
    best    = 0
    tick    = 0
    step_ms = 1000 // speed
    _last   = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); return
                # speed controls
                if event.key == pygame.K_EQUALS:
                    speed   = min(30, speed + 2)
                    step_ms = 1000 // speed
                if event.key == pygame.K_MINUS:
                    speed   = max(2,  speed - 2)
                    step_ms = 1000 // speed

        now = pygame.time.get_ticks()
        if now - _last >= step_ms:
            _last         = now
            action        = agent.act(obs, greedy=True)
            obs, _, done  = env.step(action)
            if done:
                best    = max(best, env.score)
                episode += 1
                obs     = env.reset()

        tick += 1
        draw_grid(screen)
        draw_food(screen, env.food, tick)
        draw_snake(screen, env.snake)
        draw_hud(screen, font, env.score, best, label=f"ep {episode}")

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
