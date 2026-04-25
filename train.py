"""
Snake DQN — train or watch.

Commands
────────
  python train.py train                              # 500 episodes with live pygame window
  python train.py train --episodes 2000              # longer run
  python train.py train --resume                     # continue from checkpoint
  python train.py train --speed 60                   # faster training visualization
  python train.py train --headless                   # train with CLI output only
  python train.py train --model best.pth             # custom checkpoint path
  python train.py --train --episodes 500 --resume    # alias form

  python train.py watch                              # watch saved checkpoint
  python train.py watch --model best.pth             # watch a specific file
  python train.py watch --speed 20                   # faster playback
  python train.py --watch --model best.pth           # alias form

  python train.py --interactive                      # open interactive shell
  python train.py help                               # show command menu
  python train.py help train                         # show train command detail
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np
import registers.cli as cli

from snake import SnakeEnv, TrainingRenderer
from dqn_agent import DQNAgent

DEFAULT_CHECKPOINT = "snake_dqn.pth"
LOG_EVERY          = 50    # print a progress line every N episodes
SAVE_EVERY         = 100   # checkpoint every N episodes


# ── core logic (pure functions, no CLI concerns) ──────────────────────────────

def _run_training(
    episodes:   int,
    checkpoint: str,
    resume:     bool,
    render:     bool = True,
    render_speed: int = 30,
) -> str:
    """Train the DQN agent and return a one-line summary string."""
    env      = SnakeEnv()
    agent    = DQNAgent()
    renderer = TrainingRenderer(speed=render_speed) if render else None

    if resume:
        try:
            agent.load(checkpoint)
        except FileNotFoundError:
            print(f"No checkpoint found at '{checkpoint}', starting fresh.")

    recent_scores: deque[int] = deque(maxlen=100)
    best_avg    = 0.0
    best_score  = 0
    total_steps = 0
    t0          = time.time()

    print(f"\nDevice  : {agent.device}")
    print(f"Timeout : {SnakeEnv.STEPS_PER_SEG} steps/seg")
    print(f"Run     : {episodes} episodes  |  checkpoint -> '{checkpoint}'\n")
    print(f"Visual  : {'pygame window' if renderer else 'off'}"
          f"{f' at {render_speed} steps/s' if renderer else ''}")
    if renderer:
        print("Controls: space pause/resume | = faster | - slower | esc hide window\n")
    print(f"{'Ep':>7}  {'Score':>6}  {'Avg100':>8}  {'Best':>6}  "
          f"{'eps':>7}  {'Steps':>10}  {'Elapsed':>9}")
    print("-" * 66)

    for ep in range(1, episodes + 1):
        state = env.reset()
        avg   = float(np.mean(recent_scores)) if recent_scores else 0.0
        if renderer and not renderer.render(env, ep, best_score, avg, agent.epsilon):
            renderer = None

        while True:
            action                   = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.learn()
            state        = next_state
            total_steps += 1
            best_score   = max(best_score, env.score)
            if renderer and not renderer.render(env, ep, best_score, avg, agent.epsilon):
                renderer = None
            if done:
                break

        recent_scores.append(env.score)
        avg = float(np.mean(recent_scores))

        if len(recent_scores) == 100 and avg > best_avg:
            best_avg = avg
            agent.save(checkpoint)
            print(f"  new best avg {best_avg:.2f} - saved to '{checkpoint}'")

        if ep % LOG_EVERY == 0:
            elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - t0))
            print(f"{ep:>7}  {env.score:>6}  {avg:>8.2f}  {best_avg:>6.2f}  "
                  f"{agent.epsilon:>7.4f}  {total_steps:>10,}  {elapsed:>9}")

        if ep % SAVE_EVERY == 0:
            agent.save(checkpoint)

    if renderer:
        renderer.close()
    agent.save(checkpoint)
    elapsed   = time.strftime("%H:%M:%S", time.gmtime(time.time() - t0))
    final_avg = float(np.mean(recent_scores))
    return (
        f"Done in {elapsed} | "
        f"final avg(100): {final_avg:.2f} | "
        f"best avg: {best_avg:.2f} | "
        f"saved -> '{checkpoint}'"
    )


def _run_watch(model_path: str, speed: int) -> None:
    """Open the pygame window and render the agent playing."""
    from snake import watch_ai
    watch_ai(model_path=model_path, speed=speed)


# ── CLI commands ──────────────────────────────────────────────────────────────

@cli.register(description="Train the DQN agent to play Snake")
@cli.argument("episodes", type=int,  default=500,                help="Number of training episodes")
@cli.argument("model",    type=str,  default=DEFAULT_CHECKPOINT,  help="Checkpoint file path")
@cli.argument("resume",   type=bool, default=False,               help="Continue from an existing checkpoint")
@cli.argument("headless", type=bool, default=False,               help="Disable live pygame training window")
@cli.argument("speed",    type=int,  default=30,                  help="Training render steps per second")
@cli.option("--train")
@cli.option("-t")
def train(
    episodes: int  = 500,
    model:    str  = DEFAULT_CHECKPOINT,
    resume:   bool = False,
    headless: bool = False,
    speed:    int  = 30,
) -> str:
    return _run_training(
        episodes=episodes,
        checkpoint=model,
        resume=resume,
        render=not headless,
        render_speed=speed,
    )


@cli.register(description="Watch the trained agent play Snake")
@cli.argument("model", type=str, default=DEFAULT_CHECKPOINT, help="Checkpoint file path")
@cli.argument("speed", type=int, default=12,                 help="Steps per second (press = / - to adjust live)")
@cli.option("--watch")
@cli.option("-w")
def watch(
    model: str = DEFAULT_CHECKPOINT,
    speed: int = 12,
) -> None:
    _run_watch(model_path=model, speed=speed)


# ── entrypoint ────────────────────────────────────────────────────────────────

def main() -> None:
    cli.run(
        shell_title="Snake DQN",
        shell_description="Train a reinforcement learning agent to play Snake.",
        shell_banner=True,
        shell_usage=True,
    )


if __name__ == "__main__":
    main()
