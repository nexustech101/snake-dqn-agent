"""Training orchestration for Snake DQN experiments."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agents import create_agent, get_agent_spec
from env import SnakeEnvironment
from rewards import create_reward_strategy
from snake import TrainingRenderer


LOG_EVERY  = 50    # print a progress row every N episodes


@dataclass(frozen=True)
class TrainingConfig:
    episodes:          int   = 500
    agent_name:        str   = "dqn-linear"
    reward_name:       str   = "step-cost"   # recommended default
    model_path:        str | None = None
    resume:            bool  = False
    render:            bool  = True
    render_speed:      int   = 30
    step_cost:         float = 0.005
    efficiency_weight: float = 2.0
    progress_weight:   float = 0.1


def _latest_path(checkpoint: str) -> str:
    """Return a sibling '.latest.pth' path for periodic intermediate saves."""
    p = Path(checkpoint)
    return str(p.with_name(p.stem + ".latest" + p.suffix))


def run_training(config: TrainingConfig) -> str:
    spec             = get_agent_spec(config.agent_name)
    checkpoint       = config.model_path or spec.default_checkpoint
    latest_ckpt      = _latest_path(checkpoint)
    reward_strategy  = create_reward_strategy(
        name=config.reward_name,
        step_cost=config.step_cost,
        efficiency_weight=config.efficiency_weight,
        progress_weight=config.progress_weight,
    )
    env    = SnakeEnvironment(
        observation_mode=spec.observation_mode,
        reward_strategy=reward_strategy,
    )
    agent    = create_agent(spec.name, input_shape=env.observation_shape)
    renderer = TrainingRenderer(speed=config.render_speed) if config.render else None

    _ensure_parent_dir(checkpoint)
    _ensure_parent_dir(latest_ckpt)

    if config.resume:
        try:
            agent.load(checkpoint)
        except FileNotFoundError:
            try:
                agent.load(latest_ckpt)
                print(f"Best checkpoint not found; resumed from '{latest_ckpt}'.")
            except FileNotFoundError:
                print("No checkpoint found, starting fresh.")

    recent_scores: deque[int] = deque(maxlen=100)
    best_score = 0        # best single-episode score seen so far
    total_steps = 0
    t0 = time.time()

    print(f"\nDevice  : {agent.device}")
    print(f"Agent   : {spec.name}")
    print(f"Reward  : {reward_strategy.config()}")
    print(f"BFS/step: {getattr(reward_strategy, 'needs_path_info', False)}")
    print(f"Obs     : {spec.observation_mode} {env.observation_shape}")
    print(f"Run     : {config.episodes} episodes")
    print(f"Best →  : '{checkpoint}'")
    print(f"Latest →: '{latest_ckpt}'")
    if renderer:
        print(f"Visual  : pygame at {config.render_speed} steps/s")
        print("Controls: space pause | = faster | - slower | esc hide\n")
    else:
        print()
    print(f"{'Ep':>7}  {'Score':>6}  {'Avg100':>8}  {'Best':>6}  "
          f"{'ε':>7}  {'Steps':>10}  {'Elapsed':>9}")
    print("─" * 66)

    try:
        for ep in range(1, config.episodes + 1):
            state  = env.reset()
            avg    = float(np.mean(recent_scores)) if recent_scores else 0.0

            if renderer and not renderer.render(env, ep, best_score, avg, agent.epsilon):
                renderer = None

            while True:
                action                   = agent.act(state)
                next_state, reward, done = env.step(action)
                agent.remember(state, action, reward, next_state, done)
                agent.learn()
                state        = next_state
                total_steps += 1

                if renderer and not renderer.render(env, ep, best_score, avg, agent.epsilon):
                    renderer = None
                if done:
                    break

            episode_score = env.score
            recent_scores.append(episode_score)
            avg = float(np.mean(recent_scores))

            # ── save on new best single-episode score ─────────────────────
            if episode_score > best_score:
                best_score = episode_score
                agent.save(checkpoint)
                print(f"  ✔️ new best score {best_score}  — saved to '{checkpoint}'")

            if ep % LOG_EVERY == 0:
                elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - t0))
                print(f"{ep:>7}  {episode_score:>6}  {avg:>8.2f}  {best_score:>6}  "
                      f"{agent.epsilon:>7.4f}  {total_steps:>10,}  {elapsed:>9}")

    except KeyboardInterrupt:
        print("\nInterrupted — saving latest weights...")
    finally:
        # Always write the current (latest) weights so training can be resumed,
        # without touching the best-score checkpoint.
        agent.save(latest_ckpt)
        if renderer:
            renderer.close()

    elapsed_secs = time.time() - t0
    elapsed      = time.strftime("%H:%M:%S", time.gmtime(elapsed_secs))
    final_avg    = float(np.mean(recent_scores)) if recent_scores else 0.0

    summary = {
        "agent":           spec.name,
        "observation_mode": spec.observation_mode,
        "reward":          reward_strategy.config(),
        "model_path":      checkpoint,
        "latest_path":     latest_ckpt,
        "episodes":        config.episodes,
        "final_avg_100":   round(final_avg, 3),
        "best_score":      best_score,
        "total_steps":     total_steps,
        "elapsed_seconds": round(elapsed_secs, 3),
        "elapsed":         elapsed,
    }
    summary_path = _write_summary(checkpoint, summary)

    return (
        f"Done in {elapsed} | "
        f"final avg(100): {final_avg:.2f} | "
        f"best score: {best_score} | "
        f"best model → '{checkpoint}' | "
        f"summary → '{summary_path}'"
    )


def _write_summary(model_path: str, summary: dict) -> str:
    path = f"{model_path}.summary.json"
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    return path


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)