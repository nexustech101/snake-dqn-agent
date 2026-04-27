"""
Snake DQN experiment CLI.

Examples:
  python train.py train --agent dqn-linear --reward baseline --model models/linear_baseline.pth
  python train.py train --agent dqn-cnn --reward efficiency-bonus --model models/cnn_efficiency.pth
  python train.py linear
  python train.py vision-train
  python train.py watch --model models/cnn_efficiency.pth
"""

from __future__ import annotations

import registers.cli as cli

from agents import get_agent_spec
from snake import watch_ai
from trainer import TrainingConfig, run_training


DEFAULT_CHECKPOINT = "snake_dqn.pth"
DEFAULT_CNN_CHECKPOINT = "snake_cnn_dqn.pth"


def _resolve_model(agent: str, model: str) -> str:
    if model:
        return model
    return get_agent_spec(agent).default_checkpoint


def _train_with_options(
    episodes: int,
    agent: str,
    reward: str,
    model: str,
    resume: bool,
    headless: bool,
    speed: int,
    step_cost: float,
    efficiency_weight: float,
    progress_weight: float,
) -> str:
    return run_training(
        TrainingConfig(
            episodes=episodes,
            agent_name=agent,
            reward_name=reward,
            model_path=_resolve_model(agent, model),
            resume=resume,
            render=not headless,
            render_speed=speed,
            step_cost=step_cost,
            efficiency_weight=efficiency_weight,
            progress_weight=progress_weight,
        )
    )


@cli.register(description="Train a selected DQN agent with a selected reward strategy")
@cli.argument("episodes", type=int,   default=500,        help="Number of training episodes")
@cli.argument("agent",    type=str,   default="dqn-linear", help="Agent: dqn-linear or dqn-cnn")
@cli.argument("reward",   type=str,   default="step-cost", help="Reward: baseline, step-cost, efficiency-bonus, path-progress")
@cli.argument("model",    type=str,   default="",         help="Checkpoint file path")
@cli.argument("resume",   type=bool,  default=False,      help="Continue from an existing checkpoint")
@cli.argument("headless", type=bool,  default=False,      help="Disable live pygame training window")
@cli.argument("vision",   type=bool,  default=False,      help="Compatibility flag: same as --agent dqn-cnn")
@cli.argument("speed",    type=int,   default=30,         help="Training render steps per second")
@cli.argument("step_cost", type=float, default=0.005,      help="Per-step cost for step-cost reward")
@cli.argument("efficiency_weight", type=float, default=2.0, help="Food bonus weight for efficiency-bonus reward")
@cli.argument("progress_weight", type=float, default=0.1, help="Shortest-path progress weight for path-progress reward")
@cli.option("--train")
@cli.option("-t")
def train(
    episodes: int = 500,
    agent: str = "dqn-linear",
    reward: str = "step-cost",
    model: str = "",
    resume: bool = False,
    headless: bool = False,
    vision: bool = False,
    speed: int = 30,
    step_cost: float = 0.005,
    efficiency_weight: float = 2.0,
    progress_weight: float = 0.1,
) -> str:
    if vision:
        agent = "dqn-cnn"
    return _train_with_options(
        episodes=episodes,
        agent=agent,
        reward=reward,
        model=model,
        resume=resume,
        headless=headless,
        speed=speed,
        step_cost=step_cost,
        efficiency_weight=efficiency_weight,
        progress_weight=progress_weight,
    )


@cli.register(description="Train the vector/linear DQN baseline")
@cli.argument("episodes", type=int,   default=500,        help="Number of training episodes")
@cli.argument("reward",   type=str,   default="step-cost", help="Reward strategy")
@cli.argument("model",    type=str,   default=DEFAULT_CHECKPOINT, help="Checkpoint file path")
@cli.argument("resume",   type=bool,  default=False,      help="Continue from an existing checkpoint")
@cli.argument("headless", type=bool,  default=False,      help="Disable live pygame training window")
@cli.argument("speed",    type=int,   default=30,         help="Training render steps per second")
@cli.argument("step_cost", type=float, default=0.005,      help="Per-step cost for step-cost reward")
@cli.argument("efficiency_weight", type=float, default=2.0, help="Food bonus weight for efficiency-bonus reward")
@cli.argument("progress_weight", type=float, default=0.1, help="Shortest-path progress weight for path-progress reward")
@cli.option("--linear")
def train_linear(
    episodes: int = 500,
    reward: str = "step-cost",
    model: str = DEFAULT_CHECKPOINT,
    resume: bool = False,
    headless: bool = False,
    speed: int = 30,
    step_cost: float = 0.005,
    efficiency_weight: float = 2.0,
    progress_weight: float = 0.1,
) -> str:
    return _train_with_options(
        episodes=episodes,
        agent="dqn-linear",
        reward=reward,
        model=model,
        resume=resume,
        headless=headless,
        speed=speed,
        step_cost=step_cost,
        efficiency_weight=efficiency_weight,
        progress_weight=progress_weight,
    )


@cli.register(description="Train the CNN DQN from visual grid channels")
@cli.argument("episodes", type=int,   default=500,        help="Number of training episodes")
@cli.argument("reward",   type=str,   default="step-cost", help="Reward strategy")
@cli.argument("model",    type=str,   default=DEFAULT_CNN_CHECKPOINT, help="Checkpoint file path")
@cli.argument("resume",   type=bool,  default=False,      help="Continue from an existing checkpoint")
@cli.argument("headless", type=bool,  default=False,      help="Disable live pygame training window")
@cli.argument("speed",    type=int,   default=30,         help="Training render steps per second")
@cli.argument("step_cost", type=float, default=0.005,      help="Per-step cost for step-cost reward")
@cli.argument("efficiency_weight", type=float, default=2.0, help="Food bonus weight for efficiency-bonus reward")
@cli.argument("progress_weight", type=float, default=0.1, help="Shortest-path progress weight for path-progress reward")
@cli.option("--vision-train")
def train_vision(
    episodes: int = 500,
    reward: str = "step-cost",
    model: str = DEFAULT_CNN_CHECKPOINT,
    resume: bool = False,
    headless: bool = False,
    speed: int = 30,
    step_cost: float = 0.005,
    efficiency_weight: float = 2.0,
    progress_weight: float = 0.1,
) -> str:
    return _train_with_options(
        episodes=episodes,
        agent="dqn-cnn",
        reward=reward,
        model=model,
        resume=resume,
        headless=headless,
        speed=speed,
        step_cost=step_cost,
        efficiency_weight=efficiency_weight,
        progress_weight=progress_weight,
    )


@cli.register(description="Watch the trained agent play Snake")
@cli.argument("model", type=str, default=DEFAULT_CHECKPOINT, help="Checkpoint file path")
@cli.argument("speed", type=int, default=12,                 help="Steps per second (press = / - to adjust live)")
@cli.option("--watch")
@cli.option("-w")
def watch(model: str = DEFAULT_CHECKPOINT, speed: int = 12) -> None:
    watch_ai(model_path=model, speed=speed)


def main() -> None:
    cli.run(
        shell_title="Snake DQN Experiments",
        shell_description="Train, compare, and watch Snake DQN agents.",
        shell_banner=True,
        shell_usage=True,
    )


if __name__ == "__main__":
    main()