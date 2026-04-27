"""
Reward strategy registry for Snake training experiments.

Recommendation for final project
──────────────────────────────────
Use StepCostReward(step_cost=0.005).

It builds on the Manhattan shaping from BaselineReward (±0.1 gradient
signal toward food) and adds a small per-step cost (-0.005) that discourages
loitering — the snake is always slightly motivated to reach food quickly.

EfficiencyBonusReward is kept as an experimental option but is not recommended
for the default training run. The bonus rewards how close the actual path taken
was to the BFS-optimal path, which sounds good in theory but in practice it
can bias the agent toward short routes at the expense of long-term board
positioning (a snake that takes an optimal 5-step path may box itself into a
corner on step 6). The Manhattan shaping in baseline already provides
sufficient directional signal for the MLP network.

PathProgressReward uses BFS on every step and is the most expensive strategy.
Its advantage over Manhattan shaping is that it correctly handles cases where
the Manhattan-closer cell is actually further away via navigable paths (e.g.
when the snake's body blocks a direct route). It is worth experimenting with
on the CNN agent, which sees the full board and can benefit from path-aware
training signal. Keep needs_path_info=True so env.py skips BFS for other
strategies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class RewardContext:
    event:              str
    prev_manhattan:     int
    new_manhattan:      int
    prev_shortest_path: int | None
    new_shortest_path:  int | None
    shortest_path_to_food: int | None   # BFS at the moment food was placed
    steps_to_food:      int


@runtime_checkable
class RewardStrategy(Protocol):
    name:            str
    needs_path_info: bool   # if False, env skips the per-step BFS call

    def reward(self, ctx: RewardContext) -> float: ...
    def config(self) -> dict[str, float | str]: ...


# ── concrete strategies ───────────────────────────────────────────────────────

class BaselineReward:
    """
    ±0.1 Manhattan shaping + ±10 for food/collision.
    Free (no BFS). Good general-purpose baseline.
    """
    name            = "baseline"
    needs_path_info = False

    def reward(self, ctx: RewardContext) -> float:
        if ctx.event in ("collision", "timeout"):
            return -10.0
        if ctx.event == "food":
            return 10.0
        # step: reward getting closer, penalise moving away
        return 0.1 if ctx.new_manhattan < ctx.prev_manhattan else -0.1

    def config(self) -> dict[str, float | str]:
        return {"name": self.name}


class StepCostReward:
    """
    BaselineReward minus a small per-step cost.
    Recommended for the final project: step_cost=0.005.
    Discourages loitering without over-penalising exploration.
    No BFS required.
    """
    name            = "step-cost"
    needs_path_info = False

    def __init__(self, step_cost: float = 0.005) -> None:
        self.step_cost = step_cost
        self._base     = BaselineReward()

    def reward(self, ctx: RewardContext) -> float:
        return self._base.reward(ctx) - self.step_cost

    def config(self) -> dict[str, float | str]:
        return {"name": self.name, "step_cost": self.step_cost}


class EfficiencyBonusReward:
    """
    Adds a bonus at food-eating time proportional to how close the actual
    path taken was to the BFS-optimal path.  Uses the shortest-path length
    cached when the food was placed (one BFS per food item, not per step),
    so it does NOT require the per-step BFS flag.

    Experimental — see module docstring for trade-offs.
    """
    name            = "efficiency-bonus"
    needs_path_info = False   # uses cached value from food placement, not per-step BFS

    def __init__(self, efficiency_weight: float = 2.0) -> None:
        self.efficiency_weight = efficiency_weight
        self._base             = BaselineReward()

    def reward(self, ctx: RewardContext) -> float:
        base = self._base.reward(ctx)
        if (
            ctx.event == "food" and
            ctx.shortest_path_to_food is not None and
            ctx.shortest_path_to_food > 0 and
            ctx.steps_to_food > 0
        ):
            efficiency = ctx.shortest_path_to_food / ctx.steps_to_food
            base += self.efficiency_weight * min(1.0, efficiency)
        return base

    def config(self) -> dict[str, float | str]:
        return {"name": self.name, "efficiency_weight": self.efficiency_weight}


class PathProgressReward:
    """
    Per-step reward based on improvement in BFS distance to food.
    More accurate than Manhattan shaping when body cells block direct routes.
    Requires per-step BFS — only use when the extra compute is acceptable
    (slower training, but potentially better CNN policies).
    """
    name            = "path-progress"
    needs_path_info = True   # env will run BFS every step for this strategy

    def __init__(self, progress_weight: float = 0.1) -> None:
        self.progress_weight = progress_weight
        self._base           = BaselineReward()

    def reward(self, ctx: RewardContext) -> float:
        base = self._base.reward(ctx)
        if ctx.prev_shortest_path is None or ctx.new_shortest_path is None:
            return base
        if ctx.new_shortest_path < ctx.prev_shortest_path:
            return base + self.progress_weight
        if ctx.new_shortest_path > ctx.prev_shortest_path:
            return base - self.progress_weight
        return base

    def config(self) -> dict[str, float | str]:
        return {"name": self.name, "progress_weight": self.progress_weight}


# ── registry ─────────────────────────────────────────────────────────────────

REWARD_STRATEGIES: dict[str, type] = {
    "baseline":         BaselineReward,
    "step-cost":        StepCostReward,
    "efficiency-bonus": EfficiencyBonusReward,
    "path-progress":    PathProgressReward,
}


def create_reward_strategy(
    name:               str,
    step_cost:          float = 0.005,
    efficiency_weight:  float = 2.0,
    progress_weight:    float = 0.1,
) -> RewardStrategy:
    if name == "baseline":
        return BaselineReward()
    if name == "step-cost":
        return StepCostReward(step_cost=step_cost)
    if name == "efficiency-bonus":
        return EfficiencyBonusReward(efficiency_weight=efficiency_weight)
    if name == "path-progress":
        return PathProgressReward(progress_weight=progress_weight)
    valid = ", ".join(REWARD_STRATEGIES)
    raise ValueError(f"Unknown reward strategy '{name}'. Valid: {valid}")