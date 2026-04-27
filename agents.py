"""Agent registry for Snake DQN experiments."""

from __future__ import annotations

from dataclasses import dataclass

from dqn_agent import DQNAgent


@dataclass(frozen=True)
class AgentSpec:
    name: str
    observation_mode: str
    network_type: str
    default_checkpoint: str
    description: str


AGENTS: dict[str, AgentSpec] = {
    "dqn-linear": AgentSpec(
        name="dqn-linear",
        observation_mode="vector",
        network_type="vector",
        default_checkpoint="snake_dqn.pth",
        description="DQN with 11-feature vector observations and an MLP Q-network",
    ),
    "dqn-cnn": AgentSpec(
        name="dqn-cnn",
        observation_mode="visual",
        network_type="cnn",
        default_checkpoint="snake_cnn_dqn.pth",
        description="DQN with 3-channel grid observations and a CNN Q-network",
    ),
}


def get_agent_spec(name: str) -> AgentSpec:
    try:
        return AGENTS[name]
    except KeyError as exc:
        valid = ", ".join(AGENTS)
        raise ValueError(f"Unknown agent '{name}'. Valid options: {valid}") from exc


def create_agent(name: str, input_shape: tuple[int, ...] | None = None) -> DQNAgent:
    spec = get_agent_spec(name)
    return DQNAgent(
        network_type=spec.network_type,
        input_shape=input_shape if spec.network_type == "cnn" else None,
    )


def observation_mode_for_loaded_agent(agent: DQNAgent) -> str:
    return "visual" if agent.network_type == "cnn" else "vector"
