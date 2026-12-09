# rlp

Tabular and neural reinforcement learning on a MiniGrid room task.

## Setup

```bash
uv sync
```

## Tests

```bash
uv run pytest
```

## Pre-exposure experiment

The experiment compares three conditions on the locked room:

- `no_exposure`: train directly on the locked room.
- `no_key_exposed` (A): pre-train in an unlocked room without a key.
- `key_exposed` (B): pre-train in an unlocked room with a key.

Every room starts with a **closed** door, so the agent must learn to toggle it
open. The tabular agent reuses the neural observation: agent position,
direction, carrying status, key position, and door open status.

Run with PPO (the default):

```bash
uv run python -m experiments.preexposure
```

Run with tabular Q-learning:

```bash
uv run python -m experiments.preexposure algorithm=qlearning
```

Run the small Q-learning smoke configuration:

```bash
uv run python -m experiments.preexposure --config-name=smoke
```

Override individual settings without editing the YAML file:

```bash
uv run python -m experiments.preexposure training_steps=20000 ppo.learning_rate=0.0005
```

Results are written to `results/data/<timestamp>/` and
`results/figures/<timestamp>-<algorithm>.png`.
