# Import standard library packages.
from itertools import product
from typing import Any, Callable

# Import third-party packages.
import numpy as np
import pandas as pd

# Import local packages.
from src.agents.base import Agent
from src.agents.linear import LinearAgent
from src.agents.tabular import TabularAgent
from src.metrics import area_under_curve, trials_to_criterion

CUES = {"A": 0, "B": 1, "C": 2}

# Group name -> cue shown (with reward 0) in phase 1. None means no phase 1.
GROUPS = {
    "preexposed_A": "A",
    "preexposed_C": "C",
    "no_preexposure": None,
}


def one_hot(cue: int, bias: bool) -> np.ndarray:
    """One-hot cue vector with an optional constant bias feature."""
    features = np.zeros(len(CUES) + int(bias))
    features[cue] = 1.0
    if bias:
        features[-1] = 1.0
    return features


def make_cue_agent(
    kind: str, learning_rate: float, initial_value: float = 0.0, bias: bool = False
) -> tuple[Agent, Callable[[int], Any]]:
    """
    Build a value learner and the function that encodes a cue for it.

    Args:
        kind (str): "tabular" or "linear". Add "neural" here later.

        learning_rate (float): Step size.

        initial_value (float): Initial value (tabular) or weights (linear).

        bias (bool): Add a shared bias feature (linear only).

    Returns:
        The agent and a function mapping a cue index to the agent's input.
    """
    if kind == "tabular":
        return TabularAgent(len(CUES), learning_rate, initial_value), lambda cue: cue
    if kind == "linear":
        agent = LinearAgent(len(CUES) + int(bias), learning_rate, initial_value)
        return agent, lambda cue: one_hot(cue, bias)
    raise ValueError(f"Unknown agent kind: {kind}")


def run_trials(
    agent: Agent, encode, cue: int, reward: float, trials: int
) -> np.ndarray:
    """Present one cue with a fixed reward and return the TD errors."""
    features = encode(cue)
    return np.array([agent.update(features, reward) for _ in range(trials)])


def run_group(
    kind: str,
    pre_cue: str | None,
    pre_trials: int,
    test_trials: int = 200,
    learning_rate: float = 0.1,
    initial_value: float = 0.0,
    bias: bool = False,
    threshold: float = 0.9,
) -> dict:
    """
    Phase 1: pre_cue -> 0 for pre_trials. Phase 2: A -> +1 for test_trials.

    Returns:
        dict with the phase-2 prediction curve for A, trials to criterion
        (None if never reached), the area under the curve, and the summed
        absolute TD error of phase 1.
    """
    agent, encode = make_cue_agent(kind, learning_rate, initial_value, bias)

    phase_one_error = 0.0
    if pre_cue is not None:
        errors = run_trials(agent, encode, CUES[pre_cue], 0.0, pre_trials)
        phase_one_error = float(np.abs(errors).sum())

    features = encode(CUES["A"])
    curve = []
    for _ in range(test_trials):
        agent.update(features, 1.0)
        curve.append(agent.predict(features))

    return {
        "curve": np.array(curve),
        "trials_to_criterion": trials_to_criterion(curve, threshold),
        "auc": area_under_curve(curve),
        "phase_one_error": phase_one_error,
    }


def sweep(
    kinds: list[str],
    pre_trials_list: list[int],
    initial_values: list[float],
    learning_rate: float = 0.1,
    bias: bool = False,
    test_trials: int = 200,
    threshold: float = 0.9,
) -> pd.DataFrame:
    """Run every agent x initial value x pre-exposure length x group."""
    rows = []
    for kind, init, pre_trials, (group, pre_cue) in product(
        kinds, initial_values, pre_trials_list, GROUPS.items()
    ):
        result = run_group(
            kind, pre_cue, pre_trials, test_trials, learning_rate, init, bias, threshold
        )
        reached = result["trials_to_criterion"] is not None
        rows.append(
            {
                "agent": kind,
                "initial_value": init,
                "pre_trials": pre_trials,
                "group": group,
                "trials_to_criterion": (
                    result["trials_to_criterion"] if reached else np.nan
                ),
                "reached": reached,
                "auc": result["auc"],
                "phase_one_error": result["phase_one_error"],
            }
        )
    return pd.DataFrame(rows)
