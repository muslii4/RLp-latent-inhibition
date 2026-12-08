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
    """
    Encode a cue index as a one-hot feature vector.

    An optional constant bias feature can be appended to the vector.

    Args:
        cue (int): Index of the cue to encode.
        bias (bool): Whether to append a constant bias feature.

    Returns:
        np.ndarray: One-hot feature vector, optionally including a bias feature.
    """
    features = np.zeros(len(CUES) + int(bias))
    features[cue] = 1.0
    if bias:
        features[-1] = 1.0
    return features


def make_cue_agent(
    kind: str, learning_rate: float, initial_value: float = 0.0, bias: bool = False
) -> tuple[Agent, Callable[[int], Any]]:
    """
    Build a value-learning agent and its cue-encoding function.

    Supports tabular and linear agents. The returned encoding function maps
    a cue index to the representation expected by the selected agent.

    Args:
        kind (str): Agent type. Supported values are "tabular" and "linear".
        learning_rate (float): Learning rate used by the agent.
        initial_value (float): Initial value for the tabular agent or initial
            weight value for the linear agent.
        bias (bool): Whether to add a shared bias feature. Only applies to
            the linear agent.

    Returns:
        tuple[Agent, Callable[[int], Any]]: The constructed agent and a
            function that maps a cue index to the agent's input representation.

    Raises:
        ValueError: If the specified agent type is not supported.
    """
    if kind == "tabular":
        return TabularAgent(len(CUES), learning_rate, initial_value), lambda cue: cue
    if kind == "linear":
        agent = LinearAgent(len(CUES) + int(bias), learning_rate, initial_value)
        return agent, lambda cue: one_hot(cue, bias)
    raise ValueError(f"Unknown agent kind: {kind}")


def run_trials(
    agent: Agent, encode: Callable[[int], Any], cue: int, reward: float, trials: int
) -> np.ndarray:
    """
    Present a cue repeatedly and collect the resulting TD errors.

    The same cue and reward are used for every trial.

    Args:
        agent (Agent): Agent used to perform the value updates.
        encode (Callable[[int], Any]): Function that converts a cue index into
            the input representation expected by the agent.
        cue (int): Index of the cue to present.
        reward (float): Reward delivered on each trial.
        trials (int): Number of trials to run.

    Returns:
        np.ndarray: Array containing the temporal-difference error from
            each trial.
    """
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
    Run the two-phase cue-learning experiment for a single group.

    In phase 1, an optional pre-exposure cue is presented without reward.
    In phase 2, cue A is repeatedly presented with a positive reward. The
    agent's predictions are recorded throughout phase 2.

    Args:
        kind (str): Agent type. Supported values are "tabular" and "linear".
        pre_cue (str | None): Cue presented without reward during phase 1.
            Use None to skip phase 1.
        pre_trials (int): Number of phase-1 trials.
        test_trials (int): Number of phase-2 trials.
        learning_rate (float): Learning rate used by the agent.
        initial_value (float): Initial value for the tabular agent or initial
            weight value for the linear agent.
        bias (bool): Whether to add a shared bias feature to the linear agent.
        threshold (float): Prediction threshold used to determine whether
            the agent has reached criterion.

    Returns:
        dict: Experiment results containing the phase-2 prediction curve,
            trials to criterion (None if the threshold is never reached),
            area under the prediction curve, and summed absolute TD error
            from phase 1.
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
    """
    Run a parameter sweep across agents, initial values, and groups.

    Evaluates every combination of agent type, initial value, pre-exposure
    length, and experimental group. Each combination is run using the
    specified learning parameters, and its summary metrics are collected
    into a DataFrame.

    Args:
        kinds (list[str]): Agent types to evaluate.
        pre_trials_list (list[int]): Pre-exposure trial counts to evaluate.
        initial_values (list[float]): Initial values or weights to evaluate.
        learning_rate (float): Learning rate used by each agent.
        bias (bool): Whether to add a shared bias feature to linear agents.
        test_trials (int): Number of phase-2 trials per experiment.
        threshold (float): Prediction threshold used to determine whether
            the agent has reached criterion.

    Returns:
        pd.DataFrame: Results for every parameter combination, including
            agent type, initial value, pre-exposure length, group,
            trials to criterion, whether criterion was reached, AUC,
            and phase-one error.
    """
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
