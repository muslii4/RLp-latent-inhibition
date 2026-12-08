# Import third-party packages.
import numpy as np

# Import local packages.
from src.cue_task import GROUPS, run_group
from src.metrics import trials_to_criterion


def test_trials_to_criterion() -> None:
    """
    Verify that the number of trials required to reach a criterion is calculated correctly.

    Tests both a sequence that reaches the criterion and a sequence that
    never reaches it.

    Returns:
        None: This test raises an assertion error if the calculated number
            of trials differs from the expected result.
    """
    assert trials_to_criterion([0.1, 0.5, 0.95]) == 3
    assert trials_to_criterion([0.1, 0.2]) is None


def test_zero_init_null_result() -> None:
    """
    Verify that zero initialization produces the expected acquisition result.

    Runs the tabular agent across all experimental groups with 100
    pre-exposure trials and checks that every group requires exactly
    22 trials to reach the acquisition criterion.

    Returns:
        None: This test raises an assertion error if any group produces
            a different number of trials.
    """
    results = {
        group: run_group("tabular", pre, pre_trials=100)["trials_to_criterion"]
        for group, pre in GROUPS.items()
    }
    assert set(results.values()) == {22}  # ln(0.1) / ln(0.9), rounded up


def test_linear_matches_tabular_without_bias() -> None:
    """
    Verify that the linear agent matches the tabular agent without bias.

    Runs both agents across all experimental groups using 50 pre-exposure
    trials and an initial value of 0.5. Compares their acquisition curves
    to ensure that both implementations produce equivalent results.

    Returns:
        None: This test raises an assertion error if the acquisition curves
            differ beyond the default numerical tolerance.
    """
    for pre in GROUPS.values():
        tabular = run_group("tabular", pre, 50, initial_value=0.5)["curve"]
        linear = run_group("linear", pre, 50, initial_value=0.5)["curve"]
        np.testing.assert_allclose(tabular, linear)
