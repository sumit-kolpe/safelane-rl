"""The published agents still drive as well as reported."""

import pytest

from safelane import config as C
from safelane.evaluate import evaluate


@pytest.mark.parametrize("seed", range(3))
def test_saved_safety_agent_beats_the_rule_based_driver(seed):
    agent = evaluate(f"safety_{seed}", 300, C.VALIDATION_SEED, fast=True)
    rules = evaluate("rule_based", 300, C.VALIDATION_SEED, fast=True)
    assert agent.success.mean() > 0.85 and agent.crash.mean() < 0.08
    assert agent.success.mean() > rules.success.mean() + 0.1


def test_agent_drives_in_the_official_simulator():
    d = evaluate("safety_0", 3, C.VALIDATION_SEED)
    assert len(d) == 3 and d.seconds.max() == C.DURATION
