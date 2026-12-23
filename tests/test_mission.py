import pytest

from quadnav.mission import fly
from quadnav.scenarios import SCENARIOS


@pytest.mark.parametrize("name", SCENARIOS)
def test_reaches_goal_on_estimated_state(name):
    metrics = fly(SCENARIOS[name]()).metrics
    assert metrics.success, metrics
