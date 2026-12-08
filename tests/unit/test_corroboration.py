import math

import numpy as np
import pytest

from smart_city_security.integration.corroboration import Corroboration, CorroborationConfig
from smart_city_security.integration.signal_scenario import RoadTwin

EDGES = ["A0A1", "A1A2", "B0B1", "B1B2"]


def peers(**kw):
    return Corroboration.create(CorroborationConfig(kind="peer", min_own=3, **kw), EDGES, seed=1)


def test_peer_residual_is_distance_to_median_of_other_devices():
    c = peers()
    for t in range(5):
        c.report(t, 0, "A0A1", 10.0)
        c.report(t, 1, "A0A1", 30.0)
        c.report(t, 2, "A0A1", 32.0)
        c.report(t, 3, "A0A1", 34.0)
    out = c.residuals(4, [(0, "A0A1"), (2, "A0A1")], np.ones(4, dtype=bool))
    assert out[0] == pytest.approx(22.0)
    assert out[2] == pytest.approx(2.0)


def test_suspended_devices_do_not_vote_and_too_few_peers_give_nan():
    c = peers()
    for t in range(5):
        c.report(t, 0, "A0A1", 10.0)
        c.report(t, 1, "A0A1", 30.0)
        c.report(t, 2, "A0A1", 32.0)
    trusted = np.array([True, True, False, True])
    assert math.isnan(c.residuals(4, [(0, "A0A1")], trusted)[0])


def test_own_reports_only_on_the_current_road_and_recent():
    c = peers(own_s=3)
    for t in range(6):
        c.report(t, 1, "A1A2", 30.0)
        c.report(t, 2, "A1A2", 30.0)
    c.report(0, 0, "A0A1", 99.0)
    for t in range(3, 6):
        c.report(t, 0, "A1A2", 20.0)
    assert c.residuals(5, [(0, "A1A2")], np.ones(4, dtype=bool))[0] == pytest.approx(10.0)


def test_road_reference_only_on_equipped_roads():
    config = CorroborationConfig(kind="road", min_own=1, min_road=2, road_share=0.5, road_noise_kmh=0.0,
                                 road_bias_kmh=0.0)
    c = Corroboration.create(config, EDGES, seed=1)
    assert len(c.equipped) == 2
    on, off = min(c.equipped), next(e for e in EDGES if e not in c.equipped)
    for t in range(3):
        c.sense(t, on, 40.0)
        c.sense(t, off, 40.0)
        c.report(t, 0, on, 25.0)
        c.report(t, 1, off, 25.0)
    out = c.residuals(2, [(0, on), (1, off)], np.ones(2, dtype=bool))
    assert out[0] == pytest.approx(15.0)
    assert math.isnan(out[1])


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError):
        Corroboration.create(CorroborationConfig(kind="other"), EDGES, seed=1)


def test_median_twin_resists_a_minority_of_extreme_reports():
    mean, median = RoadTwin(rule="mean"), RoadTwin(rule="median")
    for twin in (mean, median):
        for speed in (40.0, 42.0, 44.0, 0.0):
            twin.add(0, "A0A1", speed, 1.0)
    assert median.congestion(1, "A0A1") < mean.congestion(1, "A0A1")
    assert median.congestion(1, "A0A1") == pytest.approx(1.0 - 40.0 / 50.0)


def test_spot_sensor_compares_the_report_of_the_same_second():
    config = CorroborationConfig(kind="spot", road_share=1.0, spot_noise_kmh=0.0)
    c = Corroboration.create(config, EDGES, seed=1)
    c.spot(5, 0, "A0A1", 30.0)
    c.report(5, 0, "A0A1", 8.0)
    c.report(5, 1, "A0A1", 30.0)
    out = c.residuals(5, [(0, "A0A1"), (1, "A0A1")], np.ones(2, dtype=bool))
    assert out[0] == pytest.approx(22.0)
    assert math.isnan(out[1])
    c.report(6, 0, "A0A1", 8.0)
    assert math.isnan(c.residuals(6, [(0, "A0A1")], np.ones(2, dtype=bool))[0])
