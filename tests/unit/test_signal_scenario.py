import numpy as np
import pytest

from smart_city_security.integration.response_experiment import (
    EvidenceModel,
    Setting,
    evaluate,
    evasion_limit,
    evasion_tag,
    exact,
)
from smart_city_security.integration.response_policy import Policy
from smart_city_security.integration.signal_scenario import (
    GREEN_TOTAL_S,
    MIN_GREEN_S,
    PRIOR_CONGESTION,
    TWIN_MEMORY_S,
    RoadTwin,
    SignalConfig,
    _direction,
    compromised_devices,
    green_split,
    trip_delay,
)


@pytest.mark.parametrize(("edge", "direction"), [
    ("A0A1", "ns"), ("C3C2", "ns"), ("A0B0", "ew"), ("bottom0A0", "ns"), ("D3top3", "ns"), ("left1A1", "ew"),
    ("D2right2", "ew")])
def test_direction_of_a_road(edge, direction):
    assert _direction(edge) == direction


def test_green_time_follows_congestion_within_limits():
    assert green_split(0.5, 0.5) == GREEN_TOTAL_S // 2
    assert green_split(0.8, 0.4) == 56
    assert green_split(1.0, 0.05) == GREEN_TOTAL_S - MIN_GREEN_S
    assert green_split(0.05, 1.0) == MIN_GREEN_S


def test_road_twin_weighs_forgets_and_has_a_prior():
    twin = RoadTwin()
    assert twin.congestion(0, "a") == PRIOR_CONGESTION
    twin.add(0, "a", 50.0, 1.0)
    twin.add(0, "a", 20.0, 0.5)
    assert twin.congestion(0, "a") == pytest.approx(1 - 40 / 50)
    twin.add(1, "a", 10.0, 1.0)
    assert twin.congestion(TWIN_MEMORY_S + 1, "a") == pytest.approx(0.8)
    assert twin.congestion(TWIN_MEMORY_S + 2, "a") == PRIOR_CONGESTION


def test_larger_attacks_contain_the_smaller_ones():
    few = set(compromised_devices(SignalConfig(compromised=10)))
    many = set(compromised_devices(SignalConfig(compromised=40)))
    assert len(few) == 10
    assert few < many
    assert compromised_devices(SignalConfig()) == ()


def test_delay_counts_waiting_vehicles_and_ignores_the_fleet(tmp_path):
    path = tmp_path / "tripinfo.xml"
    path.write_text("""<tripinfos>
      <tripinfo id="early" depart="90" departDelay="0" timeLoss="999" arrival="200"/>
      <tripinfo id="late_entry" depart="120" departDelay="30" timeLoss="999" arrival="200"/>
      <tripinfo id="arrived" depart="150" departDelay="10" timeLoss="20" arrival="300"/>
      <tripinfo id="still_driving" depart="200" departDelay="0" timeLoss="40" arrival="-1"/>
      <tripinfo id="never_entered" depart="-1" departDelay="350" timeLoss="0" arrival="-1"/>
      <tripinfo id="fleet001" depart="200" departDelay="0" timeLoss="999" arrival="-1"/>
    </tripinfos>""", encoding="utf-8")
    assert trip_delay(path, 100, 500) == ([30.0, 40.0, 350.0], 2)


def test_runs_evaluated_together_match_runs_evaluated_alone():
    rng = np.random.default_rng(3)
    model = EvidenceModel((0.5, 0.9), (-1.0, 0.5, 2.0))
    setting = Setting(Policy("cusum", "temporary", limit=4.0))
    runs = [{"scores": rng.random((300, 6)), "attacked": rng.random((300, 6)) < 0.2} for _ in range(3)]
    masks = [np.repeat(rng.random((1, 6)) < 0.5, 300, axis=0) for _ in runs]
    rows, states = evaluate(setting, model, runs, masks)
    for k in range(3):
        alone_rows, alone_states = evaluate(setting, model, [runs[k]], [masks[k]])
        assert np.array_equal(states[k], alone_states[0])
        assert rows[k] == alone_rows[0]


def test_attacker_aims_below_the_limit_that_matters():
    model = EvidenceModel((0.5, 0.9), (-1.0, 0.5, 2.0))
    assert evasion_limit(Setting(Policy("cusum", "permanent")), model) == 0.5
    assert evasion_limit(Setting(Policy("count", "permanent"), 0.9977), model) == 0.9977
    assert evasion_tag(0.9977) != evasion_tag(0.5)


def test_ties_do_not_depend_on_the_stored_precision():
    score = np.array([0.9954, 0.99775])
    assert np.array_equal(exact(score.astype(np.float32)), exact(score))
    assert (exact(score.astype(np.float32)) >= score).all()
