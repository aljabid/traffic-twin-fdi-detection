import numpy as np
import pytest

from smart_city_security.digital_twin import TrafficDigitalTwin
from smart_city_security.integration.consistent_attack import (
    RAMP_S,
    Pass,
    falsify,
    length_error,
    passes,
    road_lengths,
    starts,
    time_ratio,
)
from smart_city_security.integration.sota_baselines import plausibility
from smart_city_security.ml_detection import FeatureBuilder
from smart_city_security.schemas import Telemetry

SECONDS = 600
ROAD_M = 300.0


@pytest.fixture(scope="module")
def stream():
    out = []
    for t in range(SECONDS):
        for d in range(3):
            metres = 10.0 * t + 100.0 * d
            out.append(Telemetry(
                device_id=f"fleet-{d:03d}", timestamp=float(t), position=metres, speed=36.0,
                intersection_id=f"road{int(metres // ROAD_M) % 4}", occupancy=0.2, signal_state="green",
                sequence_number=t + 1, message_id=f"fleet-{d:03d}-{t + 1:06d}"))
    return out


def movement_error(messages, device):
    own = [m for m in messages if m.device_id == f"fleet-{device:03d}"]
    twin, builder = TrafficDigitalTwin(8), FeatureBuilder(True)
    rows = np.vstack([builder.build(m, twin.observe(m)).values for m in own])
    return plausibility(rows)[1:, -2]


@pytest.mark.parametrize("level", ["speed", "path", "ghost"])
def test_only_the_compromised_device_lies_and_only_after_its_start(stream, level):
    lying, false = falsify(stream, {1: 100}, 0.4, level)
    for before, after, flag in zip(stream, lying, false, strict=True):
        assert flag == (before.device_id == "fleet-001" and before.timestamp >= 100)
        assert (before == after) or flag
        assert (before.message_id, before.timestamp) == (after.message_id, after.timestamp)
    late = [m.speed for m in lying if m.device_id == "fleet-001" and m.timestamp > 100 + RAMP_S]
    assert late == pytest.approx([36.0 * 0.6] * len(late))


def test_consistent_lies_pass_the_movement_check_and_plain_ones_do_not(stream):
    assert movement_error(falsify(stream, {1: 100}, 0.4, "speed")[0], 1).max() == pytest.approx(4.0)
    assert movement_error(falsify(stream, {1: 100}, 0.4, "path")[0], 1).max() < 1e-3
    assert movement_error(falsify(stream, {1: 100}, 0.4, "ghost")[0], 1).max() < 0.2


def test_zero_strength_changes_nothing(stream):
    for level in ("speed", "path", "ghost"):
        assert falsify(stream, {1: 100}, 0.0, level)[0] == stream


def test_passes_are_complete_and_ordered(stream):
    done = passes(stream)
    assert [p.left for p in done] == sorted(p.left for p in done)
    assert {round(p.metres) for p in done} == {300}
    assert {p.left - p.entered for p in done} == {30}
    assert min(p.entered for p in done if p.device == 0) == 30


def test_length_check_sees_the_path_attack_but_not_the_ghost(stream):
    lengths = road_lengths([stream])
    late = 100 + RAMP_S
    errors = {}
    for level in ("path", "ghost"):
        done = passes(falsify(stream, {1: 100}, 0.4, level)[0])
        mine = np.array([p.device == 1 and p.entered > late for p in done])
        errors[level] = length_error(done, lengths)[mine]
    assert errors["path"] == pytest.approx([120.0] * len(errors["path"]))
    assert errors["ghost"].max() < 10.0


def test_travel_time_check_sees_the_ghost(stream):
    done = passes(falsify(stream, {1: 100}, 0.4, "ghost")[0])
    ratio = time_ratio(done)
    mine = np.array([p.device == 1 and p.entered > 100 + RAMP_S for p in done])
    assert np.nanmin(ratio[mine]) == pytest.approx(np.log(50 / 30), abs=0.06)
    assert abs(np.nanmedian(ratio[~mine])) < 0.01


def test_travel_time_needs_enough_other_vehicles_and_no_own_history():
    own = [Pass(0, "r", "s", 100 * k, 100 * k + 50, 300.0) for k in range(6)]
    assert np.isnan(time_ratio(own)).all()


def test_a_turn_never_seen_gives_no_evidence():
    assert np.isnan(length_error([Pass(0, "r", "s", 0, 50, 300.0)], {})).all()


def test_larger_groups_contain_the_smaller_ones():
    assert starts(5, 10).items() <= starts(5, 40).items()
    assert len(starts(5, 40)) == 40


def test_unknown_level_and_impossible_strength_are_rejected(stream):
    with pytest.raises(ValueError):
        falsify(stream, {1: 100}, 0.4, "other")
    with pytest.raises(ValueError):
        falsify(stream, {1: 100}, 1.0, "path")
