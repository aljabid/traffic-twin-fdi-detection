from types import SimpleNamespace

import numpy as np
import pytest

from smart_city_security.integration.fleet_scenario import add_measurement_error, to_telemetry
from smart_city_security.integration.response_experiment import (
    EvidenceModel,
    Setting,
    after_gap,
    describe_error,
    fit_evidence,
    honest_loss,
    twin_error,
)
from smart_city_security.integration.response_policy import Policy
from smart_city_security.integration.response_scores import (
    STRENGTH,
    Compromise,
    as_matrix,
    build_run,
    disturb,
    graded_strength,
    score,
    starts_for,
)

SECONDS, DEVICES = 120, 4


@pytest.fixture(scope="module")
def data():
    time = np.repeat(np.arange(SECONDS), DEVICES)
    device = np.tile(np.arange(DEVICES), SECONDS)
    speed = 30.0 + 5.0 * np.sin(time / 9.0 + device)
    record = {
        "time": time, "device": device, "speed": speed,
        "distance": np.cumsum(speed.reshape(SECONDS, DEVICES) / 3.6, axis=0).ravel(),
        "edge": (time // 40 + device) % 3, "edges": np.array(["a", "b", "c"]),
        "occupancy": np.full(len(time), 0.2), "signal": np.ones(len(time)),
    }
    add_measurement_error(record, 3)
    return record


@pytest.fixture(scope="module")
def stream(data):
    return to_telemetry(data)


class SpeedDetector:
    def predict(self, rows):
        scores = np.clip((40.0 - rows[:, 0]) / 40.0, 0.0, 1.0)
        return scores > 0.5, scores


def test_reported_values_carry_error_but_follow_the_truth(data):
    error = data["reported_position"] - data["distance"]
    assert 0.1 < error.std() < 4.0
    assert 0.3 < (data["reported_speed"] - data["speed"]).std() < 2.0


def test_stream_is_in_time_order_with_increasing_sequences(stream):
    assert [m.timestamp for m in stream] == sorted(m.timestamp for m in stream)
    assert [m.sequence_number for m in stream if m.device_id == "fleet-002"] == list(range(1, SECONDS + 1))


@pytest.mark.parametrize("attack", ["congestion_spoof", "drift_congestion", "replay_stale", "stuck_at", "position_spoof"])
def test_only_compromised_devices_change_and_only_after_the_start(stream, attack):
    run = build_run(stream, Compromise(attack, "steady", {1: 50}))
    for before, after, attacked in zip(stream, run.messages, run.attacked, strict=True):
        assert attacked == (before.device_id == "fleet-001" and before.timestamp >= 50)
        assert before.message_id == after.message_id
        if not attacked:
            assert before == after


def test_onoff_is_active_ten_seconds_per_minute(stream):
    run = build_run(stream, Compromise("congestion_spoof", "onoff", {0: 0}))
    assert run.attacked.sum() == 20


def test_graded_strengths_are_spread_up_to_the_maximum(stream):
    starts = {2: 10, 0: 10, 3: 10}
    assert graded_strength(starts) == pytest.approx({0: STRENGTH / 3, 2: 2 * STRENGTH / 3, 3: STRENGTH})
    run = build_run(stream, Compromise("congestion_spoof", "graded", starts))
    assert sorted(set(run.strength.round(3))) == [0.0, 0.2, 0.4, 0.6]


def test_evasive_attacker_stays_below_its_limit(stream):
    detector = SpeedDetector()
    steady = build_run(stream, Compromise("congestion_spoof", "steady", {1: 20}))
    evasive = build_run(stream, Compromise("congestion_spoof", "evasive", {1: 20}, 0.4), detector)
    assert (score(steady, detector)[steady.attacked] > 0.4).any()
    assert (score(evasive, detector)[evasive.attacked] < 0.4).all()
    assert 0 < evasive.strength[evasive.attacked].mean() < STRENGTH
    with pytest.raises(ValueError):
        build_run(stream, Compromise("congestion_spoof", "evasive", {1: 20}))


def test_scores_of_unchanged_rows_are_reused(stream):
    detector = SpeedDetector()
    clean = build_run(stream)
    score(clean, detector)
    run = build_run(stream, Compromise("congestion_spoof", "steady", {1: 50}))
    reused = score(run, detector, clean)
    assert np.array_equal(reused, detector.predict(run.features)[1])


def test_jamming_removes_messages_of_the_chosen_device_only(stream):
    messages, kept = disturb(stream, "jammed", {1: 20}, 0)
    assert all(stream[i] == m for i, m in zip(kept, messages, strict=True))
    lost = [m for i, m in enumerate(stream) if i not in set(kept.tolist())]
    assert {m.device_id for m in lost} == {"fleet-001"}
    assert 0.5 < len(lost) / 100 < 0.9


def test_faulty_sensor_repeats_one_speed(stream):
    messages, kept = disturb(stream, "faulty", {1: 20}, 0)
    assert len(kept) == len(stream)
    speeds = [m.speed for m in messages if m.device_id == "fleet-001"]
    assert len(set(speeds[20:])) == 1 < len(set(speeds[:20]))


def test_matrix_puts_every_message_at_its_second_and_device(stream):
    run = build_run(stream)
    matrix = as_matrix(run, np.arange(len(stream), dtype=float), DEVICES, SECONDS)
    assert matrix[5, 2] == 5 * DEVICES + 2


def test_compromised_devices_are_the_same_for_every_attack_of_a_run():
    assert starts_for(7) == starts_for(7) != starts_for(8)
    assert len(starts_for(7)) == 10


def test_evidence_rises_with_the_score_and_ignores_missing_messages():
    rng = np.random.default_rng(0)
    model = fit_evidence(rng.random(20_000), np.sqrt(rng.random(5_000)))
    assert list(model.values) == sorted(model.values)
    assert model.values[0] < 0 < model.values[-1]
    assert model(np.array([np.nan])).tolist() == [0.0]
    assert model(np.array([model.neutral_score - 1e-6]))[0] <= 0 < model(np.array([model.neutral_score]))[0]


def test_honest_loss_falls_as_the_limit_rises():
    clean = np.random.default_rng(1).random((600, 20))
    model = EvidenceModel((0.9, 0.99), (-0.1, 0.4, 3.0))
    losses = [honest_loss(Setting(Policy("cusum", "permanent", limit=limit)), model, clean) for limit in (1.0, 3.0, 50.0)]
    assert losses[0] > losses[1] > losses[2] == 0.0


def test_twin_error_compares_weighted_period_means():
    truth = np.array([[20.0, np.nan]] * 2 + [[40.0, 30.0]] * 2)
    speed = np.array([[20.0, 60.0]] * 4)
    edge = np.zeros((4, 2), dtype=int)
    equal = twin_error(speed, np.ones((4, 2)), edge, truth, period=2)
    assert equal[:, 0].tolist() == [20.0, 0.0]
    assert np.isnan(equal[:, 1]).all()
    only_first = twin_error(speed, np.array([[1.0, 0.0]] * 4), edge, truth, period=2)
    assert only_first[:, 0].tolist() == [0.0, -20.0]
    assert twin_error(speed, np.array([[1.0, 0.5]] * 4), edge, truth, period=2)[0, 0] == pytest.approx(40 / 3)


def test_damage_is_measured_against_the_same_run_without_attack():
    truth = np.full((1800, 2), 30.0)
    calm = np.full((2, 2), -6.0)
    result = describe_error(np.array([[-6.0, -10.0], [-6.0, np.nan]]), truth, calm)
    assert result["change_kmh"] == pytest.approx(4 / 3)
    assert result["shift_kmh"] == pytest.approx(-4 / 3)
    assert result["roads_with_data"] == 0.75


def test_message_after_a_gap_is_recognised():
    scores = np.array([[0.1], [np.nan], [np.nan], [0.2], [0.3]])
    assert after_gap(scores)[:, 0].tolist() == [False, False, False, True, False]


def test_unknown_schedule_is_rejected(stream):
    with pytest.raises(ValueError):
        build_run(stream, SimpleNamespace(attack="congestion_spoof", schedule="never", starts={}, evade_below=1.0))
