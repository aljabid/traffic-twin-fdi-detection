from __future__ import annotations

import numpy as np
import pytest

from smart_city_security.digital_twin.kalman_twin import KalmanTrafficTwin
from smart_city_security.digital_twin.motion_twin import CHANNELS, MotionTwin, calibrate
from smart_city_security.integration.context_attack import (
    Context,
    campaign_scores,
    choose,
    device_targets,
    make_lane,
    options_for,
    random_targets,
    run_lanes,
    score_lane,
    size,
    twin_error,
)
from smart_city_security.integration.hardened import successors
from smart_city_security.integration.real_data_experiment import _train_features, evaluate_once
from smart_city_security.iot_sim.adversary import ATTACKS, TIME_SHIFT_MAX_S, AdversarialCampaign
from smart_city_security.schemas import Telemetry


def stream(devices: int = 12, seconds: int = 60) -> list[Telemetry]:
    draw = np.random.default_rng(0)
    out = []
    for d in range(devices):
        position, speed = 0.0, 30.0 + d
        for t in range(seconds):
            speed = float(np.clip(speed + draw.normal(0, 1), 5, 60))
            position += speed / 3.6
            out.append(Telemetry(f"v{d}", float(t), round(position, 4), round(speed, 4), f"i{(d + t // 20) % 4}",
                                 round(float(draw.uniform(0.2, 0.4)), 4), "unknown", t, f"v{d}-{t:03d}"))
    return sorted(out, key=lambda m: (m.timestamp, m.message_id))


class SlowSpeedAlarm:

    name = "slow"

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return features[:, 0] < 20.0, -features[:, 0]


MESSAGES = stream()
TRAIN = [m for m in MESSAGES if m.timestamp < 30]
TEST = [m for m in MESSAGES if m.timestamp >= 30]
NOISE = calibrate(TRAIN)


def test_rows_start_with_the_features_of_the_paper() -> None:
    context = Context(NOISE)
    rows = np.vstack([context.commit(m) for m in TRAIN])
    np.testing.assert_array_equal(rows[:, :9], _train_features(TRAIN, twin_window=8, include_divergence=True))
    twin = KalmanTrafficTwin()
    states = [twin.observe(m) for m in TRAIN]
    np.testing.assert_array_equal(rows[:, 9], [s.speed_divergence for s in states])


def test_probe_is_what_the_detector_will_see() -> None:
    for steps in (1, 4):
        context = Context(NOISE, steps)
        for m in TRAIN[:200]:
            probe = context.probe(m)
            np.testing.assert_array_equal(probe, context.commit(m))


def test_a_window_holds_the_last_rows_and_marks_missing_ones() -> None:
    single, window = Context(NOISE), Context(NOISE, 3)
    rows: dict[str, list[np.ndarray]] = {}
    for m in TRAIN:
        rows.setdefault(m.device_id, []).append(single.commit(m))
        view = window.commit(m).reshape(3, -1)
        seen = rows[m.device_id][-3:]
        np.testing.assert_allclose(view[3 - len(seen):], np.vstack(seen), rtol=1e-6)
        assert np.isnan(view[: 3 - len(seen)]).all()


def test_the_informed_attacker_is_never_flagged_when_it_can_avoid_it() -> None:
    detector = SlowSpeedAlarm()
    lane = make_lane("congestion_spoof", TRAIN, TEST, seed=1, noise=NOISE)
    run_lanes([lane], TEST, detector)
    genuine = {m.message_id: m for m in TEST}
    for m in lane.messages:
        if m.message_id in lane.used and genuine[m.message_id].speed >= 20.0:
            assert m.speed >= 20.0
            stronger = genuine[m.message_id].speed - 22.0 * 0.6
            assert m.speed <= max(20.0 + 22.0 * 0.1 + 1e-6, stronger + 1e-6)
    result = score_lane(lane, detector, TRAIN, TEST)
    assert result["undetected_strength"] <= result["mean_strength"] + 1e-12


def test_lanes_run_together_give_the_same_result_as_alone() -> None:
    detector = SlowSpeedAlarm()

    def lanes() -> list:
        return [make_lane("congestion_spoof", TRAIN, TEST, seed=1, noise=NOISE),
                make_lane("clear_road_spoof", TRAIN, TEST, seed=1, noise=NOISE, placement="scattered", joint=True)]

    together, alone = lanes(), lanes()
    run_lanes(together, TEST, detector)
    for lane in alone:
        run_lanes([lane], TEST, detector)
    for a, b in zip(together, alone, strict=True):
        np.testing.assert_array_equal(np.vstack(a.views), np.vstack(b.views))


def test_it_attacks_the_messages_of_the_paper() -> None:
    chosen = AdversarialCampaign(3).run(TEST, attack=ATTACKS["replay_stale"], mode="replace")
    expected = {i for i, label in chosen.labels.items() if label.label == "attack"}
    assert set(random_targets(ATTACKS["replay_stale"], TEST, 3)) == expected


@pytest.mark.parametrize("mode", ["static", "gradient", "grid"])
def test_the_attackers_of_the_paper_are_reproduced(mode: str) -> None:
    class Wide(SlowSpeedAlarm):
        pass

    ours = campaign_scores("congestion_spoof", TRAIN, TEST, seed=2, mode=mode, detector=Wide(), noise=NOISE)
    theirs = evaluate_once(TRAIN, TEST, model="slow", include_divergence=True, contamination=0.05,
                           attack_name="congestion_spoof", strength=0.6, adaptive=mode != "static", seed=2,
                           fitted=(SlowSpeedAlarm(), 0.05), attack_mode="replace",
                           attacker_search="grid" if mode == "grid" else "gradient")
    assert ours["f1"] == theirs["f1"]


@pytest.mark.parametrize("goal", ["congestion_spoof", "clear_road_spoof"])
def test_the_joint_attacker_stays_kinematically_consistent(goal: str) -> None:
    lane = make_lane(goal, TRAIN, TEST, seed=1, noise=NOISE, placement="scattered", joint=True)
    run_lanes([lane], TEST, SlowSpeedAlarm())
    genuine = {m.message_id: m for m in TEST}
    last: dict[str, Telemetry] = {}
    speeds = []
    for m in lane.messages:
        if m.message_id not in lane.used:
            continue
        assert abs(m.timestamp - genuine[m.message_id].timestamp) <= TIME_SHIFT_MAX_S + 1e-6
        before = last.get(m.device_id)
        if before is not None:
            step = m.timestamp - before.timestamp
            assert step > 0
            assert m.position - before.position == pytest.approx(m.speed / 3.6 * step, abs=0.02)
        speeds.append(m.speed - genuine[m.message_id].speed)
        last[m.device_id] = m
    assert np.mean(speeds) < -1 if goal == "congestion_spoof" else np.mean(speeds) > 1


def test_a_focused_attack_has_a_larger_share_at_its_first_intersection() -> None:
    def share(focused: bool) -> float:
        targets = device_targets(TEST, 5, focused=focused, ratio=0.3)
        places = {m.intersection_id for m in TEST}
        return max(np.mean([m.message_id in targets for m in TEST if m.intersection_id == p]) for p in places)

    assert len(device_targets(TEST, 5, focused=False)) >= 0.15 * len(TEST)
    assert share(True) > 0.3


def test_choose_prefers_strength_then_low_suspicion() -> None:
    options = options_for("bias", 0.6)
    assert size(options[0]) == 0 and size(options[-1]) == pytest.approx(0.6 * 2**0.5)
    few = [(0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.0, 0.3, 0.0), (0.6, 0.0, 0.0)]
    flags = np.array([False, False, False, True])
    assert choose(few, flags, np.array([0.0, 0.4, 0.2, 0.9])) == (0.0, 0.3, 0.0)
    assert choose(few, np.array([True] * 4), np.array([0.5, 0.4, 0.2, 0.9])) == (0.0, 0.3, 0.0)


def test_twin_error_counts_what_gets_through() -> None:
    lane = make_lane("congestion_spoof", TRAIN, TEST, seed=1, noise=NOISE)
    run_lanes([lane], TEST, SlowSpeedAlarm())
    nothing = np.zeros(len(lane.messages), dtype=bool)
    ordered = sorted(TEST, key=lambda m: (m.timestamp, m.message_id))
    assert twin_error(TRAIN, TEST, ordered, nothing) == (0.0, 0.0)
    assert twin_error(TRAIN, TEST, lane.messages, nothing)[0] > 0.1


def test_calibrated_innovations_have_the_intended_scale() -> None:
    twin, values = MotionTwin(NOISE), []
    for m in TRAIN:
        values.append(twin.innovations(m))
        twin.observe(m)
    later = np.asarray(values)[200:]
    assert later.shape[1] == len(CHANNELS)
    assert (np.mean(later <= 1.28, axis=0) >= 0.7).all()


def test_successors_are_genuine_messages_right_after_a_lie() -> None:
    ms = [MESSAGES[0], *[m for m in MESSAGES if m.device_id == "v1"][:4]]
    assert list(successors(ms, [False, True, True, False, False])) == [False, False, False, True, False]


def test_probing_all_versions_at_once_gives_the_same_rows() -> None:
    attack = ATTACKS["congestion_spoof"]
    for steps, innovations in ((1, False), (1, True), (4, False)):
        context = Context(NOISE, steps, innovations=innovations)
        for m in TRAIN[:60]:
            versions = [attack.apply(m, s, o, message_id=m.message_id) for s, o, _ in options_for("bias", 0.6)]
            versions += [ATTACKS["time_shift"].apply(m, 0.5, 0.0, message_id=m.message_id)]
            np.testing.assert_array_equal(context.probe_all(versions), np.vstack([context.probe(v) for v in versions]))
            context.commit(m)
