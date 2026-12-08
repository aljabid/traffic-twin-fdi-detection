from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from smart_city_security.digital_twin.motion_twin import calibrate
from smart_city_security.evaluation.independent_streams import (
    NGSIM,
    PNEUMA_SESSIONS,
    STREAMS,
    describe,
    load,
    recordings,
)
from smart_city_security.integration import attacker_audit
from smart_city_security.integration.attacker_audit import (
    BASE,
    DETECTORS,
    OCCUPANCY,
    PAPER,
    SEQUENCE,
    Columns,
    build,
    seed_of,
    select,
    with_checks,
)
from smart_city_security.integration.context_attack import Context
from smart_city_security.integration.hardened import HardenedForest, rehearse
from smart_city_security.integration.real_data_experiment import _train_features
from smart_city_security.iot_sim.adversary import REHEARSAL_ATTACKS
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


MESSAGES = stream()
INNER = [m for m in MESSAGES if m.timestamp < 40]
NOISE = calibrate(INNER)


def rows_of(messages: list[Telemetry], steps: int = 1) -> np.ndarray:
    context = Context(NOISE, steps)
    return np.vstack([context.commit(m) for m in messages])


def test_streams_are_different_recordings() -> None:
    assert len(STREAMS) == len(set(STREAMS)) == 26
    assert len(set(PNEUMA_SESSIONS.values())) == 10
    assert len(NGSIM) == 6
    assert {seed_of(s) for s in STREAMS} == set(range(4, 14))
    with pytest.raises(ValueError):
        load("sumo-99")


def test_recordings_are_separated_by_clock_and_site() -> None:
    def row(site: str, clock: int, frame: int) -> dict[str, str]:
        return {"location": site, "global_time": str(clock), "frame_id": str(frame)}

    parts = recordings([row("peachtree", 1000, 10), row("peachtree", 1100, 11), row("peachtree", 1100, 1),
                        row("lankershim", 1000, 10)])
    assert sorted(len(p) for p in parts.values()) == [1, 1, 2]


def test_describe_counts_only_jumps_that_speed_cannot_explain() -> None:
    assert describe(MESSAGES)["jumps"] == 0
    far = Telemetry("v0", 60.0, MESSAGES[-12].position + 5000, 30.0, "i0", 0.3, "unknown", 60, "v0-060")
    assert describe([*MESSAGES, far])["jumps"] == 1


def test_rehearsal_returns_lies_and_what_follows_them() -> None:
    lies, lie_devices, genuine, genuine_devices = rehearse(INNER, seed=4, noise=NOISE)
    assert len(lies) == len(lie_devices) and len(genuine) == len(genuine_devices)
    assert len(lies) == pytest.approx(len(REHEARSAL_ATTACKS) * 0.15 * len(INNER), rel=0.02)
    assert 0 < len(genuine) < len(lies) * 1.01


def test_hardened_forest_keeps_the_budget_on_the_training_stream() -> None:
    forest = HardenedForest(INNER, NOISE, PAPER, 4, rounds=0)
    again = HardenedForest(INNER, NOISE, PAPER, 4, rounds=0)
    rows = rows_of(INNER)
    flagged, scores = forest.predict(rows)
    np.testing.assert_array_equal(scores, again.predict(rows)[1])
    assert forest.threshold == again.threshold
    assert flagged.mean() <= 0.05


def test_a_round_of_rehearsal_changes_the_forest() -> None:
    plain = HardenedForest(INNER, NOISE, PAPER, 4, rounds=0)
    trained = HardenedForest(INNER, NOISE, PAPER, 4, rounds=1)
    rows = rows_of(INNER)
    assert not np.array_equal(plain.predict(rows)[1], trained.predict(rows)[1])


def test_blank_columns_cannot_influence_a_detector() -> None:
    detector, _, _ = build("forest_plus_no_occupancy", INNER, 4)
    rows = rows_of(INNER)
    changed = rows.copy()
    changed[:, list(OCCUPANCY)] = 0.9
    np.testing.assert_array_equal(detector.predict(rows)[1], detector.predict(changed)[1])
    with_occupancy, _, _ = build("forest_plus", INNER, 4)
    assert not np.array_equal(with_occupancy.predict(rows)[1], with_occupancy.predict(changed)[1])


@pytest.mark.parametrize(("name", "column", "used"), [("plus_kalman", 9, True), ("plus_motion", 11, True),
                                                      ("forest_plus", 9, False), ("forest_plus", 11, False)])
def test_only_the_innovation_variants_read_innovations(name: str, column: int, used: bool) -> None:
    detector, _, _ = build(name, INNER, 4)
    rows = rows_of(INNER)
    changed = rows.copy()
    changed[:, column] += 50.0
    assert np.array_equal(detector.predict(rows)[1], detector.predict(changed)[1]) is not used


def test_hybrid_plus_of_the_audit_is_the_one_of_the_paper() -> None:
    from smart_city_security.integration.avds_full import _inner_attack_features
    from smart_city_security.integration.hybrid_plus import HybridPlus, PlausibleForest
    from smart_city_security.integration.real_data_experiment import fit_detector

    benign = _train_features(INNER, twin_window=8, include_divergence=True)
    attacks = np.vstack([_inner_attack_features(INNER, a, 4, 0.6) for a in REHEARSAL_ATTACKS])
    lof, _ = fit_detector(INNER, model="lof", include_divergence=False, contamination=0.05, seed=4, calibrate=True)
    paper = HybridPlus(PlausibleForest(benign, attacks, 4), lof, benign, BASE)
    audit, _, _ = build("hybrid_plus", INNER, 4)
    rows = rows_of([m for m in MESSAGES if m.timestamp >= 40])
    for expected, got in zip(paper.predict(rows[:, list(PAPER)]), audit.predict(rows), strict=True):
        np.testing.assert_array_equal(expected, got)


def test_column_view_does_not_change_the_rows_it_reads() -> None:
    rows = rows_of(INNER[:20])
    before = rows.copy()
    assert not select(rows, PAPER, OCCUPANCY)[:, list(OCCUPANCY)].any()
    np.testing.assert_array_equal(rows, before)

    class Echo:
        name = "echo"

        def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return np.zeros(len(features), dtype=bool), features.sum(axis=1)

    np.testing.assert_allclose(Columns(Echo(), PAPER).predict(rows)[1], rows[:, :9].sum(axis=1))


def test_unknown_detector_is_rejected() -> None:
    with pytest.raises(ValueError):
        build("nothing", INNER, 4)


def test_finished_units_are_not_run_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake(stream: str, name: str, folder: Path, matched: bool = False) -> dict:
        calls.append((stream, name, matched))
        return {"seconds": 1}

    monkeypatch.setattr(attacker_audit, "run_unit", fake)
    for _ in range(2):
        attacker_audit._task((tmp_path, "sumo-1", "forest"))
    attacker_audit._task((tmp_path, "sumo-2", "forest", True))
    assert calls == [("sumo-1", "forest", False), ("sumo-2", "forest", True)]
    assert json.loads((tmp_path / "sumo-1_forest.json").read_text()) == {"seconds": 1}


def test_matched_cut_flags_the_target_share_of_benign_messages_and_keeps_the_scores() -> None:
    detector, _, _ = build("forest_plus", INNER, 4)
    benign = rows_of([m for m in MESSAGES if m.timestamp >= 40])
    moved = attacker_audit.MatchedCut(detector, benign, target_fpr=0.1)
    flags, scores = moved.predict(benign)
    assert abs(flags.mean() - 0.1) <= 0.02 + 1 / len(benign)
    assert np.array_equal(scores, detector.predict(benign)[1])
    assert np.array_equal(flags, scores > moved.threshold)


@pytest.fixture(scope="module")
def torch_ready() -> None:
    pytest.importorskip("torch")


@pytest.mark.parametrize("kind", SEQUENCE)
def test_sequence_detectors_are_repeatable_and_read_the_history(kind: str, torch_ready: None,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    from smart_city_security.ml_detection import sequence_models
    from smart_city_security.ml_detection.sequence_models import STEPS, SequenceDetector

    noise = calibrate(INNER)
    benign = with_checks(rows_of(INNER, STEPS), STEPS)
    attacks, devices, genuine, after = rehearse(INNER, seed=4, noise=noise, steps=STEPS)

    def fit() -> SequenceDetector:
        return SequenceDetector(kind, benign, [m.device_id for m in INNER], with_checks(attacks, STEPS), devices, 4,
                                after_lie=with_checks(genuine, STEPS), after_lie_devices=after, epochs=2)

    one, two = fit(), fit()
    flagged, scores = one.predict(benign)
    np.testing.assert_allclose(scores, two.predict(benign)[1], atol=1e-6)
    np.testing.assert_array_equal(flagged, scores > one.threshold)
    assert np.isfinite(scores).all() and scores.min() >= 0.0 and scores.max() <= 1.0
    np.testing.assert_allclose(one.predict(benign[200:201])[1], scores[200:201], atol=1e-5)
    other = benign.copy()
    width = benign.shape[1] // STEPS
    other[:, (STEPS - 2) * width: (STEPS - 1) * width] += 30.0
    assert not np.allclose(one.predict(other)[1][100:], scores[100:], atol=1e-4)
    assert sequence_models.STEPS == STEPS


def test_unknown_network_is_rejected(torch_ready: None) -> None:
    from smart_city_security.ml_detection.sequence_models import SequenceDetector

    with pytest.raises(ValueError):
        SequenceDetector("gru", np.zeros((1, 8)), ["a"], np.zeros((1, 8)), ["b"], 1)


def test_list_of_detectors_has_no_repeats() -> None:
    assert len(set(DETECTORS)) == len(DETECTORS) == 17
