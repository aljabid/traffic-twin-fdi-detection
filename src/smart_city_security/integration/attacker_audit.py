from __future__ import annotations

import argparse
import itertools
import json
import pickle
import re
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from smart_city_security.digital_twin.motion_twin import calibrate
from smart_city_security.evaluation.independent_streams import STREAMS, load
from smart_city_security.evaluation.real_datasets import data_root
from smart_city_security.integration.avds_experiment import _split
from smart_city_security.integration.context_attack import (
    GOALS,
    Context,
    Lane,
    campaign_scores,
    make_lane,
    run_lanes,
    score_lane,
    scored,
    size,
    twin_error,
)
from smart_city_security.integration.hardened import HardenedForest, rehearse
from smart_city_security.integration.hybrid_detector import HybridDetector, _percentile
from smart_city_security.integration.hybrid_plus import HybridPlus, PlausibleForest
from smart_city_security.integration.real_data_experiment import fit_detector
from smart_city_security.integration.sota_baselines import (
    KalmanChiSquared,
    _ProbabilityDetector,
    plausibility,
)
from smart_city_security.integration.supervised_baseline import TARGET_FPR, SupervisedDetector
from smart_city_security.iot_sim.adversary import (
    F2MD_ATTACKS,
    NOVEL_ATTACKS,
    NOVEL_ATTACKS_2,
    REHEARSAL_ATTACKS,
)
from smart_city_security.ml_detection import AnomalyDetector
from smart_city_security.schemas import Telemetry

FAMILIES = (*REHEARSAL_ATTACKS, *NOVEL_ATTACKS, *NOVEL_ATTACKS_2, *F2MD_ATTACKS)
PAPER_MODES = ("static", "gradient", "grid")
PAPER = tuple(range(9))
BASE = 7
KALMAN = (9, 10)
MOTION = (11, 12, 13)
OCCUPANCY = (1, 8)
WINDOW_TWIN = (7, 8)
HARDENING_ROUNDS = 3
SEQUENCE = ("lstm", "transformer")
VARIANTS = tuple(f"{kind}_{change}" for kind in SEQUENCE for change in ("w32", "w128", "s4", "s16"))
WITH_INNOVATIONS = ("plus_kalman", "plus_motion", "kalman_chi2")
DETECTORS = ("forest_plus", "hybrid_plus", *SEQUENCE, "forest_plus_after", "plus_kalman", "plus_motion",
             "forest_plus_no_occupancy", "forest", "lof", "hybrid_plus_after", "hybrid_plus_no_occupancy", "hardened",
             "kalman_chi2", "gradient_boosting", "hybrid", "plausibility_knn")
FUSED = ("forest_lstm", "forest_transformer")
ABLATIONS = ("forest_plus_no_twin",)
SURROGATES = ("forest_plus", "forest")


def _finite(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    return np.where(np.isfinite(scores), scores, np.inf)


class MatchedCut:

    def __init__(self, detector: AnomalyDetector, benign_views: np.ndarray, target_fpr: float = TARGET_FPR) -> None:
        self.detector = detector
        self.name = getattr(detector, "name", "detector")
        _, scores = detector.predict(benign_views)
        self.threshold = float(np.quantile(_finite(scores), 1.0 - target_fpr))

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, scores = self.detector.predict(features)
        return _finite(scores) > self.threshold, scores


class Columns:

    def __init__(self, detector: AnomalyDetector, columns: Sequence[int], blank: Sequence[int] = ()) -> None:
        self.name, self.detector, self.columns, self.blank = detector.name, detector, list(columns), list(blank)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.detector.predict(select(features, self.columns, self.blank))


def select(features: np.ndarray, columns: Sequence[int], blank: Sequence[int] = ()) -> np.ndarray:
    out: np.ndarray = features[:, list(columns)].copy()
    out[:, list(blank)] = 0.0
    return out


def sequence_settings(name: str) -> tuple[str, int, int] | None:
    found = re.fullmatch(r"(lstm|transformer)(?:_w(\d+))?(?:_s(\d+))?", name)
    if found is None:
        return None
    from smart_city_security.ml_detection.sequence_models import STEPS, WIDTH

    return found[1], int(found[2] or WIDTH), int(found[3] or STEPS)


class PlausibleSequence:

    def __init__(self, detector: AnomalyDetector, steps: int, name: str | None = None) -> None:
        self.name, self.detector, self.steps = name or detector.name, detector, steps

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.detector.predict(with_checks(features, self.steps))


class DiverseFusion:

    def __init__(self, forest: PlausibleForest, sequence: PlausibleSequence, reference: np.ndarray, steps: int,
                 name: str, target_fpr: float = TARGET_FPR) -> None:
        self.name, self.forest, self.sequence, self.steps = name, forest, sequence, steps
        oob = np.nan_to_num(forest.model.oob_decision_function_[: len(reference), 1])
        self._ref_forest, self._ref_sequence = np.sort(oob), np.sort(reference)
        fused = np.maximum(_percentile(self._ref_forest, oob), _percentile(self._ref_sequence, reference))
        self.threshold = float(np.quantile(fused, 1.0 - target_fpr))

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        last = select(features[:, -(features.shape[1] // self.steps):], PAPER)
        fused = np.maximum(_percentile(self._ref_forest, self.forest.proba(last)),
                           _percentile(self._ref_sequence, self.sequence.predict(features)[1]))
        return fused > self.threshold, fused


def fused_parts(name: str) -> str | None:
    found = re.fullmatch(r"forest_(lstm|transformer)", name)
    return found[1] if found else None


def with_checks(features: np.ndarray, steps: int) -> np.ndarray:
    rows = features.reshape(len(features) * steps, -1)[:, list(PAPER)]
    extended: np.ndarray = plausibility(rows).reshape(len(features), -1)
    return extended


def build(name: str, inner: Sequence[Telemetry], seed: int, strength: float = 0.6) -> tuple[AnomalyDetector, Any, int]:
    noise = calibrate(inner)
    fused = fused_parts(name)
    steps, sequence = 1, sequence_settings(fused or name)
    if sequence is not None:
        steps = sequence[2]
    context = Context(noise, steps)
    benign = np.vstack([context.commit(m) for m in inner])
    if name == "lof":
        lof, _ = fit_detector(inner, model="lof", include_divergence=False, contamination=TARGET_FPR, seed=seed,
                              calibrate=True)
        return Columns(lof, range(BASE)), noise, steps
    if name == "hardened":
        return HardenedForest(inner, noise, PAPER, seed, rounds=HARDENING_ROUNDS, strength=strength), noise, steps
    if name.endswith("_after"):
        forest = HardenedForest(inner, noise, PAPER, seed, strength=strength)
        if name == "forest_plus_after":
            return forest, noise, steps
        return HybridPlus(forest, train_lof(benign[:, :BASE], seed), benign, BASE), noise, steps
    if name == "kalman_chi2":
        return Columns(KalmanChiSquared(benign[:, list(KALMAN)]), KALMAN), noise, steps
    attacks, devices, genuine, genuine_devices = rehearse(inner, seed=seed, noise=noise, steps=steps,
                                                          strength=strength)
    if sequence is not None:
        from smart_city_security.ml_detection.sequence_models import SequenceDetector
        network = SequenceDetector(sequence[0], with_checks(benign, steps), [m.device_id for m in inner],
                                   with_checks(attacks, steps), devices, seed, steps=steps,
                                   after_lie=with_checks(genuine, steps), after_lie_devices=genuine_devices,
                                   width=sequence[1])
        if fused is None:
            return PlausibleSequence(network, steps, name), noise, steps
        width = benign.shape[1] // steps
        plausible = PlausibleForest(select(benign[:, -width:], PAPER), select(attacks[:, -width:], PAPER), seed)
        return (DiverseFusion(plausible, PlausibleSequence(network, steps), network.reference, steps, name),
                noise, steps)
    columns = {"plus_kalman": (*PAPER, *KALMAN), "plus_motion": (*PAPER, *MOTION)}.get(name, PAPER)
    blank = OCCUPANCY if name.endswith("_no_occupancy") else WINDOW_TWIN if name.endswith("_no_twin") else ()
    b, a = select(benign, columns, blank), select(attacks, columns, blank)
    detector: AnomalyDetector
    if name == "forest":
        detector = SupervisedDetector(b, a, seed)
    elif name in ("forest_plus", "forest_plus_no_occupancy", "forest_plus_no_twin", "plus_kalman", "plus_motion"):
        detector = PlausibleForest(b, a, seed)
    elif name.startswith("hybrid"):
        lof = train_lof(b[:, :BASE], seed)
        detector = (HybridDetector(SupervisedDetector(b, a, seed), lof, b, BASE) if name == "hybrid"
                    else HybridPlus(PlausibleForest(b, a, seed), lof, b, BASE))
    elif name == "plausibility_knn":
        detector = _ProbabilityDetector(name, make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance")), plausibility, b, a)
    elif name == "gradient_boosting":
        detector = _ProbabilityDetector(name, HistGradientBoostingClassifier(random_state=seed), np.asarray, b, a)
    else:
        raise ValueError(f"unknown detector: {name}")
    return Columns(detector, columns, blank), noise, steps


def train_lof(rows: np.ndarray, seed: int) -> AnomalyDetector:
    from smart_city_security.ml_detection.calibration import DetectorCalibrator

    calibrator = DetectorCalibrator("lof", target_false_positive_rate=TARGET_FPR, seed=seed)
    for row in rows:
        calibrator.add(row)
    detector, _ = calibrator.fit()
    return detector


def seed_of(stream: str) -> int:
    return int(stream.rpartition("-")[2]) + 3


def all_lanes(train: Sequence[Telemetry], test: Sequence[Telemetry], families: Sequence[str], seed: int, noise: Any,
              steps: int, innovations: bool) -> dict[str, Lane]:
    common = {"seed": seed, "noise": noise, "steps": steps, "innovations": innovations}
    lanes = {f: make_lane(f, train, test, **common) for f in families}
    for goal, placement, craft in itertools.product(GOALS, ("scattered", "focused"), ("fields", "joint")):
        lanes[f"{goal}/{placement}/{craft}"] = make_lane(goal, train, test, placement=placement,
                                                         joint=craft == "joint", **common)
    return lanes


def surrogate_attacks(stream: str, folder: Path,
                      kind: str = "forest_plus") -> dict[str, tuple[list[Telemetry], dict[str, float], float]]:
    cache = folder / (f"surrogate_{stream}.pkl" if kind == "forest_plus" else f"surrogate-{kind}_{stream}.pkl")
    if not cache.exists():
        seed = seed_of(stream)
        _, own, train, test = _split(load(stream), 0.45, 0.6)
        detector, noise, steps = build(kind, own, seed + 500)
        lanes = all_lanes(train, test, FAMILIES, seed, noise, steps, False)
        run_lanes(list(lanes.values()), test, detector)
        made = {key: (lane.messages, {i: size(o) for i, o in lane.used.items()}, size(lane.options[-1]))
                for key, lane in lanes.items()}
        partial = cache.with_suffix(".tmp")
        partial.write_bytes(pickle.dumps(made))
        partial.replace(cache)
    out: dict[str, tuple[list[Telemetry], dict[str, float], float]] = pickle.loads(cache.read_bytes())
    return out


class AcceptEverything:

    name = "none"

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(len(features), dtype=bool), np.zeros(len(features))


def undefended(stream: str) -> dict[str, dict[str, float]]:
    _, _, train, test = _split(load(stream), 0.45, 0.6)
    lanes = all_lanes(train, test, FAMILIES, seed_of(stream), None, 1, False)
    run_lanes(list(lanes.values()), test, AcceptEverything())
    out = {}
    for key, lane in lanes.items():
        speed, occupancy = twin_error(train, test, lane.messages, np.zeros(len(lane.messages), dtype=bool))
        out[key] = {"twin_speed_error": speed, "twin_occupancy_error": occupancy}
    return out


def benign_views(train: Sequence[Telemetry], test: Sequence[Telemetry], noise: Any, steps: int,
                 innovations: bool) -> tuple[list[Telemetry], np.ndarray]:
    context = Context(noise, steps, innovations=innovations)
    context.warm(train)
    ordered = sorted(test, key=lambda m: (m.timestamp, m.message_id))
    return ordered, np.vstack([context.commit(m) for m in ordered])


def run_unit(stream: str, name: str, folder: Path, matched: bool = False) -> dict[str, Any]:
    started, seed, innovations = time.time(), seed_of(stream), name in WITH_INNOVATIONS
    planned = surrogate_attacks(stream, folder)
    inner, _, train, test = _split(load(stream), 0.45, 0.6)
    detector, noise, steps = build(name, inner, seed)
    model = detector
    ordered, genuine = benign_views(train, test, noise, steps, innovations)
    if matched:
        detector = MatchedCut(detector, genuine)
    fitted = time.time()
    out: dict[str, Any] = {"stream": stream, "seed": seed, "detector": name, "attacks": {}}
    if matched:
        out["threshold"] = {"kind": "matched", "cut": detector.threshold}
    for family in FAMILIES:
        out["attacks"][family] = {mode: campaign_scores(family, train, test, seed=seed, mode=mode, detector=detector,
                                                        noise=noise, steps=steps, innovations=innovations)
                                  for mode in PAPER_MODES}
    for key, (messages, attacked, full) in planned.items():
        context = Context(noise, steps, innovations=innovations)
        context.warm(train)
        views = np.vstack([context.commit(m) for m in messages])
        out["attacks"].setdefault(key, {})["surrogate"] = scored(messages, views, attacked, detector, train, test, full)
    lanes = all_lanes(train, test, FAMILIES, seed, noise, steps, innovations)
    run_lanes(list(lanes.values()), test, detector)
    for key, lane in lanes.items():
        out["attacks"][key]["informed"] = score_lane(lane, detector, train, test)
    out["benign"] = {k: v for k, v in scored(ordered, genuine, {ordered[0].message_id: 0.0}, detector, train, test,
                                             1.0).items() if k in ("false_positive_rate", "twin_speed_error",
                                                                   "twin_occupancy_error")}
    out["seconds"] = {"fit": round(fitted - started), "total": round(time.time() - started)}
    if isinstance(model, PlausibleSequence):
        out["parameters"] = model.detector.parameters()
        rows = genuine[: min(len(genuine), 2000)]
        clock = time.perf_counter()
        model.predict(rows)
        out["scoring_ms_per_message"] = (time.perf_counter() - clock) * 1000 / len(rows)
    return out


def surrogate_unit(stream: str, name: str, folder: Path, kind: str) -> dict[str, Any]:
    started, seed, innovations = time.time(), seed_of(stream), name in WITH_INNOVATIONS
    planned = surrogate_attacks(stream, folder, kind)
    inner, _, train, test = _split(load(stream), 0.45, 0.6)
    detector, noise, steps = build(name, inner, seed)
    out: dict[str, Any] = {"stream": stream, "seed": seed, "detector": name, "surrogate": kind, "attacks": {}}
    for key, (messages, attacked, full) in planned.items():
        context = Context(noise, steps, innovations=innovations)
        context.warm(train)
        views = np.vstack([context.commit(m) for m in messages])
        out["attacks"][key] = scored(messages, views, attacked, detector, train, test, full)
    out["seconds"] = round(time.time() - started)
    return out


def _surrogate_ready(args: tuple[str, Path, str]) -> str:
    surrogate_attacks(*args)
    return f"surrogate-{args[2]} attacks on {args[0]}"


def _surrogate_task(args: tuple[Path, str, str, str]) -> str:
    folder, stream, name, kind = args
    if sequence_settings(fused_parts(name) or name) is not None:
        import torch
        torch.set_num_threads(1)
    target = folder / f"{stream}_{name}_surrogate-{kind}.json"
    if target.exists():
        return f"{target.stem} done"
    result = surrogate_unit(stream, name, folder, kind)
    partial = target.with_suffix(".tmp")
    partial.write_text(json.dumps(result), encoding="utf-8")
    partial.replace(target)
    return f"{target.stem} {result['seconds']}"


def _prepare(args: tuple[str, Path]) -> str:
    surrogate_attacks(*args)
    plain = args[1] / f"undefended_{args[0]}.json"
    if not plain.exists():
        plain.write_text(json.dumps(undefended(args[0])), encoding="utf-8")
    return f"surrogate attacks on {args[0]}"


def _task(args: tuple[Any, ...]) -> str:
    folder, stream, name = args[:3]
    matched = len(args) > 3 and bool(args[3])
    if sequence_settings(fused_parts(name) or name) is not None:
        import torch
        torch.set_num_threads(1)
    target = folder / f"{stream}_{name}.json"
    if target.exists():
        return f"{target.stem} done"
    result = run_unit(stream, name, folder, matched)
    partial = target.with_suffix(".tmp")
    partial.write_text(json.dumps(result), encoding="utf-8")
    partial.replace(target)
    return f"{target.stem} {result['seconds']}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS + VARIANTS + FUSED + ABLATIONS, default=list(DETECTORS),
                        help="the variants of the sequence models (width w, steps s) and the fused detectors only "
                             "when named")
    parser.add_argument("--surrogate", choices=SURROGATES[1:],
                        help="score only the attacks planned with this other surrogate")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--matched", action="store_true",
                        help="move every detector's cut to a realised 5%% false-alarm rate on the benign test part "
                             "(sensitivity analysis; default folder attacker_audit_matched)")
    parser.add_argument("--units", type=Path)
    args = parser.parse_args(argv)
    if args.units is None:
        args.units = data_root() / "revision" / ("attacker_audit_matched" if args.matched else "attacker_audit")
    if args.matched and args.surrogate:
        parser.error("--matched scores the attacks of the main surrogate only")
    args.units.mkdir(parents=True, exist_ok=True)
    for stream in args.streams:
        load(stream)
    if args.surrogate:
        jobs = [(args.units, s, n, args.surrogate) for n, s in itertools.product(args.detectors, args.streams)
                if not (args.units / f"{s}_{n}_surrogate-{args.surrogate}.json").exists()]
        print(datetime.now(UTC).isoformat(timespec="seconds"), len(jobs), "units", flush=True)
        with ProcessPoolExecutor(args.jobs) as pool:
            for line in pool.map(_surrogate_ready, [(s, args.units, args.surrogate) for s in args.streams]):
                print(line, flush=True)
            for line in pool.map(_surrogate_task, jobs):
                print(line, flush=True)
        return 0
    tasks = [(args.units, stream, name, args.matched) for name, stream in itertools.product(args.detectors, args.streams)
             if not (args.units / f"{stream}_{name}.json").exists()]
    print(datetime.now(UTC).isoformat(timespec="seconds"), len(tasks), "units", flush=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(_prepare, [(s, args.units) for s in args.streams]):
            print(line, flush=True)
        for line in pool.map(_task, tasks):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
