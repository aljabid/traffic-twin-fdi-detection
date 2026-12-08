from __future__ import annotations

import argparse
import itertools
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from smart_city_security.digital_twin import TrafficDigitalTwin
from smart_city_security.evaluation.real_datasets import data_root
from smart_city_security.integration.fleet_scenario import FleetConfig, load_or_create, to_telemetry
from smart_city_security.integration.hybrid_detector import _percentile
from smart_city_security.integration.hybrid_plus import HybridPlus, PlausibleForest
from smart_city_security.iot_sim.adversary import ATTACKS, REHEARSAL_ATTACKS, Attack
from smart_city_security.ml_detection import FeatureBuilder, train_detector
from smart_city_security.schemas import Telemetry

TRAIN_SEED = 1
DETECTOR = os.environ.get("SCS_RESPONSE_DETECTOR", "hybrid_plus")
if DETECTOR not in ("hybrid_plus", "forest_plus"):
    raise ValueError(f"unknown SCS_RESPONSE_DETECTOR: {DETECTOR!r}")
SUFFIX = "" if DETECTOR == "hybrid_plus" else f"_{DETECTOR}"
TRAIN_ROWS = 20_000
BASE_DIMS = 7
STRENGTH = 0.6
JAM_SECONDS, JAM_LOSS = 300, 0.7
FAULT_SECONDS = 120
DISTURBANCES = ("jammed", "faulty")
ONOFF_PERIOD_S, ONOFF_ACTIVE_S = 60, 10
DRIFT_SECONDS = 300.0
REPLAY_LAG_S = 300
EVASION_LEVELS = np.linspace(0.0, STRENGTH, 7)
SCHEDULES = ("steady", "onoff", "graded", "evasive")


@dataclass(frozen=True, slots=True)
class Compromise:
    attack: str
    schedule: str
    starts: dict[int, int]
    evade_below: float = 1.0


@dataclass(slots=True)
class Run:
    messages: list[Telemetry]
    features: np.ndarray
    attacked: np.ndarray
    strength: np.ndarray
    scores: np.ndarray | None = None


def device_index(message: Telemetry) -> int:
    return int(message.device_id.rsplit("-", 1)[1])


def _falsify(message: Telemetry, attack: Attack, strength: float, start: int, history: list[Telemetry],
             ) -> Telemetry:
    progress = min(1.0, (message.timestamp - start + 1.0) / DRIFT_SECONDS) if attack.kind == "drift" else 1.0
    reference = None
    if attack.kind == "replay":
        reference = history[max(0, len(history) - REPLAY_LAG_S)]
    elif attack.kind == "stuck_at":
        reference = history[max(0, min(start, len(history) - 1))]
    return attack.apply(message, strength, strength, message_id=message.message_id,
                        reference=reference, progress=progress)


def _plan(stream: list[Telemetry], i: int, compromise: Compromise, attack: Attack,
          history: dict[int, list[Telemetry]], twin: TrafficDigitalTwin, builder: FeatureBuilder,
          detector: HybridPlus) -> dict[int, float]:
    second, devices, probes = stream[i].timestamp, [], []
    for message in itertools.takewhile(lambda m: m.timestamp == second, itertools.islice(stream, i, None)):
        device = device_index(message)
        start = compromise.starts.get(device)
        if start is None or second < start:
            continue
        past = [*history[device], message]
        devices.append(device)
        for level in EVASION_LEVELS:
            option = _falsify(message, attack, float(level), start, past)
            probes.append(builder.build(option, twin.predict(option), commit=False).values)
    if not devices:
        return {}
    scores = detector.predict(np.vstack(probes))[1].reshape(len(devices), -1)
    out = {}
    for device, row in zip(devices, scores, strict=True):
        quiet = np.flatnonzero(row < compromise.evade_below)
        out[device] = float(EVASION_LEVELS[quiet[-1] if len(quiet) else int(np.argmin(row))])
    return out


def graded_strength(starts: dict[int, int]) -> dict[int, float]:
    return {d: STRENGTH * (k + 1) / len(starts) for k, d in enumerate(sorted(starts))}


def build_run(stream: list[Telemetry], compromise: Compromise | None = None,
              detector: HybridPlus | None = None) -> Run:
    twin, builder = TrafficDigitalTwin(8), FeatureBuilder(True)
    if compromise is None:
        rows = np.vstack([builder.build(m, twin.observe(m)).values for m in stream])
        return Run(stream, rows, np.zeros(len(stream), dtype=bool), np.zeros(len(stream)))
    attack = ATTACKS[compromise.attack]
    if compromise.schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule: {compromise.schedule}")
    if compromise.schedule == "evasive" and detector is None:
        raise ValueError("the evasive schedule needs the detector")
    history: dict[int, list[Telemetry]] = {d: [] for d in compromise.starts}
    messages, values, used = [], [], np.zeros(len(stream))
    planned: dict[int, float] = {}
    graded = graded_strength(compromise.starts)
    second = -1.0
    for i, message in enumerate(stream):
        if compromise.schedule == "evasive" and message.timestamp != second:
            second = message.timestamp
            assert detector is not None
            planned = _plan(stream, i, compromise, attack, history, twin, builder, detector)
        device = device_index(message)
        start = compromise.starts.get(device)
        if start is not None:
            history[device].append(message)
            elapsed = message.timestamp - start
            active = elapsed >= 0 and (compromise.schedule != "onoff" or elapsed % ONOFF_PERIOD_S < ONOFF_ACTIVE_S)
            if active:
                if compromise.schedule == "evasive":
                    used[i] = planned[device]
                elif compromise.schedule == "graded":
                    used[i] = graded[device]
                else:
                    used[i] = STRENGTH
                if used[i] > 0:
                    message = _falsify(message, attack, float(used[i]), start, history[device])
        messages.append(message)
        values.append(builder.build(message, twin.observe(message)).values)
    return Run(messages, np.vstack(values), used > 0, used)


def score(run: Run, detector: HybridPlus, clean: Run | None = None) -> np.ndarray:
    if clean is not None and clean.scores is not None and len(clean.features) == len(run.features):
        changed = np.any(run.features != clean.features, axis=1)
        scores = clean.scores.copy()
        if changed.any():
            scores[changed] = detector.predict(run.features[changed])[1]
    else:
        scores = detector.predict(run.features)[1]
    run.scores = scores
    return scores


def disturb(stream: list[Telemetry], kind: str, starts: dict[int, int], seed: int) -> tuple[list[Telemetry], np.ndarray]:
    if kind not in DISTURBANCES:
        raise ValueError(f"unknown disturbance: {kind}")
    luck = np.random.default_rng(seed + 3_000_000).random(len(stream))
    frozen: dict[int, float] = {}
    messages, kept = [], []
    for i, message in enumerate(stream):
        device = device_index(message)
        elapsed = message.timestamp - starts[device] if device in starts else -1.0
        if kind == "jammed" and 0 <= elapsed < JAM_SECONDS and luck[i] < JAM_LOSS:
            continue
        if kind == "faulty" and 0 <= elapsed < FAULT_SECONDS:
            message = replace(message, speed=frozen.setdefault(device, message.speed))
        messages.append(message)
        kept.append(i)
    return messages, np.asarray(kept)


def score_disturbed(seed: int, kind: str, *, seconds: int = 3600, devices: int = 100) -> None:
    path = attacked_path(seed, "honest", kind)
    if path.exists():
        return
    detector = train()
    clean = clean_run(seed, detector)
    assert clean.scores is not None
    stream, kept = disturb(clean.messages, kind, starts_for(seed, devices), seed)
    run = build_run(stream)
    same = Run(stream, clean.features[kept], run.attacked, run.strength, clean.scores[kept])
    scores = score(run, detector, same)
    np.savez_compressed(
        path, scores=as_matrix(run, scores, devices, seconds).astype(np.float32),
        attacked=np.zeros((seconds, devices), dtype=bool),
        speed=as_matrix(run, np.array([m.speed for m in stream]), devices, seconds).astype(np.float32), strength=0.0)
    print(f"seed {seed} {kind} done", flush=True)


def as_matrix(run: Run, values: np.ndarray, devices: int, seconds: int, fill: float = np.nan) -> np.ndarray:
    out = np.full((seconds, devices), fill, dtype=float)
    out[[int(m.timestamp) for m in run.messages], [device_index(m) for m in run.messages]] = values
    return out


class ForestPart(HybridPlus):

    name = "forest_plus"

    @classmethod
    def of(cls, hybrid: HybridPlus) -> ForestPart:
        part = cls.__new__(cls)
        part.__dict__.update(hybrid.__dict__)
        reference = _percentile(part._ref_forest, part._ref_forest)
        part.threshold = float(np.quantile(reference, 0.95))
        return part

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        forest = cast(PlausibleForest, self.forest)
        p_forest = _percentile(self._ref_forest, forest.proba(features))
        return p_forest > self.threshold, p_forest


def train(seed: int = TRAIN_SEED) -> HybridPlus:
    path = data_root() / "fleet" / f"detector_seed{seed}.pkl"
    if path.exists():
        detector: HybridPlus = pickle.loads(path.read_bytes())
    else:
        detector = fit(to_telemetry(load_or_create(FleetConfig(seed=seed))), seed)
        path.write_bytes(pickle.dumps(detector))
    return ForestPart.of(detector) if DETECTOR == "forest_plus" else detector


def fit(stream: list[Telemetry], seed: int) -> HybridPlus:
    rng = np.random.default_rng(seed)
    clean = build_run(stream).features
    benign = clean[np.sort(rng.choice(len(clean), TRAIN_ROWS, replace=False))]
    attack_rows = []
    for k, name in enumerate(REHEARSAL_ATTACKS):
        starts = {int(d): 0 for d in rng.choice(100, 15, replace=False)}
        run = build_run(stream, Compromise(name, "steady", starts))
        rows = run.features[run.attacked]
        attack_rows.append(rows[np.sort(rng.choice(len(rows), TRAIN_ROWS // 7, replace=False))])
        del run, rows, k
    lof = train_detector("lof", benign[:, :BASE_DIMS], contamination=0.01, seed=seed)
    return HybridPlus(PlausibleForest(benign, np.vstack(attack_rows), seed), lof, benign, BASE_DIMS)


def clean_run(seed: int, detector: HybridPlus) -> Run:
    path = data_root() / "fleet" / f"clean_scores_seed{seed}{SUFFIX}.npz"
    stream = to_telemetry(load_or_create(FleetConfig(seed=seed)))
    run = build_run(stream)
    if path.exists():
        with np.load(path) as stored:
            run.scores = stored["scores"]
    else:
        np.savez_compressed(path, scores=score(run, detector))
    return run


def describe(values: np.ndarray, points: tuple[float, ...] = (50, 90, 95, 99, 99.9)) -> dict[str, Any]:
    return {f"p{p:g}": float(np.percentile(values, p)) for p in points}


def cache_dir() -> Path:
    folder = data_root() / "fleet" / f"attacked{SUFFIX}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


COMPROMISED = 10
START_RANGE_S = (300, 1200)
KNOWN = REHEARSAL_ATTACKS
UNSEEN = ("position_spoof", "noise_injection", "stuck_at", "const_speed")


def starts_for(seed: int, devices: int = 100) -> dict[int, int]:
    rng = np.random.default_rng(seed + 2_000_000)
    chosen = rng.choice(devices, COMPROMISED, replace=False)
    return {int(d): int(s) for d, s in zip(chosen, rng.integers(*START_RANGE_S, COMPROMISED), strict=True)}


def attacked_path(seed: int, attack: str, schedule: str, tag: str = "") -> Path:
    return cache_dir() / f"seed{seed}_{attack}_{schedule}{tag}.npz"


def score_seed(seed: int, jobs: list[tuple[str, str, float, str]], *, seconds: int = 3600, devices: int = 100) -> int:
    todo = [j for j in jobs if not attacked_path(seed, j[0], j[1], j[3]).exists()]
    detector = train()
    if not todo and (data_root() / "fleet" / f"clean_scores_seed{seed}{SUFFIX}.npz").exists():
        return 0
    clean = clean_run(seed, detector)
    for attack, schedule, below, tag in todo:
        run = build_run(clean.messages, Compromise(attack, schedule, starts_for(seed, devices), below), detector)
        scores = score(run, detector, clean)
        speeds = np.array([m.speed for m in run.messages])
        np.savez_compressed(
            attacked_path(seed, attack, schedule, tag),
            scores=as_matrix(run, scores, devices, seconds).astype(np.float32),
            attacked=as_matrix(run, run.attacked, devices, seconds, 0.0).astype(bool),
            speed=as_matrix(run, speeds, devices, seconds).astype(np.float32),
            strength=float(run.strength[run.attacked].mean()) if run.attacked.any() else 0.0,
        )
        print(f"seed {seed} {attack} {schedule}{tag} done", flush=True)
    return len(todo)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--schedules", nargs="+", default=["steady", "onoff", "graded"], choices=SCHEDULES)
    parser.add_argument("--evade-below", type=float, default=1.0)
    parser.add_argument("--tag", default="", help="suffix of the stored files, to keep several evasion limits apart")
    parser.add_argument("--disturbed", action="store_true", help="score the troubled honest devices instead")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)
    train()
    jobs = [(a, s, args.evade_below, args.tag) for s in args.schedules for a in (*KNOWN, *UNSEEN)]
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.disturbed:
            futures: list[Any] = [pool.submit(score_disturbed, s, kind) for s in args.seeds for kind in DISTURBANCES]
        else:
            futures = [pool.submit(score_seed, seed, jobs) for seed in args.seeds]
        for future in futures:
            future.result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
