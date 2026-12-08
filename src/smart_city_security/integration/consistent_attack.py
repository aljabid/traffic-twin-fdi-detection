from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from smart_city_security.integration.fleet_scenario import FleetConfig, load_or_create, to_telemetry
from smart_city_security.integration.response_experiment import (
    CALIBRATION_SEEDS,
    CUSUM_LIMITS,
    EVIDENCE_SEED,
    MAIN_BUDGET,
    EvidenceModel,
    after_start,
    calibrated,
    clean_twin_error,
    describe_error,
    exact,
    fit_evidence,
    load_clean,
    summary,
    twin_error,
    undisturbed_error,
)
from smart_city_security.integration.response_policy import WATCHED, Policy, measure, weights
from smart_city_security.integration.response_policy import simulate as respond
from smart_city_security.integration.response_scores import (
    START_RANGE_S,
    as_matrix,
    attacked_path,
    build_run,
    clean_run,
    device_index,
    score,
    train,
)
from smart_city_security.schemas import Telemetry

LEVELS = ("speed", "path", "ghost")
STRENGTHS = (0.1, 0.2, 0.3, 0.4, 0.6)
RAMP_S = 30.0
RECENT_S = 900
MIN_OTHERS = 3
LENGTH_QUANTILES = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995)
TIME_QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99)
CHECKS = {"hybrid_plus": ("message",), "with_length": ("message", "length"),
          "with_length_and_time": ("message", "length", "time")}


def starts(seed: int, count: int, devices: int = 100) -> dict[int, int]:
    rng = np.random.default_rng(seed + 5_000_000)
    order, times = rng.permutation(devices), rng.integers(*START_RANGE_S, devices)
    return {int(d): int(times[d]) for d in order[:count]}


def falsify(stream: Sequence[Telemetry], begin: dict[int, int], strength: float, level: str,
            ) -> tuple[list[Telemetry], np.ndarray]:
    if level not in LEVELS:
        raise ValueError(f"unknown level: {level}")
    if not 0.0 <= strength < 1.0:
        raise ValueError("strength must be in [0, 1)")
    out, false = list(stream), np.zeros(len(stream), dtype=bool)
    rows: dict[int, list[int]] = defaultdict(list)
    for i, message in enumerate(stream):
        device = device_index(message)
        if device in begin:
            rows[device].append(i)
    for device, own in rows.items():
        time = np.array([stream[i].timestamp for i in own])
        speed = np.array([stream[i].speed for i in own])
        position = np.array([stream[i].position for i in own])
        step = np.diff(time, prepend=time[0])
        slow = strength * np.clip((time - begin[device] + 1.0) / RAMP_S, 0.0, 1.0)
        source = np.arange(len(own))
        if level == "ghost":
            then = time[0] + np.cumsum(step * (1.0 - slow))
            new_speed = (1.0 - slow) * np.interp(then, time, speed)
            new_position = np.interp(then, time, position)
            source = np.clip(np.searchsorted(time, then, side="right") - 1, 0, len(own) - 1)
        else:
            new_speed = speed * (1.0 - slow)
            new_position = position - (np.cumsum((speed - new_speed) / 3.6 * step) if level == "path" else 0.0)
        for k in np.flatnonzero(slow > 0):
            message, past = stream[own[k]], stream[own[source[k]]]
            out[own[k]] = replace(
                message, speed=round(float(new_speed[k]), 4), position=round(float(new_position[k]), 4),
                intersection_id=past.intersection_id, occupancy=past.occupancy, signal_state=past.signal_state)
            false[own[k]] = True
    return out, false


@dataclass(frozen=True, slots=True)
class Pass:
    device: int
    road: str
    following: str
    entered: int
    left: int
    metres: float


def passes(stream: Sequence[Telemetry]) -> list[Pass]:
    current: dict[int, tuple[str, int, float, bool]] = {}
    out = []
    for message in stream:
        device, road = device_index(message), message.intersection_id
        state = current.get(device)
        if state is None:
            current[device] = (road, int(message.timestamp), message.position, False)
        elif state[0] != road:
            if state[3]:
                out.append(Pass(device, state[0], road, state[1], int(message.timestamp), message.position - state[2]))
            current[device] = (road, int(message.timestamp), message.position, True)
    return out


def road_lengths(streams: Sequence[Sequence[Telemetry]]) -> dict[tuple[str, str], float]:
    seen: dict[tuple[str, str], list[float]] = defaultdict(list)
    for stream in streams:
        for p in passes(stream):
            seen[p.road, p.following].append(p.metres)
    return {k: float(np.median(v)) for k, v in seen.items() if len(v) >= 5}


def length_error(done: Sequence[Pass], lengths: dict[tuple[str, str], float]) -> np.ndarray:
    return np.array([abs(p.metres - lengths.get((p.road, p.following), np.nan)) for p in done])


def time_ratio(done: Sequence[Pass]) -> np.ndarray:
    recent: dict[str, list[Pass]] = defaultdict(list)
    out = np.full(len(done), np.nan)
    for i, p in enumerate(done):
        others = [q.left - q.entered for q in recent[p.road] if q.device != p.device and p.left - q.left <= RECENT_S]
        if len(others) >= MIN_OTHERS:
            out[i] = np.log(max(1, p.left - p.entered) / max(1.0, float(np.median(others))))
        recent[p.road].append(p)
    return out


@dataclass(frozen=True, slots=True)
class RoadEvidence:
    lengths: dict[tuple[str, str], float]
    length: EvidenceModel
    time: EvidenceModel

    def matrix(self, done: Sequence[Pass], check: str, shape: tuple[int, int]) -> np.ndarray:
        out = np.zeros(shape)
        values = length_error(done, self.lengths) if check == "length" else time_ratio(done)
        model = self.length if check == "length" else self.time
        evidence = np.where(np.isnan(values), 0.0, model(np.nan_to_num(values)))
        np.add.at(out, ([p.left for p in done], [p.device for p in done]), evidence)
        return out

    def all(self, scores: np.ndarray, message: EvidenceModel, done: Sequence[Pass]) -> dict[str, np.ndarray]:
        return {"message": message(scores), **{c: self.matrix(done, c, (3600, 100)) for c in ("length", "time")}}


def stacked(evidence: dict[str, np.ndarray], limits: dict[str, float]) -> np.ndarray:
    return np.stack([evidence[name] / limit for name, limit in limits.items()], axis=1)


def fit_bins(honest: np.ndarray, attacked: np.ndarray, quantiles: Sequence[float]) -> EvidenceModel:
    honest, attacked = honest[np.isfinite(honest)], attacked[np.isfinite(attacked)]
    return fit_evidence(honest, attacked, quantiles)


def of(done: Sequence[Pass], begin: dict[int, int]) -> np.ndarray:
    return np.array([p.device in begin and p.entered >= begin[p.device] + RAMP_S for p in done])


def tag(level: str, strength: float, count: int) -> str:
    return f"_{level}{round(strength * 100):02d}_{count}"


def score_case(seed: int, level: str, strength: float, count: int) -> None:
    path = attacked_path(seed, "consistent", "steady", tag(level, strength, count))
    if path.exists():
        return
    detector = train()
    clean = clean_run(seed, detector)
    stream, false = falsify(clean.messages, starts(seed, count), strength, level)
    run = build_run(stream)
    run.attacked, run.strength = false, np.where(false, strength, 0.0)
    scores = score(run, detector, clean)
    edges = {e: i for i, e in enumerate(load_or_create(FleetConfig(seed=seed))["edges"])}
    done = passes(stream)
    np.savez_compressed(
        path, scores=as_matrix(run, scores, 100, 3600).astype(np.float32),
        attacked=as_matrix(run, false, 100, 3600, 0.0).astype(bool),
        speed=as_matrix(run, np.array([m.speed for m in stream]), 100, 3600).astype(np.float32),
        edge=as_matrix(run, np.array([edges[m.intersection_id] for m in stream]), 100, 3600, -1.0).astype(np.int16),
        passes=np.array([(p.device, edges[p.road], edges[p.following], p.entered, p.left) for p in done], dtype=np.int32),
        metres=np.array([p.metres for p in done]), strength=strength)
    print(f"seed {seed} {level} {strength} {count} done", flush=True)


def load_case(seed: int, level: str, strength: float, count: int) -> dict[str, Any]:
    names = load_or_create(FleetConfig(seed=seed))["edges"]
    with np.load(attacked_path(seed, "consistent", "steady", tag(level, strength, count))) as stored:
        out: dict[str, Any] = {k: stored[k] for k in stored.files}
    out["scores"] = exact(out["scores"])
    out["passes"] = [Pass(int(d), str(names[r]), str(names[f]), int(e), int(x), float(m))
                     for (d, r, f, e, x), m in zip(out["passes"], out["metres"], strict=True)]
    return out


def mask_of(begin: dict[int, int]) -> np.ndarray:
    mask = np.zeros((3600, 100), dtype=bool)
    for device, start in begin.items():
        mask[start:, device] = True
    return mask


def clean_stream(seed: int) -> list[Telemetry]:
    return to_telemetry(load_or_create(FleetConfig(seed=seed)))


def fit_roads() -> tuple[RoadEvidence, dict[int, list[Pass]]]:
    streams = {s: clean_stream(s) for s in CALIBRATION_SEEDS}
    lengths = road_lengths(list(streams.values()))
    done = {s: passes(stream) for s, stream in streams.items()}
    honest = done[EVIDENCE_SEED]
    distances, times = [], []
    begin = starts(EVIDENCE_SEED, 10)
    for strength in STRENGTHS:
        for level in ("path", "ghost"):
            lying = passes(falsify(streams[EVIDENCE_SEED], begin, strength, level)[0])
            chosen = of(lying, begin)
            if level == "path":
                distances.append(length_error(lying, lengths)[chosen])
            else:
                times.append(time_ratio(lying)[chosen])
    return RoadEvidence(lengths, fit_bins(length_error(honest, lengths), np.concatenate(distances), LENGTH_QUANTILES),
                        fit_bins(time_ratio(honest), np.concatenate(times), TIME_QUANTILES)), done


def limit_for(clean: np.ndarray, budget: float) -> float:
    nobody = np.zeros(clean.shape, dtype=bool)
    for limit in CUSUM_LIMITS:
        states = respond(Policy("cusum", "graduated", limit=float(limit)), clean, nobody).states
        if float(np.mean(states > WATCHED)) <= budget:
            return float(limit)
    raise ValueError("no limit satisfies the budget")


def case_row(job: tuple[int, str, float, int, dict[str, float], EvidenceModel, RoadEvidence]) -> dict[str, Any]:
    seed, level, strength, count, limits, model, roads = job
    case, begin = load_case(seed, level, strength, count), starts(seed, count)
    evidence = stacked(roads.all(case["scores"], model, case["passes"]), limits)
    mask = mask_of(begin)
    outcome = respond(Policy("cusum", "graduated", limit=1.0), evidence, mask, pass_compromised=1.0, seed=seed)
    return {**measure(outcome, mask, case["attacked"]), **damage(seed, case, weights(outcome.states))}


def damage(seed: int, case: dict[str, Any], weight: np.ndarray) -> dict[str, float]:
    truth = load_or_create(FleetConfig(seed=seed))["true_edge_speed"].astype(float)
    return describe_error(after_start(twin_error(
        case["speed"].astype(float), weight, case["edge"].astype(int), truth)), truth, undisturbed_error(seed))


def open_row(job: tuple[int, str, float, int]) -> dict[str, float]:
    return damage(job[0], load_case(*job), np.ones((3600, 100)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--groups", type=int, nargs="+", default=[10, 20, 40])
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", default="results/ml/consistent-attack.json")
    args = parser.parse_args(argv)
    cases = [(level, s, args.groups[0]) for level in LEVELS for s in STRENGTHS]
    cases += [(level, 0.4, n) for level in ("path", "ghost") for n in args.groups[1:]]
    model = calibrated()[0]
    with ProcessPoolExecutor(args.jobs) as pool:
        for future in [pool.submit(score_case, seed, *case) for seed in args.test_seeds for case in cases]:
            future.result()
    roads, done = fit_roads()
    honest = [roads.all(load_clean(s), model, done[s]) for s in CALIBRATION_SEEDS]
    joined = {check: np.hstack([h[check] for h in honest]) for check in honest[0]}
    limits = {name: {c: limit_for(joined[c], MAIN_BUDGET / len(checks)) for c in checks} for name, checks in CHECKS.items()}
    test = [roads.all(load_clean(s), model, passes(clean_stream(s))) for s in args.test_seeds]
    nobody = np.zeros((3600, 100 * len(args.test_seeds)), dtype=bool)
    report: dict[str, Any] = {
        "experiment": "consistent_attack", "budget": MAIN_BUDGET, "limits": limits, "test_seeds": args.test_seeds,
        "length_evidence": [roads.length.edges, roads.length.values],
        "time_evidence": [roads.time.edges, roads.time.values], "honest_loss_without_attack": {}, "cases": {},
        "twin_error_without_attack": summary([clean_twin_error(s) for s in args.test_seeds])}
    for name in CHECKS:
        clean = np.concatenate([stacked(t, limits[name]) for t in test], axis=2)
        states = respond(Policy("cusum", "graduated", limit=1.0), clean, nobody).states
        report["honest_loss_without_attack"][name] = float(np.mean(states > WATCHED))
    jobs = [(s, *case, limits[name], model, roads) for case in cases for name in CHECKS for s in args.test_seeds]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = iter(list(pool.map(case_row, jobs, chunksize=2)))
        undefended = iter(list(pool.map(open_row, [(s, *case) for case in cases for s in args.test_seeds])))
    for level, strength, count in cases:
        entry: dict[str, Any] = {}
        report["cases"][f"{level}/{strength}/{count}"] = entry
        for name in CHECKS:
            entry[name] = summary([next(rows) for _ in args.test_seeds])
        entry["accept everything"] = summary([next(undefended) for _ in args.test_seeds])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
