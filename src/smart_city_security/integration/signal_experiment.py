from __future__ import annotations

import argparse
import json
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from smart_city_security.evaluation.real_datasets import data_root
from smart_city_security.integration.response_experiment import (
    MAIN_BUDGET,
    EvidenceModel,
    Setting,
    calibrate,
    compromised_mask,
    exact,
    fit_evidence,
)
from smart_city_security.integration.response_policy import Outcome, Policy, measure
from smart_city_security.integration.response_scores import (
    DETECTOR,
    KNOWN,
    SUFFIX,
    Compromise,
    ForestPart,
    as_matrix,
    build_run,
    fit,
    score,
    starts_for,
)
from smart_city_security.integration.signal_scenario import Defence, SignalConfig, run
from smart_city_security.schemas import Telemetry

TRAIN_SEED = 101
CALIBRATION_SEEDS = (102, 103, 104)
FIRST_TEST_SEED = 201
NAIVE = "first-flag-permanent"


def home() -> Path:
    folder = data_root() / "signals"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def recording(seed: int, config: SignalConfig) -> list[Telemetry]:
    path = home() / f"recording_seed{seed}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = run(replace(config, seed=seed, compromised=0, adaptive=True), home() / f"work_rec{seed}", record=True)
    path.write_bytes(pickle.dumps(result.messages))
    return result.messages


def trained(config: SignalConfig) -> Any:
    path = home() / "detector.pkl"
    if not path.exists():
        path.write_bytes(pickle.dumps(fit(recording(TRAIN_SEED, config), TRAIN_SEED)))
    detector = pickle.loads(path.read_bytes())
    return ForestPart.of(detector) if DETECTOR == "forest_plus" else detector


def calibration_run(seed: int, config: SignalConfig) -> dict[str, dict[str, np.ndarray]]:
    path = home() / f"calibration_seed{seed}{SUFFIX}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    detector, stream = trained(config), recording(seed, config)
    clean = build_run(stream)
    out = {"clean": {"scores": as_matrix(clean, score(clean, detector), config.fleet, config.duration_s)}}
    for attack in KNOWN:
        lying = build_run(stream, Compromise(attack, "graded", starts_for(seed)))
        out[attack] = {"scores": as_matrix(lying, score(lying, detector, clean), config.fleet, config.duration_s),
                       "attacked": as_matrix(lying, lying.attacked, config.fleet, config.duration_s, 0.0).astype(bool)}
    path.write_bytes(pickle.dumps(out))
    return out


@dataclass(frozen=True, slots=True)
class OnlineEvidence:
    setting: Setting
    model: EvidenceModel

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        return self.setting.evidence(exact(scores), self.model)


def prepare(config: SignalConfig, jobs: int) -> tuple[EvidenceModel, dict[str, Setting]]:
    path = home() / f"settings{SUFFIX}.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        return EvidenceModel(tuple(stored["edges"]), tuple(stored["values"])), {
            n: Setting(Policy(**i["policy"]), i["flag_threshold"]) for n, i in stored["settings"].items()}
    with ProcessPoolExecutor(jobs) as pool:
        for future in [pool.submit(recording, s, config) for s in (TRAIN_SEED, *CALIBRATION_SEEDS)]:
            future.result()
        trained(config)
        parts = [f.result() for f in [pool.submit(calibration_run, s, config) for s in CALIBRATION_SEEDS]]
    first = exact(parts[0]["clean"]["scores"])
    honest = first[~np.isnan(first)]
    model = fit_evidence(honest, np.concatenate([exact(parts[0][a]["scores"])[parts[0][a]["attacked"]] for a in KNOWN]))
    clean = np.hstack([exact(p["clean"]["scores"]) for p in parts])
    attacked = [{"scores": exact(p[a]["scores"]), "attacked": p[a]["attacked"]} for p in parts for a in KNOWN]
    masks = [compromised_mask(s) for s in CALIBRATION_SEEDS for _ in KNOWN]
    chosen = calibrate(clean, honest, model, attacked, masks, jobs)[str(MAIN_BUDGET)]
    settings = {n: i["setting"] for n, i in chosen.items()}
    settings[NAIVE] = Setting(Policy("count", "permanent", limit=1, window=1), float(np.quantile(honest, 0.99)))
    path.write_text(json.dumps({
        "edges": model.edges, "values": model.values, "settings": {n: asdict(s) for n, s in settings.items()},
        "calibration": {n: {"loss": i["calibration_loss"], "exposure": i["calibration_exposure"]}
                        for n, i in chosen.items()}}, indent=1), encoding="utf-8")
    return model, settings


def condition(name: str, seed: int, base: SignalConfig) -> dict[str, Any]:
    path = home() / "results" / f"seed{seed}_{name.replace('/', '+')}{SUFFIX if '/' in name else ''}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    case, _, policy = name.partition("/")
    attack = re.fullmatch(r"attack(\d+)(?:@([0-9.]+))?", case)
    compromised = int(attack[1]) if attack else 0
    strength = float(attack[2]) if attack and attack[2] else base.strength
    config = replace(base, seed=seed, adaptive=case != "fixed", compromised=compromised, strength=strength)
    defence = None
    if policy:
        model, settings = prepare(base, 1)
        defence = Defence(trained(base), OnlineEvidence(settings[policy], model), settings[policy].policy)
    result = run(config, home() / f"work_{seed}_{name.replace('/', '+')}{SUFFIX if '/' in name else ''}", defence)
    out: dict[str, Any] = {"mean_delay_s": result.mean_delay_s, "vehicles": result.vehicles,
                           "unfinished": result.unfinished, "teleports": result.teleports}
    if result.states is not None and result.attacked is not None:
        bad = np.zeros(result.states.shape, dtype=bool)
        bad[config.attack_start_s:, list(result.compromised)] = True
        nothing = np.zeros(config.fleet, dtype=int)
        out["response"] = measure(Outcome(result.states, nothing, nothing), bad, result.attacked)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"seed {seed} {name}: {result.mean_delay_s:.1f} s", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--compromised", type=int, nargs="+", default=[10, 20, 40])
    parser.add_argument("--defended", type=int, nargs="+", default=[20, 40], help="numbers of liars in the runs with a policy")
    parser.add_argument("--policies", nargs="+", default=[NAIVE, "count-permanent", "count-graduated", "cusum-graduated"])
    parser.add_argument("--strengths", type=float, nargs="*", default=[],
                        help="weaker lies, run with the --defended numbers of liars, without and with every policy")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", default="results/ml/signal-response.json")
    args = parser.parse_args(argv)
    base = SignalConfig()
    seeds = range(FIRST_TEST_SEED, FIRST_TEST_SEED + args.runs)
    if unknown := set(args.policies) - set(prepare(base, args.jobs)[1]):
        parser.error(f"unknown policies: {sorted(unknown)}")
    names = ["fixed", "twin", *(f"attack{n}" for n in args.compromised)]
    names += [f"{case}/{p}" for case in ("clean", *(f"attack{n}" for n in args.defended)) for p in args.policies]
    weaker = [f"attack{n}@{s:g}" for s in args.strengths for n in args.defended]
    names += weaker + [f"{case}/{p}" for case in weaker for p in args.policies]
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {(s, n): pool.submit(condition, n, s, base) for s in seeds for n in names}
        done = {k: f.result() for k, f in futures.items()}
    report: dict[str, Any] = {"experiment": "signal_response", "scenario": asdict(base), "seeds": list(seeds),
                              "conditions": {}}
    reference = np.array([done[s, "twin"]["mean_delay_s"] for s in seeds])
    for name in names:
        rows = [done[s, name] for s in seeds]
        delay = np.array([r["mean_delay_s"] for r in rows])
        item = report["conditions"][name] = {
            "mean_delay_s": float(delay.mean()), "runs": delay.tolist(),
            "added_to_twin_s": float((delay - reference).mean()),
            "added_sd_s": float((delay - reference).std(ddof=1)) if len(delay) > 1 else 0.0,
            "unfinished": float(np.mean([r["unfinished"] for r in rows])),
            "teleports": float(np.mean([r["teleports"] for r in rows]))}
        if "response" in rows[0]:
            item["response"] = {k: float(np.mean([r["response"][k] for r in rows])) for k in rows[0]["response"]}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
