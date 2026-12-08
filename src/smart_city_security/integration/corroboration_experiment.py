from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from smart_city_security.integration.corroboration import CorroborationConfig
from smart_city_security.integration.response_experiment import (
    MAIN_BUDGET,
    Setting,
    calibrate,
    fit_evidence,
)
from smart_city_security.integration.response_policy import Outcome, Policy, measure
from smart_city_security.integration.response_scores import DETECTOR
from smart_city_security.integration.signal_experiment import (
    CALIBRATION_SEEDS,
    FIRST_TEST_SEED,
    OnlineEvidence,
    home,
    prepare,
    trained,
)
from smart_city_security.integration.signal_scenario import Defence, SignalConfig, run

CALIBRATION_CASES = ("clean", "attack40", "attack40@0.5")
POLICY = "count-graduated"
SHARES = {"spot": 0.5, "spot25": 0.25, "spot100": 1.0}


def folder() -> Path:
    path = home() / "corroboration"
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse(case: str, base: SignalConfig, bound: float = 0.0) -> SignalConfig:
    found = re.fullmatch(r"(?:clean|attack(\d+)(?:@([0-9.]+))?(~b)?)", case)
    if found is None:
        raise ValueError(f"unknown case {case!r}")
    liars = int(found[1]) if found[1] else 0
    strength = float(found[2]) if found[2] else base.strength
    return replace(base, compromised=liars, strength=strength, lie_bound_kmh=bound if found[3] else 0.0)


def sensors(label: str) -> CorroborationConfig:
    if label not in SHARES:
        raise ValueError(f"unknown corroboration {label!r}")
    return CorroborationConfig(kind="spot", road_share=SHARES[label])


def calibration_run(seed: int, case: str, kind: str) -> dict[str, np.ndarray]:
    path = folder() / f"calibration_seed{seed}_{case}_{kind}.npz"
    if not path.exists():
        config = replace(parse(case, SignalConfig()), seed=seed)
        result = run(config, folder() / f"work_cal_{seed}_{case}_{kind}", corroboration=sensors(kind))
        assert result.residuals is not None and result.attacked is not None
        mask = np.zeros(result.residuals.shape, dtype=bool)
        mask[config.attack_start_s:, list(result.compromised)] = True
        np.savez_compressed(path, residuals=result.residuals, attacked=result.attacked, mask=mask)
    with np.load(path) as stored:
        return {k: stored[k] for k in stored.files}


def setting(kind: str, jobs: int) -> dict[str, Any]:
    path = folder() / f"setting_{kind}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    with ProcessPoolExecutor(jobs) as pool:
        futures = {(s, c): pool.submit(calibration_run, s, c, kind) for s in CALIBRATION_SEEDS for c in CALIBRATION_CASES}
        runs = {k: f.result() for k, f in futures.items()}
    clean = np.hstack([np.round(runs[s, "clean"]["residuals"].astype(float), 2) for s in CALIBRATION_SEEDS])
    honest = clean[~np.isnan(clean)]
    attacked = [{"scores": np.round(runs[s, c]["residuals"].astype(float), 2), "attacked": runs[s, c]["attacked"]}
                for s in CALIBRATION_SEEDS for c in CALIBRATION_CASES[1:]]
    masks = [runs[s, c]["mask"] for s in CALIBRATION_SEEDS for c in CALIBRATION_CASES[1:]]
    lying = np.concatenate([a["scores"][a["attacked"] & ~np.isnan(a["scores"])] for a in attacked])
    model = fit_evidence(honest, lying)
    chosen = calibrate(clean, honest, model, attacked, masks, jobs)[str(MAIN_BUDGET)][POLICY]
    best: Setting = chosen["setting"]
    out = {"policy": asdict(best.policy), "flag_threshold": best.flag_threshold,
           "calibration_loss": chosen["calibration_loss"], "calibration_exposure": chosen["calibration_exposure"],
           "honest_quantiles": {str(q): float(np.quantile(honest, q)) for q in (0.5, 0.9, 0.99, 0.995, 0.999)},
           "lying_quantiles": {str(q): float(np.quantile(lying, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
           "coverage_honest": float(np.mean(~np.isnan(clean[:, :]))),
           "messages_clean": int(np.sum(~np.isnan(clean)))}
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def defence_for(name: str, base: SignalConfig) -> tuple[Defence | None, CorroborationConfig | None]:
    if name == "median":
        return None, None
    kind = name.removeprefix("forest+")
    chosen = setting(kind, 1)
    policy = Policy(**chosen["policy"])
    detector, evidence, weight = None, None, 1.0
    if name.startswith("forest+"):
        model, settings = prepare(base, 1)
        detector, evidence = trained(base), OnlineEvidence(settings[POLICY], model)
        policy = settings[POLICY].policy
        weight = policy.limit
    defence = Defence(detector, evidence, policy, corroboration_threshold=chosen["flag_threshold"],
                      corroboration_weight=weight)
    return defence, sensors(kind)


def condition(name: str, seed: int, base: SignalConfig) -> dict[str, Any]:
    path = folder() / "results" / f"seed{seed}_{name.replace('/', '+')}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    case, _, defence_name = name.partition("/")
    label = defence_name.removeprefix("forest+") if defence_name.removeprefix("forest+") in SHARES else "spot"
    bound = float(setting(label, 1)["flag_threshold"]) if case.endswith("~b") else 0.0
    config = replace(parse(case, base, bound), seed=seed)
    if defence_name == "median":
        config = replace(config, twin_rule="median")
    defence, corroboration = defence_for(defence_name, base) if defence_name else (None, None)
    result = run(config, folder() / f"work_{seed}_{name.replace('/', '+')}", defence, corroboration=corroboration)
    out: dict[str, Any] = {"mean_delay_s": result.mean_delay_s, "vehicles": result.vehicles,
                           "unfinished": result.unfinished, "teleports": result.teleports}
    if result.states is not None and result.attacked is not None:
        bad = np.zeros(result.states.shape, dtype=bool)
        bad[config.attack_start_s:, list(result.compromised)] = True
        nothing = np.zeros(config.fleet, dtype=int)
        out["response"] = measure(Outcome(result.states, nothing, nothing), bad, result.attacked)
    if result.residuals is not None:
        out["messages_with_reference"] = int(np.sum(~np.isnan(result.residuals)))
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"seed {seed} {name}: {result.mean_delay_s:.1f} s", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--output", default=None,
                        help="default results/ml/signal-corroboration.json, or ...-coverage.json with --coverage")
    parser.add_argument("--coverage", action="store_true",
                        help="sensors on a quarter and on all roads, and bounded liars against forest+spot")
    args = parser.parse_args(argv)
    if DETECTOR != "forest_plus":
        parser.error("the forest+ defences use the plausibility forest: set SCS_RESPONSE_DETECTOR=forest_plus")
    base = SignalConfig()
    labels = ("spot25", "spot100") if args.coverage else ("spot",)
    for label in labels:
        print(label, setting(label, args.jobs), flush=True)
    seeds = range(FIRST_TEST_SEED, FIRST_TEST_SEED + args.runs)
    attacks = ["attack10", "attack20", "attack40", "attack40@0.5", "attack40@0.25"]
    if args.coverage:
        names = [f"{c}/{label}" for label in labels for c in ("clean", *attacks, "attack40~b")]
        names += [f"{c}/forest+{label}" for label in labels for c in ("clean", "attack40", "attack40@0.25")]
        names += ["attack40~b/forest+spot"]
    else:
        names = [f"{c}/spot" for c in ("clean", *attacks)]
        names += [f"{c}/forest+spot" for c in ("clean", "attack40", "attack40@0.25")]
        names += [f"{c}/median" for c in ("clean", "attack10", "attack20", "attack40")]
        names += ["attack40~b", "attack40~b/spot"]
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {(s, n): pool.submit(condition, n, s, base) for s in seeds for n in names}
        done = {k: f.result() for k, f in futures.items()}
    reference = {}
    for s in seeds:
        stored = home() / "results" / f"seed{s}_twin.json"
        reference[s] = json.loads(stored.read_text(encoding="utf-8"))["mean_delay_s"]
    report: dict[str, Any] = {"experiment": "signal_corroboration", "scenario": asdict(base), "seeds": list(seeds),
                              "settings": {label: setting(label, 1) for label in labels}, "conditions": {}}
    for name in names:
        rows = [done[s, name] for s in seeds]
        delay = np.array([r["mean_delay_s"] for r in rows])
        added = delay - np.array([reference[s] for s in seeds])
        item = report["conditions"][name] = {
            "mean_delay_s": float(delay.mean()), "runs": delay.tolist(), "added_runs": added.tolist(),
            "added_to_twin_s": float(added.mean()), "added_sd_s": float(added.std(ddof=1)) if len(added) > 1 else 0.0,
            "unfinished": float(np.mean([r["unfinished"] for r in rows])),
            "teleports": float(np.mean([r["teleports"] for r in rows]))}
        if "response" in rows[0]:
            item["response"] = {k: float(np.mean([r["response"][k] for r in rows])) for k in rows[0]["response"]}
    output = Path(args.output or f"results/ml/signal-corroboration{'-coverage' if args.coverage else ''}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
