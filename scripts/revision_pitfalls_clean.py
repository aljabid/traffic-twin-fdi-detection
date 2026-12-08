from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from smart_city_security.evaluation.independent_streams import NGSIM, load
from smart_city_security.integration.avds_experiment import _split
from smart_city_security.integration.network_impairment import _evaluate
from smart_city_security.integration.real_data_experiment import (
    DEFAULT_MODELS,
    _temporal_split,
    _train_features,
    evaluate_once,
    fit_detector,
)
from smart_city_security.integration.supervised_baseline import TARGET_FPR, SupervisedDetector, _attack_features
from smart_city_security.iot_sim.adversary import REHEARSAL_ATTACKS

ORDER_ATTACKS = ("congestion_spoof", "replay_stale")


def ordering(stream_name: str, model: str, seed: int) -> dict[str, Any]:
    train, test = _temporal_split(load(stream_name), 0.6)
    detector, _ = fit_detector(train, model=model, include_divergence=False, contamination=0.05,
                               seed=seed, calibrate=True)
    out: dict[str, Any] = {"task": "ordering", "stream": stream_name, "model": model, "seed": seed}
    for preset in ("ideal", "hrllc"):
        row = {}
        for attack in ORDER_ATTACKS:
            f1 = {mode: _evaluate(detector, train, test, divergence=False, attack=attack,
                                  adaptive=mode == "adaptive", preset=preset, seed=seed)["f1"]
                  for mode in ("static", "adaptive")}
            row[attack] = {**f1, "worst_case": min(f1.values())}
        out[preset] = row
    return out


def masking(stream_name: str, seed: int) -> dict[str, Any]:
    inner, validation, train, test = _split(load(stream_name), 0.45, 0.6)
    benign = _train_features(inner, twin_window=8, include_divergence=True)
    attacks = list(REHEARSAL_ATTACKS)
    rows = np.vstack([_attack_features(inner, validation, a, seed, 0.6) for a in attacks])
    detector = SupervisedDetector(benign, rows, seed)
    out: dict[str, Any] = {"task": "masking", "stream": stream_name, "seed": seed}
    for search in ("gradient", "grid"):
        out[search] = {a: evaluate_once(train, test, model="supervised_rf", include_divergence=True,
                                        contamination=TARGET_FPR, attack_name=a, strength=0.6, adaptive=True,
                                        seed=seed, calibrate=True, fitted=(detector, TARGET_FPR),
                                        attack_mode="replace", attacker_search=search)["f1"]
                       for a in attacks}
    return out


def _task(job: tuple) -> dict[str, Any]:
    return ordering(*job[1:]) if job[0] == "ordering" else masking(*job[1:])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/ml/pitfalls-clean-ngsim.json"))
    args = parser.parse_args(argv)
    for name in NGSIM:
        load(name)
    jobs = [("masking", s, seed) for s in NGSIM for seed in args.seeds]
    jobs += [("ordering", s, m, seed) for s in NGSIM for m in DEFAULT_MODELS for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        units = []
        for unit in pool.map(_task, jobs):
            units.append(unit)
            print(unit["task"], unit["stream"], unit.get("model", ""), unit["seed"], flush=True)
    report = {"experiment": "pitfalls_clean_ngsim", "generated_at": datetime.now(UTC).isoformat(),
              "streams": list(NGSIM), "seeds": args.seeds, "models": list(DEFAULT_MODELS),
              "order_attacks": list(ORDER_ATTACKS), "rehearsal_attacks": list(REHEARSAL_ATTACKS), "units": units}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
