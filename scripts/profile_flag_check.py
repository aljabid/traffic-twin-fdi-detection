from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smart_city_security.integration.avds_experiment import _parse_dataset
from smart_city_security.integration.hybrid_plus import run_unit
from smart_city_security.iot_sim import device_profiles
from smart_city_security.iot_sim.adversary import (
    NOVEL_ATTACKS,
    NOVEL_ATTACKS_2,
    REHEARSAL_ATTACKS,
)

ALL_ATTACKS = (*REHEARSAL_ATTACKS, *NOVEL_ATTACKS, *NOVEL_ATTACKS_2)


def task(job: tuple[str, int, bool]) -> dict[str, Any]:
    name, seed, removed = job
    if removed:
        for key, p in list(device_profiles.DEFAULT_PROFILES.items()):
            device_profiles.DEFAULT_PROFILES[key] = device_profiles.DeviceProfile(
                p.device_type, 0.0, 1e9, p.typical_occupancy, p.publish_rate_hz)
    stream = _parse_dataset(name, 40_000).telemetry
    unit = run_unit(stream, seed=seed, attacks=ALL_ATTACKS, detectors=("hybrid_plus", "forest"))
    return {"dataset": name, "seed": seed, "flag_removed": removed, "worst_case_f1": {
        d: fmean(a["worst_case"] for a in scores.values()) for d, scores in unit["scores"].items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["sumo", "ngsim", "pneuma"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", default="results/ml/profile-flag-check.json")
    args = parser.parse_args()
    jobs = [(d, s, r) for d in args.datasets for s in args.seeds for r in (False, True)]
    with ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) as pool:
        rows = list(pool.map(task, jobs))
    Path(args.output).write_text(json.dumps({"experiment": "profile_flag_check", "units": rows}, indent=1), encoding="utf-8")
    for removed in (False, True):
        for d in ("hybrid_plus", "forest"):
            print(f"flag {'removed' if removed else 'as published':13s}{d:12s}"
                  f"{fmean(r['worst_case_f1'][d] for r in rows if r['flag_removed'] is removed):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
