from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "results" / "hardware"
sys.path.insert(0, str(ROOT / "scripts"))

from revision_bench_replay import CODES, block_ci, persistence_rate

RUNS = ("live_mac_2", "live_mac_3", "live_mac_4")


def summarise() -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for name in RUNS:
        with open(HW / f"{name}.csv", encoding="utf-8") as f:
            rows = [r for r in csv.reader(f) if len(r) == 6 and r[1].lstrip("-").isdigit()]
        codes = np.array([int(r[1]) for r in rows])
        alarms = np.array([int(r[2]) for r in rows]).astype(bool)
        scoring = np.array([float(r[3]) for r in rows if r[4] == "ok"])
        verify = np.array([float(r[5]) for r in rows])
        run = {}
        for code, label in CODES.items():
            a = alarms[codes == code]
            if len(a):
                run[label] = {"messages": len(a), "rate": round(float(a.mean()), 4), "ci95": block_ci(a, rng)}
        run["benign_3_of_5"] = round(persistence_rate(alarms[codes == 0]), 4)
        run["auth"] = {s: int(sum(1 for r in rows if r[4] == s)) for s in sorted({r[4] for r in rows})}
        run["scoring_ms_median_p95"] = [round(float(np.median(scoring)), 1), round(float(np.quantile(scoring, .95)), 1)]
        run["verify_ms_median"] = round(float(np.median(verify)), 3)
        out[name] = run
    tag_us = []
    for name in RUNS:
        with open(HW / f"{name}_raw.txt", encoding="utf-8") as f:
            tag_us += [int(line.split(",")[1]) for line in f if line.startswith("# mac_us")]
    us = np.array(tag_us)
    out["board_tag_us"] = {"n": len(us), "median": int(np.median(us)), "min": int(us.min()), "max": int(us.max())}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=HW / "live-mac-runs.json")
    args = parser.parse_args(argv)
    out = summarise()
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
