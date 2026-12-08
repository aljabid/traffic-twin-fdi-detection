from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from revision_bench_features import describe, plaus, quantiles

from smart_city_security.evaluation.independent_streams import load
from smart_city_security.hardware.serial_bridge import Authenticator, readings

RUNS = ("live_mac_2", "live_mac_3", "live_mac_4")


def genuine_lines(keys: Path | None) -> list[str]:
    auth = Authenticator.from_file(keys) if keys is not None else None
    lines = []
    for run in RUNS:
        with open(ROOT / "results" / "hardware" / f"{run}_raw.txt", encoding="utf-8") as f:
            for line in f:
                if not line.startswith("T,A1,"):
                    continue
                if auth is None:
                    lines.append(",".join(line.strip().rpartition(",")[0].split(",")[:-2]) + "\n")
                    continue
                status, plain = auth.check(line)
                if status == "ok":
                    lines.append(plain + "\n")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keys", type=Path, help="device keys (JSON) as given to serial_bridge --keys")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ml" / "revision-features-round2.json")
    args = parser.parse_args(argv)
    out = {}
    for name in ("ngsim-1", "ngsim-2"):
        out[name] = describe(load(name))
        print(name, json.dumps(out[name]), flush=True)
    genuine = [r.telemetry for r in readings(genuine_lines(args.keys), clock="millis") if r.attack == 0]
    x = plaus(genuine)
    out["bench_mac_runs_genuine"] = {"messages": len(genuine), "movement_m": quantiles(x[:, 0]),
                                     "accel_kmh_per_s": quantiles(x[:, 1]),
                                     "speed_kmh": quantiles(np.abs(np.array([m.speed for m in genuine])))}
    print(json.dumps(out["bench_mac_runs_genuine"], indent=1))
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
