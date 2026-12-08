from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "results" / "hardware"
sys.path.insert(0, str(ROOT / "src"))

from smart_city_security.hardware.serial_bridge import Authenticator


def authentic(run: str) -> list[str]:
    with open(HW / f"{run}_raw.txt", encoding="utf-8") as f:
        return [line.strip() for line in f if line.startswith("T,A1,")]


def changed(line: str, field: int, value: str) -> str:
    parts = line.split(",")
    parts[field] = value
    return ",".join(parts)


def outcomes(auth: Authenticator, lines: list[str]) -> dict[str, int]:
    return dict(Counter(auth.check(line)[0] for line in lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keys", type=Path, default=ROOT / "configs" / "bench_node_keys.json")
    parser.add_argument("--output", type=Path, default=HW / "tag-checks.json")
    args = parser.parse_args(argv)
    run4 = authentic("live_mac_3")
    first = Authenticator.from_file(args.keys)
    out = {"run 4 (live_mac_3)": {
        "lines": len(run4),
        "as received": outcomes(first, run4),
        "replayed unchanged": outcomes(first, run4),
        "speed raised by 1 km/h": outcomes(Authenticator.from_file(args.keys),
                                           [changed(x, 5, "%.3f" % (float(x.split(",")[5]) + 1.0)) for x in run4]),
        "relabelled as B1": outcomes(Authenticator.from_file(args.keys), [changed(x, 1, "B1") for x in run4]),
    }}
    later = Authenticator.from_file(args.keys)
    run5, run3 = authentic("live_mac_4"), authentic("live_mac_2")
    out["run 3 (live_mac_2) after run 5 (live_mac_4)"] = {
        "lines": len(run3),
        "run 5 as received": outcomes(later, run5),
        "run 3 replayed": outcomes(later, run3),
    }
    args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
