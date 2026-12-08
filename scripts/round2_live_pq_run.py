from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "results" / "hardware"
sys.path.insert(0, str(ROOT / "src"))

SETUP = ("ESP32-WROOM-32 DevKit (CP2102) runs firmware/pq_session_esp32; TX2/GPIO17 -> Mega RX1 pin 19 + GND; "
         "Mega runs sensor_node_mac -DSESSION_KEY_UART -DSPOOF_ID=\"B1\"; object static (wall/book ~109 cm), "
         "schedule 0:30,1:30,0:30,2:30,0:30,4:30, model hybrid_plus_v2.pkl")


def summarise(keys: Path | None) -> dict:
    with open(HW / "live_pq_1.csv", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if len(r) == 6]
    with open(HW / "live_pq_1_raw.txt", encoding="utf-8") as f:
        raw = [line.strip() for line in f]
    tagged = [line for line in raw if line.startswith("T,")]
    counters = [int(line.split(",")[9]) for line in tagged]
    tag_us = np.array([int(line.split(",")[1]) for line in raw if line.startswith("# mac_us")])
    authentic = [r for r in rows if "-A1-" in r[0]]
    spoofed = [r for r in rows if "-B1-" in r[0]]
    accepted = [r for r in rows if r[4] == "ok"]
    verify = np.array([float(r[5]) for r in rows])
    scoring = np.array([float(r[3]) for r in accepted])

    def alarms(code: int) -> list[int]:
        return [int(r[2]) for r in accepted if int(r[1]) == code]

    benign = alarms(0)
    out = {
        "run": "live_pq_1 (paper: run 6)", "date": "2026-12-06", "setup": SETUP,
        "handshake": json.loads((HW / "live_pq_1.session.json").read_text(encoding="utf-8")),
        "messages": len(rows), "session_counter": [min(counters), max(counters)],
        "counter_gaps": sum(1 for a, b in pairwise(counters) if b != a + 1),
        "authentic_accepted": sum(1 for r in authentic if r[4] == "ok"),
        "authentic_refused": sum(1 for r in authentic if r[4] != "ok"),
        "identity_spoof_B1_refused_bad_tag": sum(1 for r in spoofed if r[4] == "bad tag"),
        "identity_spoof_accepted": sum(1 for r in spoofed if r[4] == "ok"),
    }
    if keys is not None:
        from smart_city_security.hardware.serial_bridge import Authenticator

        preloaded = Authenticator.from_file(keys)
        out["authentic_lines_verifying_under_preloaded_key"] = sum(
            1 for line in tagged if line.startswith("T,A1,") and preloaded.check(line)[0] == "ok")
    out["verify_ms_median_p95"] = [round(float(np.median(verify)), 3), round(float(np.quantile(verify, .95)), 3)]
    out["scoring_ms_median_p95"] = [round(float(np.median(scoring)), 1), round(float(np.quantile(scoring, .95)), 1)]
    out["node_tag_us"] = {"n": len(tag_us), "median": int(np.median(tag_us)), "min": int(tag_us.min()),
                          "max": int(tag_us.max())}
    out["detection_not_reported_static_object"] = {"benign_rate": f"{sum(benign)}/{len(benign)}",
                                                   "congestion": round(float(np.mean(alarms(1))), 3),
                                                   "clear_road": round(float(np.mean(alarms(2))), 3)}
    with open(HW / "pq_handshake_esp32_devkit.jsonl", encoding="utf-8") as f:
        bench = [json.loads(line) for line in f if line.strip()]
    v = {k: np.array([h[k] for h in bench]) for k in ("encapsulation_ms", "signing_ms", "host_ms", "total_ms")}
    out[f"bench_handshakes_{len(bench)}"] = (
        f"results/hardware/pq_handshake_esp32_devkit.jsonl: encaps median {np.median(v['encapsulation_ms']):.1f} ms, "
        f"sign median {np.median(v['signing_ms']):.1f} ms p99 {np.quantile(v['signing_ms'], .99):.1f} ms "
        f"max {v['signing_ms'].max():.1f}, host {np.median(v['host_ms']):.1f} ms, "
        f"total median {np.median(v['total_ms']):.1f} ms (serial transfer dominates)")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keys", type=Path, help="device keys (JSON) as given to serial_bridge --keys")
    parser.add_argument("--output", type=Path, default=HW / "live-pq-run.json")
    args = parser.parse_args(argv)
    out = summarise(args.keys)
    args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
