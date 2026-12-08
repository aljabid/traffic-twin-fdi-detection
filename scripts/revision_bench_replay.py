from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_city_security.hardware.serial_bridge import LiveScorer, fit, readings

HW = ROOT / "results" / "hardware"
CODES = {0: "benign", 1: "congestion_spoof", 2: "clear_road_spoof", 4: "identity_spoof"}
WINDOW = 150
BLOCK = 10


def firmware_attack(m, code: int):
    if code == 1:
        return dataclasses.replace(m, speed=round(m.speed * 0.2, 4), occupancy=min(1.0, m.occupancy + 0.45))
    if code == 2:
        return dataclasses.replace(m, speed=round(m.speed + 3.0, 4), occupancy=max(0.0, m.occupancy - 0.35))
    if code == 4:
        return dataclasses.replace(m, device_id="node-FAKE")
    return m


def block_ci(alarms: np.ndarray, rng: np.random.Generator, n: int = 5000) -> list[float]:
    if len(alarms) == 0:
        return [float("nan"), float("nan")]
    blocks = [alarms[i:i + BLOCK] for i in range(0, len(alarms), BLOCK)]
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(blocks), len(blocks))
        means.append(np.concatenate([blocks[i] for i in pick]).mean())
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def persistence_rate(benign_alarms: np.ndarray, k: int = 3, n: int = 5) -> float:
    window = np.convolve(benign_alarms.astype(float), np.ones(n), "valid") >= k
    return float(window.mean()) if len(window) else 0.0


def live_runs(rng: np.random.Generator) -> dict:
    out = {}
    for name in ("live_2", "live_3"):
        with (HW / f"{name}.csv").open(encoding="utf-8") as handle:
            rows = [r for r in csv.reader(handle) if r and not r[0].startswith("#")]
        codes = np.array([int(r[1]) for r in rows])
        alarms = np.array([int(r[2]) for r in rows]).astype(bool)
        run = {}
        for code, label in CODES.items():
            a = alarms[codes == code]
            run[label] = {"messages": int(len(a)), "rate": round(float(a.mean()), 4), "ci95": block_ci(a, rng)}
        benign = codes == 0
        run["benign_3_of_5"] = round(persistence_rate(alarms[benign]), 4)
        out[name] = run
    return out


def session(name: str) -> list:
    with (HW / f"{name}.csv").open(encoding="utf-8") as handle:
        return [r.telemetry for r in readings(handle, clock="millis") if r.attack == 0]


def replay_once(train: list, test: list, seed: int, rng: np.random.Generator) -> dict:
    scorer = LiveScorer(fit(train, seed=seed))
    n = len(test)
    slots = n // WINDOW
    chosen = sorted(rng.choice(np.arange(1, slots, 2), 3, replace=False))
    order = rng.permutation([1, 2, 4])
    codes = np.zeros(n, int)
    for slot, code in zip(chosen, order, strict=True):
        codes[slot * WINDOW:(slot + 1) * WINDOW] = code
    alarms = np.array([scorer.score(firmware_attack(m, int(c))) for m, c in zip(test, codes, strict=True)])
    res = {CODES[c]: float(alarms[codes == c].mean()) for c in CODES}
    res["benign_3_of_5"] = persistence_rate(alarms[codes == 0])
    for c in (1, 2, 4):
        start = int(np.argmax(codes == c))
        res[f"{CODES[c]}_first_flagged"] = bool(alarms[start])
    return res


def summarise(runs: list[dict]) -> dict:
    out = {}
    for key in runs[0]:
        values = np.array([r[key] for r in runs], float)
        out[key] = {"mean": round(float(values.mean()), 4),
                    "range95": [round(float(np.quantile(values, 0.025)), 4),
                                round(float(np.quantile(values, 0.975)), 4)]}
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output", type=Path, default=HW / "revision-bench-replay.json")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    out: dict = {"live_runs": live_runs(rng), "replay": {}}
    sessions = {"session_3": session("benign_3"), "session_4": session("benign_4")}
    for train_name, test_name in (("session_3", "session_4"), ("session_4", "session_3")):
        runs = [replay_once(sessions[train_name], sessions[test_name], 4 + r, rng) for r in range(args.repeats)]
        out["replay"][f"train_{train_name}_test_{test_name}"] = {"repeats": len(runs), "summary": summarise(runs)}
        print(train_name, "->", test_name, json.dumps(out["replay"][f"train_{train_name}_test_{test_name}"]),
              flush=True)
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["live_runs"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
