from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from revision_bench_replay import HW, WINDOW, firmware_attack, session

from smart_city_security.digital_twin import TrafficDigitalTwin
from smart_city_security.hardware.serial_bridge import fit
from smart_city_security.ml_detection import FeatureBuilder

REHEARSED = ("congestion_spoof", "clear_road_spoof")
UNREHEARSED = ("stuck_at", "eventual_stop", "const_speed", "random_speed", "noise_injection", "position_spoof",
               "const_pos", "random_pos_offset", "time_shift", "backdate", "identity_spoof")
RESOLUTION = {"position": 0.02, "speed": 0.5, "occupancy": 0.05, "timestamp": 0.01}


def falsify(name: str, m, first, window: np.ndarray, message: np.ndarray):
    change = dataclasses.replace
    if name in REHEARSED or name == "identity_spoof":
        return firmware_attack(m, {"congestion_spoof": 1, "clear_road_spoof": 2, "identity_spoof": 4}[name])
    if name == "stuck_at":
        return change(m, position=first.position, speed=first.speed, occupancy=first.occupancy)
    if name == "eventual_stop":
        return change(m, position=first.position, speed=0.0)
    if name == "const_speed":
        return change(m, speed=round(10.0 * window[0], 4))
    if name == "random_speed":
        return change(m, speed=round(10.0 * message[0], 4))
    if name == "noise_injection":
        return change(m, speed=round(max(0.0, m.speed + 2.5 * (2 * message[0] - 1)), 4),
                      occupancy=round(min(1.0, max(0.0, m.occupancy + 0.4 * (2 * message[1] - 1))), 4))
    if name == "position_spoof":
        return change(m, position=round(m.position + 0.5, 4))
    if name == "const_pos":
        return change(m, position=round(2.0 * window[0], 4))
    if name == "random_pos_offset":
        return change(m, position=round(m.position + 0.3 * (2 * message[0] - 1), 4))
    return change(m, timestamp=m.timestamp + (1.0 if name == "time_shift" else -1.0))


def altered(a, b) -> bool:
    return a.device_id != b.device_id or any(abs(getattr(a, k) - getattr(b, k)) > v for k, v in RESOLUTION.items())


def noticed(flags: np.ndarray) -> bool:
    return bool((np.convolve(flags.astype(float), np.ones(5), "valid") >= 3).any())


def replay(model, test: list, names: list[str], rng: np.random.Generator) -> dict:
    slots = sorted(rng.choice(np.arange(1, len(test) // WINDOW, 2), len(names), replace=False))
    label, lie, sent = np.full(len(test), "", dtype=object), np.zeros(len(test), bool), list(test)
    for slot, name in zip(slots, names, strict=True):
        start, draws = slot * WINDOW, rng.random(3)
        for i in range(start, start + WINDOW):
            sent[i] = falsify(name, test[i], test[start], draws, rng.random(3))
            label[i], lie[i] = name, altered(sent[i], test[i])
    twin, builder = TrafficDigitalTwin(8), FeatureBuilder(True)
    for m in model["warm"]:
        builder.build(m, twin.observe(m))
    rows = np.vstack([builder.build(m, twin.observe(m)).values for m in sent])
    out = {}
    detector = model["detector"]
    for name, flags in (("hybrid_plus", detector.predict(rows)[0]), ("forest_plus", detector.forest.predict(rows)[0])):
        out[name] = {"benign": float(flags[label == ""].mean())}
        for attack in names:
            inside = label == attack
            if lie[inside].any():
                out[name][attack] = (float(flags[inside & lie].mean()), noticed(flags[inside]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output", type=Path, default=HW / "revision-bench-unrehearsed.json")
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    sessions = {"session_3": session("benign_3"), "session_4": session("benign_4")}
    values: dict = defaultdict(lambda: defaultdict(list))
    for train, test in (("session_3", "session_4"), ("session_4", "session_3")):
        for r in range(args.repeats):
            model = fit(sessions[train], seed=4 + r)
            names = list(rng.permutation([*REHEARSED, *UNREHEARSED]))
            for i in range(0, len(names), 4):
                for detector, results in replay(model, sessions[test], names[i: i + 4], rng).items():
                    for key, value in results.items():
                        values[detector][key].append(value)
            print(train, r, flush=True)
    report: dict = {"repeats_per_direction": args.repeats, "window_s": 15, "detectors": {}}
    for detector, results in values.items():
        block = report["detectors"][detector] = {"benign_false_alarms": round(float(np.mean(results["benign"])), 4)}
        for attack in (*REHEARSED, *UNREHEARSED):
            rate, hit = np.array(results[attack], float).T
            block[attack] = {"windows": len(rate), "messages_flagged": round(float(rate.mean()), 4),
                             "windows_noticed": round(float(hit.mean()), 4)}
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for detector, block in report["detectors"].items():
        print(detector, "benign", block["benign_false_alarms"])
        for attack in (*REHEARSED, *UNREHEARSED):
            print(f"   {attack:18s}", block[attack])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
