from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_city_security.digital_twin.kalman_twin import make_twin
from smart_city_security.integration.real_data_experiment import load_dataset
from smart_city_security.schemas import Telemetry

TRAIN_SHARE = 0.6


def twin_error(stream: Sequence[Telemetry], kind: str, split: int) -> dict[str, float]:
    twin = make_twin(kind, 8)
    for message in stream[:split]:
        twin.observe(message)
    speed, occupancy = [], []
    for message in stream[split:]:
        state = twin.observe(message)
        speed.append(abs(state.predicted_speed - message.speed))
        occupancy.append(abs(state.predicted_occupancy - message.occupancy))
    return {"speed_mae_kmh": round(float(np.mean(speed)), 2), "occupancy_mae": round(float(np.mean(occupancy)), 3)}


def previous_report_error(stream: Sequence[Telemetry], split: int) -> dict[str, float]:
    previous: dict[str, Telemetry] = {}
    speed, occupancy = [], []
    for i, message in enumerate(stream):
        if i >= split and message.device_id in previous:
            speed.append(abs(previous[message.device_id].speed - message.speed))
            occupancy.append(abs(previous[message.device_id].occupancy - message.occupancy))
        previous[message.device_id] = message
    return {"speed_mae_kmh": round(float(np.mean(speed)), 2), "occupancy_mae": round(float(np.mean(occupancy)), 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ml" / "revision-twin-accuracy.json")
    args = parser.parse_args()
    out = {}
    for name in ("sumo", "ngsim", "pneuma"):
        stream = load_dataset(name).telemetry
        split = int(len(stream) * TRAIN_SHARE)
        result = {kind: twin_error(stream, kind, split) for kind in ("window", "kalman")}
        result["last_value_same_vehicle"] = previous_report_error(stream, split)
        result["speed_mean_kmh"] = round(float(np.mean([m.speed for m in stream[split:]])), 1)
        out[name] = result
        print(name, result)
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
