from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smart_city_security.digital_twin import TrafficDigitalTwin
from smart_city_security.integration.avds_experiment import _parse_dataset, _split
from smart_city_security.integration.avds_full import _inner_attack_features
from smart_city_security.integration.fleet_scenario import (
    FleetConfig,
    SensorModel,
    load_or_create,
    to_telemetry,
)
from smart_city_security.integration.hybrid_plus import HybridPlus, PlausibleForest
from smart_city_security.integration.real_data_experiment import (
    _train_features,
    fit_detector,
)
from smart_city_security.integration.response_scores import build_run, fit
from smart_city_security.iot_sim.adversary import REHEARSAL_ATTACKS
from smart_city_security.ml_detection import FeatureBuilder

SHARES = (0.05, 0.01)
FLEET_SETTINGS = {"none": 0.0, "4 m": 4.0, "8 m": 8.0, "12 m": 12.0, "16 m": 16.0}


def clustering(messages: list[Any], scores: np.ndarray) -> dict[str, Any]:
    by_device: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for m, s in zip(messages, scores, strict=True):
        by_device[m.device_id].append((m.timestamp, float(s)))
    hours = sum(v[-1][0] - v[0][0] for v in by_device.values()) / 3600.0
    out: dict[str, Any] = {"devices": len(by_device), "device_hours": hours}
    for share in SHARES:
        threshold = np.quantile(scores, 1.0 - share)
        first = both = events = 0
        for values in by_device.values():
            flags = np.array([v >= threshold for _, v in values])
            first += int(flags[:-1].sum())
            both += int((flags[:-1] & flags[1:]).sum())
            if len(flags) >= 5:
                alarm = np.convolve(flags, np.ones(5), "valid") >= 3
                events += int(alarm[0]) + int((alarm[1:] & ~alarm[:-1]).sum())
        out[f"share_{share}"] = {
            "flagged": float(np.mean(scores >= threshold)),
            "flag_follows_flag": both / max(1, first),
            "three_of_five_per_device_hour": events / hours,
        }
    return out


def recorded(name: str) -> dict[str, Any]:
    stream = _parse_dataset(name, 40_000).telemetry
    inner, _, train, test = _split(stream, 0.45, 0.6)
    full = _train_features(inner, twin_window=8, include_divergence=True)
    base = _train_features(inner, twin_window=8, include_divergence=False)
    attacks = np.vstack([_inner_attack_features(inner, a, 4, 0.6) for a in REHEARSAL_ATTACKS])
    lof, _ = fit_detector(inner, model="lof", include_divergence=False, contamination=0.01, seed=4, calibrate=False)
    detector = HybridPlus(PlausibleForest(full, attacks, 4), lof, full, base.shape[1])
    twin, builder = TrafficDigitalTwin(8), FeatureBuilder(True)
    for m in train:
        builder.build(m, twin.observe(m))
    rows = np.vstack([builder.build(m, twin.observe(m)).values for m in test])
    return clustering(test, detector.predict(rows)[1])


def simulated(sigma: float) -> dict[str, Any]:
    sensors = SensorModel(urban_sigma_m=sigma)
    detector = fit(to_telemetry(load_or_create(FleetConfig(seed=1), sensors=sensors)), 1)
    run = build_run(to_telemetry(load_or_create(FleetConfig(seed=2), sensors=sensors))[:120_000])
    return clustering(run.messages, detector.predict(run.features)[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", default="results/ml/fleet-alarm-clustering.json")
    args = parser.parse_args()
    report: dict[str, Any] = {"experiment": "fleet_alarm_clustering", "generated_at": datetime.now(UTC).isoformat()}
    with ProcessPoolExecutor(args.jobs) as pool:
        real = {name: pool.submit(recorded, name) for name in ("sumo", "ngsim", "pneuma")}
        fleet = {name: pool.submit(simulated, sigma) for name, sigma in FLEET_SETTINGS.items()}
        report["recorded"] = {k: v.result() for k, v in real.items()}
        report["fleet_urban_error"] = {k: v.result() for k, v in fleet.items()}
    Path(args.output).write_text(json.dumps(report, indent=1), encoding="utf-8")
    for group in ("recorded", "fleet_urban_error"):
        for name, row in report[group].items():
            print(f"{group:18s}{name:8s}" + "".join(
                f"  {share:.0%}: follows {row[f'share_{share}']['flag_follows_flag']:.3f}, "
                f"3-of-5 per hour {row[f'share_{share}']['three_of_five_per_device_hour']:.2f}" for share in SHARES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
