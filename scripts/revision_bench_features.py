from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_city_security.hardware.serial_bridge import readings
from smart_city_security.integration.real_data_experiment import _train_features, load_dataset
from smart_city_security.integration.sota_baselines import plausibility
from smart_city_security.iot_sim.adversary import ATTACKS, AdversarialCampaign

QS = (0.5, 0.9, 0.95, 0.99)


def plaus(stream: list) -> np.ndarray:
    x = plausibility(_train_features(stream, twin_window=8, include_divergence=False))
    return np.column_stack([x[:, -2], np.abs(x[:, -1])])


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {f"q{int(q * 100)}": round(float(np.quantile(values, q)), 4) for q in QS}


def describe(stream: list, seed: int = 4) -> dict:
    benign = plaus(stream)
    campaign = AdversarialCampaign(seed).run(list(stream), attack=ATTACKS["congestion_spoof"], attack_ratio=0.15,
                                             strength=0.6, mode="replace")
    attacked_ids = {mid for mid, gt in campaign.labels.items() if gt.is_attack}
    attacked = plaus(campaign.messages)
    mask = np.asarray([m.message_id in attacked_ids for m in campaign.messages])
    return {
        "movement_m": {"benign": quantiles(benign[:, 0]), "congestion_spoof": quantiles(attacked[mask, 0])},
        "accel_kmh_per_s": {"benign": quantiles(benign[:, 1]), "congestion_spoof": quantiles(attacked[mask, 1])},
        "dt_s_median": round(float(np.median(_train_features(stream, twin_window=8,
                                                              include_divergence=False)[:, 4])), 3),
    }


def size(stream: list) -> dict:
    ts = [m.timestamp for m in stream]
    return {"messages": len(stream), "devices": len({m.device_id for m in stream}),
            "duration_min": round((max(ts) - min(ts)) / 60, 1),
            "intersections_or_zones": len({m.intersection_id for m in stream})}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ml" / "revision-bench-features.json")
    args = parser.parse_args()
    out: dict = {"sizes": {}, "features": {}}
    for name in ("sumo", "ngsim", "pneuma"):
        full = load_dataset(name, max_messages=10**9).telemetry
        capped = full[:40_000]
        out["sizes"][name] = {"full": size(full), "used": size(capped)}
        out["features"][name] = describe(capped)
        print(name, out["sizes"][name], flush=True)
    bench_path = ROOT / "results" / "hardware" / "recording_occ.csv"
    with bench_path.open(encoding="utf-8") as handle:
        bench = [r.telemetry for r in readings(handle, clock="millis") if r.attack == 0]
    out["sizes"]["bench"] = {"used": size(bench)}
    out["features"]["bench"] = describe(bench)
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["features"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
