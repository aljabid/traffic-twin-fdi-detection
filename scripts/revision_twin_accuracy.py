from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_city_security.digital_twin import TrafficDigitalTwin
from smart_city_security.digital_twin.kalman_twin import KalmanTrafficTwin
from smart_city_security.digital_twin.motion_twin import CHANNELS, _track, calibrate
from smart_city_security.evaluation.independent_streams import STREAMS, load

TEST_SHARE = 0.4


def stream_errors(name: str) -> dict[str, float]:
    messages = sorted(load(name), key=lambda m: (m.timestamp, m.message_id))
    cut = int(len(messages) * (1 - TEST_SHARE))
    noise = calibrate(messages[:cut])
    window, kalman = TrafficDigitalTwin(8), KalmanTrafficTwin()
    tracks: dict[str, dict] = {}
    previous: dict[str, object] = {}
    errors: dict[str, list[float]] = defaultdict(list)
    for i, m in enumerate(messages):
        scored = i >= cut
        for label, twin in (("window", window), ("kalman", kalman)):
            state = twin.observe(m)
            if scored:
                errors[f"{label}_speed"].append(abs(m.speed - state.predicted_speed))
                errors[f"{label}_occupancy"].append(abs(m.occupancy - state.predicted_occupancy))
        own = tracks.get(m.device_id)
        if own is None:
            tracks[m.device_id] = {c: _track(c)(getattr(m, c), m.timestamp, noise[c]) for c in CHANNELS}
        else:
            before = previous[m.device_id]
            for c in CHANNELS:
                expected, _ = own[c].predict(m.timestamp, noise[c])
                if scored:
                    errors[f"calibrated_{c}"].append(abs(getattr(m, c) - expected))
                    errors[f"previous_{c}"].append(abs(getattr(m, c) - getattr(before, c)))
                own[c].update(getattr(m, c), m.timestamp, noise[c])
        previous[m.device_id] = m
    out = {k: float(np.mean(v)) for k, v in sorted(errors.items())}
    out["mean_speed"] = float(np.mean([m.speed for m in messages[cut:]]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ml" / "revision-twin-accuracy-round2.json")
    args = parser.parse_args()
    per_stream = {}
    for name in STREAMS:
        per_stream[name] = stream_errors(name)
        print(name, {k: round(v, 3) for k, v in per_stream[name].items()}, flush=True)
    by_source = {}
    for source in ("sumo", "ngsim", "pneuma"):
        rows = [v for k, v in per_stream.items() if k.startswith(source)]
        by_source[source] = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}
    args.output.write_text(json.dumps({"by_source": by_source, "per_stream": per_stream}, indent=1), encoding="utf-8")
    print(json.dumps(by_source, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
