from __future__ import annotations

import csv
import pickle
from collections import defaultdict
from pathlib import Path

from smart_city_security.evaluation.real_datasets import (
    data_root,
    ngsim_rows_to_telemetry,
    pneuma_lines_to_telemetry,
    sumo_fcd_rows_to_telemetry,
)
from smart_city_security.schemas import Telemetry

MAX_MESSAGES = 40_000
SUMO_SEEDS = {f"sumo-{i}": 100 + i for i in range(1, 11)}
PNEUMA_SESSIONS = {f"pneuma-{i}": name for i, name in enumerate((
    "20181024_d1_0830_0900", "20181029_d2_0900_0930", "20181030_d3_0930_1000", "20181101_d4_1000_1030",
    "20181024_d5_1030_1100", "20181029_d6_0830_0900", "20181030_d7_0900_0930", "20181101_d8_0930_1000",
    "20181024_d9_1000_1030", "20181029_d10_1000_1030"), start=1)}
NGSIM = tuple(f"ngsim-{i}" for i in range(1, 7))
STREAMS = (*SUMO_SEEDS, *NGSIM, *PNEUMA_SESSIONS)


def _ordered(messages: list[Telemetry]) -> list[Telemetry]:
    return sorted(messages, key=lambda m: (m.timestamp, m.device_id, m.sequence_number))


def _sumo(seed: int, folder: Path) -> list[Telemetry]:
    from smart_city_security.integration.sumo_scenario import build_scenario, run_simulation

    table = folder / "fcd.csv"
    if not table.exists():
        config = build_scenario(folder, seed=seed, vehicles_per_hour=1100, duration_s=2400)
        run_simulation(config, table, duration_s=2400)
    with table.open(newline="", encoding="utf-8") as handle:
        return list(sumo_fcd_rows_to_telemetry(csv.DictReader(handle)))


def recordings(rows: list[dict[str, str]]) -> dict[tuple[str, int], list[dict[str, str]]]:
    out: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        out[row["location"], int(row["global_time"]) - 100 * int(row["frame_id"])].append(row)
    return dict(out)


def _ngsim() -> list[list[Telemetry]]:
    with (data_root() / "ngsim" / "ngsim_full.csv").open(newline="", encoding="utf-8") as handle:
        parts = recordings([r for r in csv.DictReader(handle) if r["location"] in ("lankershim", "peachtree")])
    streams = []
    for (site, _), rows in sorted(parts.items(), key=lambda item: (item[0][0] != "peachtree", item[0][1])):
        rows.sort(key=lambda r: (int(r["vehicle_id"]), int(r["frame_id"])))
        messages = _ordered(list(ngsim_rows_to_telemetry(rows)))
        half = len(messages) // 2
        streams.extend([messages] if site == "peachtree" else [messages[:half], messages[half:]])
    return streams


def load(name: str) -> list[Telemetry]:
    if name not in STREAMS:
        raise ValueError(f"unknown stream: {name}")
    folder = data_root() / "revision" / "streams"
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / f"{name}.pkl"
    if not cache.exists():
        if name in SUMO_SEEDS:
            made = {name: _ordered(_sumo(SUMO_SEEDS[name], folder / name))}
        elif name in PNEUMA_SESSIONS:
            session = data_root() / "pneuma" / "extracted" / "pNEUMA_dataset" / f"{PNEUMA_SESSIONS[name]}.csv"
            with session.open(encoding="utf-8") as handle:
                made = {name: _ordered(list(pneuma_lines_to_telemetry(handle)))}
        else:
            made = dict(zip(NGSIM, _ngsim(), strict=True))
        for key, stream in made.items():
            partial = folder / f"{key}.tmp"
            partial.write_bytes(pickle.dumps(stream[:MAX_MESSAGES]))
            partial.replace(folder / f"{key}.pkl")
    messages: list[Telemetry] = pickle.loads(cache.read_bytes())
    return messages


def describe(messages: list[Telemetry]) -> dict[str, float]:
    last: dict[str, Telemetry] = {}
    jumps = 0
    for m in messages:
        before = last.get(m.device_id)
        if before is not None:
            step = m.timestamp - before.timestamp
            jumps += abs(abs(m.position - before.position) - m.speed / 3.6 * step) > 250
        last[m.device_id] = m
    return {"messages": len(messages), "vehicles": len(last),
            "minutes": round((messages[-1].timestamp - messages[0].timestamp) / 60, 1),
            "places": len({m.intersection_id for m in messages}), "jumps": jumps}


if __name__ == "__main__":
    for name in STREAMS:
        print(name, describe(load(name)), flush=True)
