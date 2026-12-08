from __future__ import annotations

import argparse
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sumolib

from smart_city_security.evaluation.real_datasets import data_root
from smart_city_security.integration.sumo_scenario import (
    _BIN,
    _RANDOM_TRIPS,
    _SUMO_HOME,
    _TLS_STATE_TO_SIGNAL,
    _run,
)
from smart_city_security.schemas import Telemetry

SIGNALS = ("unknown", "red", "yellow", "green")
MAX_SPEED_KMH = 89.0


@dataclass(frozen=True, slots=True)
class FleetConfig:
    seed: int = 1
    fleet: int = 100
    duration_s: int = 3600
    warmup_s: int = 600
    grid: int = 4
    block_m: float = 300.0
    background_vph: int = 1500
    background_peak_vph: int = 3000


@dataclass(frozen=True, slots=True)
class SensorModel:

    position_sigma_m: float = 1.5
    position_correlation_s: float = 30.0
    position_white_m: float = 0.3
    speed_sigma_kmh: float = 1.0
    quality_spread: float = 0.4
    poor_roads: float = 0.15
    urban_sigma_m: float = 8.0
    urban_correlation_s: float = 8.0
    city_seed: int = 7


def build(config: FleetConfig, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    net = folder / "net.net.xml"
    _run([
        str(_BIN / "netgenerate"), "--grid", "--grid.number", str(config.grid),
        "--grid.length", str(config.block_m), "--grid.attach-length", "200",
        "--default.lanenumber", "2", "--default-junction-type", "traffic_light",
        "--tls.default-type", "static", "--no-turnarounds.except-deadend", "true",
        "--output-file", str(net),
    ])
    end = config.warmup_s + config.duration_s
    third = config.duration_s / 3
    cuts = (0.0, config.warmup_s + third, config.warmup_s + 2 * third, float(end))
    rates = (config.background_vph, config.background_peak_vph, config.background_vph)
    routes = []
    for part, (begin, stop, rate) in enumerate(zip(cuts, cuts[1:], rates, strict=False)):
        route = folder / f"background{part}.rou.xml"
        _run([
            sys.executable, str(_RANDOM_TRIPS), "-n", str(net),
            "-o", str(folder / f"background{part}.trips.xml"), "-r", str(route),
            "--seed", str(config.seed * 10 + part), "-b", f"{begin:.0f}", "-e", f"{stop:.0f}",
            "-p", f"{3600.0 / rate:.4f}", "--prefix", f"b{part}_", "--fringe-factor", "5",
            "--vehicle-class", "passenger", "--validate", "--trip-attributes", 'departLane="best"',
        ])
        routes.append(route.name)
    cfg = folder / "scenario.sumocfg"
    cfg.write_text(
        f"""<configuration>
  <input><net-file value="{net.name}"/><route-files value="{','.join(routes)}"/></input>
  <time><begin value="0"/><end value="{end}"/></time>
  <processing><time-to-teleport value="300"/></processing>
</configuration>
""",
        encoding="utf-8",
    )
    return cfg


def simulate(config: FleetConfig, folder: Path) -> dict[str, Any]:
    os.environ.setdefault("SUMO_HOME", str(_SUMO_HOME))
    try:
        import libsumo as sumo
    except ImportError:
        import traci as sumo

    cfg = build(config, folder)
    net = sumolib.net.readNet(str(folder / "net.net.xml"))
    edges = sorted(e.getID() for e in net.getEdges() if e.allows("passenger"))
    inner = [e for e in edges if net.getEdge(e).getFromNode().getType() != "dead_end"
             and net.getEdge(e).getToNode().getType() != "dead_end"]
    edge_index = {e: i for i, e in enumerate(edges)}
    rng = random.Random(config.seed)
    sumo.start([str(_BIN / "sumo"), "-c", str(cfg), "--step-length", "1", "--no-warnings", "true", "--no-step-log", "true",
                "--seed", str(config.seed)])
    columns: dict[str, list[float]] = {k: [] for k in ("time", "device", "distance", "speed", "edge",
                                                       "occupancy", "signal")}
    truth = np.full((config.duration_s, len(edges)), np.nan, dtype=np.float32)
    teleports = 0
    fleet = [f"fleet{i:03d}" for i in range(config.fleet)]
    last_edge: dict[str, int] = {}
    try:
        for name in fleet:
            start, stop = rng.sample(inner, 2)
            route = sumo.simulation.findRoute(start, stop)
            sumo.route.add(f"r_{name}", route.edges)
            sumo.vehicle.add(name, f"r_{name}", depart=str(rng.randrange(0, config.warmup_s // 2)))
        for step in range(config.warmup_s + config.duration_s):
            sumo.simulationStep()
            teleports += sumo.simulation.getStartingTeleportNumber()
            active = set(sumo.vehicle.getIDList())
            for name in fleet:
                if name in active:
                    route = sumo.vehicle.getRoute(name)
                    index = sumo.vehicle.getRouteIndex(name)
                    if 0 <= index >= len(route) - 2:
                        current = route[-1]
                        sumo.vehicle.changeTarget(name, rng.choice([e for e in inner if e != current]))
            t = step - config.warmup_s
            if t < 0:
                continue
            for i, edge in enumerate(edges):
                if sumo.edge.getLastStepVehicleNumber(edge):
                    truth[t, i] = sumo.edge.getLastStepMeanSpeed(edge) * 3.6
            for device, name in enumerate(fleet):
                if name not in active:
                    continue
                lane = sumo.vehicle.getLaneID(name)
                road = sumo.vehicle.getRoadID(name)
                if not lane or not road:
                    continue
                if road.startswith(":"):
                    index = last_edge.get(name, -1)
                else:
                    index = last_edge[name] = edge_index[road]
                if index < 0:
                    continue
                lights = sumo.vehicle.getNextTLS(name)
                signal = _TLS_STATE_TO_SIGNAL.get(str(lights[0][3]), "unknown") if lights else "unknown"
                columns["time"].append(t)
                columns["device"].append(device)
                columns["distance"].append(sumo.vehicle.getDistance(name))
                columns["speed"].append(sumo.vehicle.getSpeed(name) * 3.6)
                columns["edge"].append(index)
                columns["occupancy"].append(sumo.lane.getLastStepOccupancy(lane))
                columns["signal"].append(SIGNALS.index(signal))
    finally:
        sumo.close()
    out: dict[str, Any] = {k: np.asarray(v) for k, v in columns.items()}
    out["edges"], out["true_edge_speed"] = np.asarray(edges), truth
    out["teleports"] = np.asarray(teleports)
    return out


def add_measurement_error(data: dict[str, Any], seed: int, sensors: SensorModel | None = None) -> None:
    sensors = sensors or SensorModel()
    rng = np.random.default_rng(seed + 1_000_000)
    city = np.random.default_rng(sensors.city_seed)
    roads = len(data["edges"])
    poor = np.zeros(roads, dtype=bool)
    poor[city.choice(roads, round(sensors.poor_roads * roads), replace=False)] = True
    position, speed = np.zeros(len(data["time"])), np.zeros(len(data["time"]))
    for device in np.unique(data["device"]):
        rows = np.flatnonzero(data["device"] == device)
        n, quality = len(rows), float(np.exp(rng.normal(0.0, sensors.quality_spread)))
        open_sky = quality * sensors.position_sigma_m * _gauss_markov(rng, n, sensors.position_correlation_s)
        urban = sensors.urban_sigma_m * _gauss_markov(rng, n, sensors.urban_correlation_s)
        urban *= poor[data["edge"][rows].astype(int)]
        position[rows] = open_sky + urban + rng.normal(0.0, sensors.position_white_m, n)
        speed[rows] = rng.normal(0.0, quality * sensors.speed_sigma_kmh, n)
    data["reported_position"] = data["distance"] + position
    data["reported_speed"] = np.clip(data["speed"] + speed, 0.0, MAX_SPEED_KMH)


def _gauss_markov(rng: np.random.Generator, n: int, correlation_s: float) -> np.ndarray:
    keep = math.exp(-1.0 / correlation_s)
    steps = rng.normal(0.0, math.sqrt(1.0 - keep**2), n)
    out = np.empty(n)
    out[0] = rng.normal()
    for i in range(1, n):
        out[i] = keep * out[i - 1] + steps[i]
    return out


def to_telemetry(data: dict[str, Any], *, prefix: str = "fleet") -> list[Telemetry]:
    sequence: dict[int, int] = {}
    out = []
    for i in np.lexsort((data["device"], data["time"])):
        device = int(data["device"][i])
        sequence[device] = number = sequence.get(device, 0) + 1
        name = f"{prefix}-{device:03d}"
        out.append(Telemetry(
            device_id=name, timestamp=float(data["time"][i]),
            position=round(float(data["reported_position"][i]), 4),
            speed=round(float(data["reported_speed"][i]), 4),
            intersection_id=str(data["edges"][int(data["edge"][i])]),
            occupancy=round(float(np.clip(data["occupancy"][i], 0.0, 1.0)), 4),
            signal_state=SIGNALS[int(data["signal"][i])], sequence_number=number,
            message_id=f"{name}-{number:06d}", device_type="vehicle",
        ))
    return out


def load_or_create(config: FleetConfig, root: Path | None = None, sensors: SensorModel | None = None) -> dict[str, Any]:
    root = root or data_root() / "fleet"
    path = root / f"fleet_seed{config.seed}.npz"
    if path.exists():
        with np.load(path) as stored:
            data = {k: stored[k] for k in stored.files}
        if str(data.pop("config")) != repr(asdict(config)):
            raise ValueError(f"{path} was made with other settings")
    else:
        data = simulate(config, root / f"seed{config.seed}")
        np.savez_compressed(path, config=repr(asdict(config)), **data)
    add_measurement_error(data, config.seed, sensors)
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    args = parser.parse_args(argv)
    for seed in args.seeds:
        data = load_or_create(FleetConfig(seed=seed))
        devices, counts = np.unique(data["device"], return_counts=True)
        print(f"seed {seed}: {len(data['time'])} messages, {len(devices)} devices, "
              f"shortest stay {counts.min()} s, teleports {int(data['teleports'])}, "
              f"mean speed {data['speed'].mean():.1f} km/h, stopped {np.mean(data['speed'] < 1):.2f}, "
              f"occupancy {data['occupancy'].min():.2f}-{data['occupancy'].max():.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
