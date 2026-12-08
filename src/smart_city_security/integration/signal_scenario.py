from __future__ import annotations

import math
import os
import random
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import sumolib

from smart_city_security.digital_twin import TrafficDigitalTwin
from smart_city_security.integration.corroboration import Corroboration, CorroborationConfig
from smart_city_security.integration.fleet_scenario import (
    MAX_SPEED_KMH,
    SIGNALS,
    SensorModel,
    _gauss_markov,
)
from smart_city_security.integration.response_policy import WATCHED, Policy, Responder
from smart_city_security.integration.sumo_scenario import (
    _BIN,
    _SUMO_HOME,
    _run,
)
from smart_city_security.iot_sim.adversary import CLEAR_ROAD_SPOOF, CONGESTION_SPOOF
from smart_city_security.ml_detection import FeatureBuilder
from smart_city_security.schemas import Telemetry

GREEN_TOTAL_S = 84
MIN_GREEN_S = 15
TWIN_MEMORY_S = 300
PRIOR_CONGESTION = 0.5
FREE_FLOW_KMH = 50.0


class Scorer(Protocol):
    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True, slots=True)
class SignalConfig:
    seed: int = 1
    fleet: int = 100
    warmup_s: int = 600
    duration_s: int = 3600
    heavy_vph: int = 800
    light_vph: int = 250
    turning_vph: int = 200
    twin_memory_s: int = TWIN_MEMORY_S
    adaptive: bool = True
    compromised: int = 0
    attack_start_s: int = 300
    strength: float = 1.0
    lie_bound_kmh: float = 0.0
    twin_rule: str = "mean"


@dataclass(slots=True)
class Defence:

    detector: Scorer | None
    evidence: Any
    policy: Policy
    pass_compromised: float = 0.0
    corroboration_threshold: float | None = None
    corroboration_weight: float = 1.0


@dataclass(slots=True)
class SignalResult:
    mean_delay_s: float
    vehicles: int
    unfinished: int
    teleports: int = 0
    states: np.ndarray | None = None
    scores: np.ndarray | None = None
    attacked: np.ndarray | None = None
    messages: list[Telemetry] = field(default_factory=list)
    compromised: tuple[int, ...] = ()
    residuals: np.ndarray | None = None


def build(config: SignalConfig, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    net = folder / "net.net.xml"
    _run([
        str(_BIN / "netgenerate"), "--grid", "--grid.number", "4", "--grid.length", "300",
        "--grid.attach-length", "200", "--default.lanenumber", "2", "--default-junction-type", "traffic_light",
        "--tls.default-type", "static", "--no-turnarounds.except-deadend", "true", "--output-file", str(net),
    ])
    end = config.warmup_s + config.duration_s
    half = config.warmup_s + config.duration_s // 2
    demand: list[tuple[float, str]] = []
    columns = [(f"bottom{i}{c}0", f"{c}3top{i}") for i, c in enumerate("ABCD")]
    columns += [(f"top{i}{c}3", f"{c}0bottom{i}") for i, c in enumerate("ABCD")]
    rows = [(f"left{i}A{i}", f"D{i}right{i}") for i in range(4)] + [(f"right{i}D{i}", f"A{i}left{i}") for i in range(4)]
    for part, (begin, stop) in enumerate(((0, half), (half, end))):
        for name, pairs, heavy in (("ns", columns, part == 0), ("ew", rows, part == 1)):
            rate = config.heavy_vph if heavy else config.light_vph
            for k, (start, finish) in enumerate(pairs):
                demand.append((begin, (
                    f'<flow id="{name}{part}_{k}" type="car" begin="{begin}" end="{stop}" from="{start}" to="{finish}" '
                    f'probability="{rate / 3600:.5f}" departLane="best" departSpeed="max"/>')))
    rng = random.Random(config.seed + 77)
    for k in range(config.turning_vph * end // 3600):
        start, finish = rng.choice(columns + rows)[0], rng.choice(columns + rows)[1]
        depart = rng.uniform(0, end)
        demand.append((depart, (
            f'<trip id="turn_{k}" type="car" depart="{depart:.1f}" from="{start}" to="{finish}" departLane="best"/>')))
    lines = ["<routes>", '<vType id="car" vClass="passenger"/>']
    lines += [text for _, text in sorted(demand, key=lambda item: item[0])] + ["</routes>"]
    (folder / "demand.rou.xml").write_text("\n".join(lines), encoding="utf-8")
    cfg = folder / "scenario.sumocfg"
    cfg.write_text(
        f"""<configuration>
  <input><net-file value="net.net.xml"/><route-files value="demand.rou.xml"/></input>
  <output><tripinfo-output value="tripinfo.xml"/><tripinfo-output.write-unfinished value="true"/>
  <tripinfo-output.write-undeparted value="true"/></output>
  <time><begin value="0"/><end value="{end}"/></time>
  <processing><time-to-teleport value="300"/></processing>
</configuration>
""",
        encoding="utf-8",
    )
    return cfg


def _direction(edge: str) -> str:
    if "top" in edge or "bottom" in edge:
        return "ns"
    if "left" in edge or "right" in edge:
        return "ew"
    return "ns" if edge[0] == edge[2] else "ew"


class RoadTwin:

    def __init__(self, memory_s: int = TWIN_MEMORY_S, rule: str = "mean") -> None:
        self.memory_s = memory_s
        self.rule = rule
        self.recent: dict[str, deque[tuple[int, float, float]]] = {}

    def add(self, t: int, edge: str, speed: float, weight: float) -> None:
        self.recent.setdefault(edge, deque()).append((t, speed, weight))

    def congestion(self, t: int, edge: str) -> float:
        items = self.recent.get(edge, deque())
        while items and t - items[0][0] > self.memory_s:
            items.popleft()
        if not items:
            return PRIOR_CONGESTION
        if self.rule == "median":
            speeds = np.array([s for _, s, _ in items])
            weights = np.array([w for _, _, w in items])
            order = np.argsort(speeds)
            cumulative = np.cumsum(weights[order])
            speed = float(speeds[order][np.searchsorted(cumulative, cumulative[-1] / 2.0)])
        else:
            speed = sum(s * w for _, s, w in items) / sum(w for _, _, w in items)
        return min(1.0, max(0.05, 1.0 - speed / FREE_FLOW_KMH))


def green_split(ns: float, ew: float) -> int:
    return round(min(GREEN_TOTAL_S - MIN_GREEN_S, max(MIN_GREEN_S, GREEN_TOTAL_S * ns / (ns + ew))))


def compromised_devices(config: SignalConfig) -> tuple[int, ...]:
    order = np.random.default_rng(config.seed + 4_000_000).permutation(config.fleet)
    return tuple(int(d) for d in sorted(order[: config.compromised]))


def run(config: SignalConfig, folder: Path, defence: Defence | None = None, *, record: bool = False,
        sensors: SensorModel | None = None, corroboration: CorroborationConfig | None = None) -> SignalResult:
    os.environ.setdefault("SUMO_HOME", str(_SUMO_HOME))
    import traci
    import traci.constants as tc

    cfg = build(config, folder)
    sensors = sensors or SensorModel()
    net = sumolib.net.readNet(str(folder / "net.net.xml"), withPrograms=True)
    edges = sorted(e.getID() for e in net.getEdges())
    inner = [e for e in edges if not any(k in e for k in ("top", "bottom", "left", "right"))]
    poor_index = np.random.default_rng(sensors.city_seed).choice(
        len(edges), round(sensors.poor_roads * len(edges)), replace=False)
    poor = {edges[int(i)] for i in poor_index}
    total = config.duration_s
    noise = np.random.default_rng(config.seed + 1_000_000)
    position_error, urban_error = np.empty((total, config.fleet)), np.empty((total, config.fleet))
    speed_error = np.empty((total, config.fleet))
    for d in range(config.fleet):
        quality = math.exp(noise.normal(0.0, sensors.quality_spread))
        position_error[:, d] = quality * sensors.position_sigma_m * _gauss_markov(
            noise, total, sensors.position_correlation_s) + noise.normal(0.0, sensors.position_white_m, total)
        urban_error[:, d] = sensors.urban_sigma_m * _gauss_markov(noise, total, sensors.urban_correlation_s)
        speed_error[:, d] = noise.normal(0.0, quality * sensors.speed_sigma_kmh, total)

    rng = random.Random(config.seed)
    bad = np.zeros(config.fleet, dtype=bool)
    bad[list(compromised_devices(config))] = True
    lights: dict[str, dict[str, list[str]]] = {}
    for light in net.getTrafficLights():
        if len(light.getID()) != 2:
            continue
        approach: dict[str, set[str]] = {"ns": set(), "ew": set()}
        for lane_in, _, _ in light.getConnections():
            approach[_direction(lane_in.getEdge().getID())].add(lane_in.getEdge().getID())
        lights[light.getID()] = {k: sorted(v) for k, v in approach.items()}

    twin, detection_twin, builder = RoadTwin(config.twin_memory_s, config.twin_rule), TrafficDigitalTwin(8), FeatureBuilder(True)
    checker = None if corroboration is None else Corroboration.create(corroboration, edges, config.seed)
    residuals = np.full((total, config.fleet), np.nan, dtype=np.float32)
    if defence is not None and defence.corroboration_threshold is not None and checker is None:
        raise ValueError("a corroboration threshold needs a corroboration config")
    responder = None if defence is None else Responder(
        defence.policy, config.fleet, pass_compromised=defence.pass_compromised, seed=config.seed)
    states = np.zeros((total, config.fleet), dtype=np.int8)
    scores = np.full((total, config.fleet), np.nan, dtype=np.float32)
    falsified = np.zeros((total, config.fleet), dtype=bool)
    sequence = np.zeros(config.fleet, dtype=int)
    last_edge: dict[str, str] = {}
    phase_of: dict[str, int] = {}
    split: dict[str, int] = {}
    messages: list[Telemetry] = []
    fleet = [f"fleet{i:03d}" for i in range(config.fleet)]
    label = f"signals{os.getpid()}"
    traci.start([str(_BIN / "sumo"), "-c", str(cfg), "--step-length", "1", "--no-warnings", "true",
                 "--no-step-log", "true", "--seed", str(config.seed)], label=label)
    sumo = traci.getConnection(label)
    watched = (tc.VAR_DISTANCE, tc.VAR_SPEED, tc.VAR_LANE_ID, tc.VAR_ROAD_ID, tc.VAR_ROUTE_INDEX, tc.VAR_EDGES,
               tc.VAR_LANEPOSITION)
    lane_length: dict[str, float] = {}
    previous: dict[str, tuple[str, float]] = {}
    teleports = 0
    try:
        for name in fleet:
            start, stop = rng.sample(inner, 2)
            sumo.route.add(f"r_{name}", sumo.simulation.findRoute(start, stop).edges)
            sumo.vehicle.add(name, f"r_{name}", typeID="car", depart=str(rng.randrange(0, config.warmup_s // 2)))
        for light in lights:
            sumo.trafficlight.subscribe(light, (tc.TL_CURRENT_PHASE,))
        if checker is not None:
            for road_id in sorted(checker.equipped):
                sumo.edge.subscribe(road_id, (tc.LAST_STEP_MEAN_SPEED, tc.LAST_STEP_VEHICLE_NUMBER))
        for step in range(config.warmup_s + total):
            sumo.simulationStep()
            teleports += sumo.simulation.getStartingTeleportNumber()
            for name in sumo.simulation.getDepartedIDList():
                if name.startswith("fleet"):
                    sumo.vehicle.subscribe(name, watched)
            vehicles = sumo.vehicle.getAllSubscriptionResults()
            t = step - config.warmup_s
            batch: list[tuple[int, Telemetry, str]] = []
            heavy = "ns" if step < config.warmup_s + total // 2 else "ew"
            for device, name in enumerate(fleet):
                values = vehicles.get(name)
                if values is None:
                    continue
                route, index = values[tc.VAR_EDGES], values[tc.VAR_ROUTE_INDEX]
                if 0 <= index >= len(route) - 2:
                    sumo.vehicle.changeTarget(name, rng.choice([e for e in inner if e != route[-1]]))
                road, lane = values[tc.VAR_ROAD_ID], values[tc.VAR_LANE_ID]
                if not road or not lane:
                    continue
                if not road.startswith(":"):
                    last_edge[name] = road
                    if checker is not None and road in checker.equipped and t >= 0:
                        half = lane_length.setdefault(lane, sumo.lane.getLength(lane)) / 2.0
                        before = previous.get(name)
                        here = values[tc.VAR_LANEPOSITION]
                        if before is not None and before[0] == road and before[1] < half <= here:
                            checker.spot(t, device, road, values[tc.VAR_SPEED] * 3.6)
                    previous[name] = (road, values[tc.VAR_LANEPOSITION])
                edge = last_edge.get(name)
                if t < 0 or edge is None:
                    continue
                speed = min(MAX_SPEED_KMH, max(0.0, values[tc.VAR_SPEED] * 3.6 + speed_error[t, device]))
                position = values[tc.VAR_DISTANCE] + position_error[t, device]
                if edge in poor:
                    position += urban_error[t, device]
                sequence[device] += 1
                message = Telemetry(
                    device_id=f"fleet-{device:03d}", timestamp=float(t), position=round(position, 4),
                    speed=round(speed, 4), intersection_id=edge,
                    occupancy=round(min(1.0, max(0.0, sumo.lane.getLastStepOccupancy(lane))), 4),
                    signal_state=SIGNALS[0], sequence_number=int(sequence[device]),
                    message_id=f"fleet-{device:03d}-{int(sequence[device]):06d}")
                if bad[device] and t >= config.attack_start_s:
                    attack = CLEAR_ROAD_SPOOF if _direction(edge) == heavy else CONGESTION_SPOOF
                    message = attack.apply(message, config.strength, config.strength, message_id=message.message_id)
                    if config.lie_bound_kmh > 0:
                        message.speed = round(min(speed + config.lie_bound_kmh,
                                                  max(speed - config.lie_bound_kmh, message.speed)), 4)
                    falsified[t, device] = True
                batch.append((device, message, edge))
            if t >= 0:
                if record:
                    messages.extend(m for _, m, _ in batch)
                if checker is not None:
                    for road_id, reading in sumo.edge.getAllSubscriptionResults().items():
                        if reading[tc.LAST_STEP_VEHICLE_NUMBER] > 0:
                            checker.sense(t, road_id, reading[tc.LAST_STEP_MEAN_SPEED] * 3.6)
                    for device, message, edge in batch:
                        checker.report(t, device, edge, message.speed)
                if responder is not None and defence is not None:
                    states[t] = responder.begin(t, bad & (t >= config.attack_start_s))
                    if batch and defence.detector is not None:
                        rows = np.vstack([builder.build(m, detection_twin.observe(m)).values for _, m, _ in batch])
                        scores[t, [d for d, _, _ in batch]] = defence.detector.predict(rows)[1]
                if checker is not None and batch:
                    found = checker.residuals(t, [(d, e) for d, _, e in batch], states[t] <= WATCHED)
                    residuals[t, list(found)] = list(found.values())
                if responder is not None and defence is not None:
                    flags = (np.zeros(config.fleet) if defence.detector is None
                             else np.asarray(defence.evidence(scores[t].astype(float)), dtype=float))
                    if defence.corroboration_threshold is not None:
                        spotted = np.nan_to_num(residuals[t], nan=-1.0) >= defence.corroboration_threshold
                        flags = np.maximum(flags, defence.corroboration_weight * spotted)
                    responder.end(t, flags)
                for device, message, edge in batch:
                    state = states[t, device]
                    if state <= WATCHED:
                        twin.add(t, edge, message.speed, 0.5 if state == WATCHED else 1.0)
            if config.adaptive:
                phases = sumo.trafficlight.getAllSubscriptionResults()
                for light, approaches in lights.items():
                    phase = phases[light][tc.TL_CURRENT_PHASE]
                    if phase == phase_of.get(light):
                        continue
                    phase_of[light] = phase
                    if phase == 0:
                        pressure = {k: float(np.mean([twin.congestion(t, e) for e in v])) for k, v in approaches.items()}
                        split[light] = green_split(pressure["ns"], pressure["ew"])
                        sumo.trafficlight.setPhaseDuration(light, split[light])
                    elif phase == 2 and light in split:
                        sumo.trafficlight.setPhaseDuration(light, GREEN_TOTAL_S - split[light])
    finally:
        sumo.close()
    delay, unfinished = trip_delay(folder / "tripinfo.xml", config.warmup_s + config.attack_start_s,
                                   config.warmup_s + total)
    return SignalResult(
        mean_delay_s=float(np.mean(delay)), vehicles=len(delay), unfinished=unfinished, teleports=teleports,
        states=states if responder is not None else None, scores=scores if responder is not None else None,
        attacked=falsified, messages=messages, compromised=compromised_devices(config),
        residuals=residuals if checker is not None else None)


def trip_delay(path: Path, after_s: float, end_s: float) -> tuple[list[float], int]:
    delays, unfinished = [], 0
    for trip in ET.parse(path).getroot().iter("tripinfo"):
        if trip.get("id", "").startswith("fleet"):
            continue
        waited = max(0.0, float(trip.get("departDelay", "0")))
        departed = float(trip.get("depart", "-1"))
        wanted = (departed if departed >= 0 else end_s) - waited
        if wanted < after_s:
            continue
        delays.append(float(trip.get("timeLoss", "0")) + waited)
        unfinished += float(trip.get("arrival", "-1")) < 0
    return delays, unfinished
