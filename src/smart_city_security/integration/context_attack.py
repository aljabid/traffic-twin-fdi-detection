from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from smart_city_security.digital_twin import TrafficDigitalTwin
from smart_city_security.digital_twin.kalman_twin import KalmanTrafficTwin
from smart_city_security.digital_twin.motion_twin import MotionTwin, Noise
from smart_city_security.evaluation import calculate_ml_metrics
from smart_city_security.iot_sim.adversary import (
    ATTACKS,
    TIME_SHIFT_MAX_S,
    AdversarialCampaign,
    Attack,
)
from smart_city_security.iot_sim.device_profiles import DEFAULT_PROFILES
from smart_city_security.ml_detection import AnomalyDetector, FeatureBuilder
from smart_city_security.ml_detection.feature_builder import FeatureRecord
from smart_city_security.schemas import Telemetry, TwinState

LEVELS = 7
JOINT_OCCUPANCY_LEVELS = 4
ONE_KNOB = ("time_shift", "position_spoof", "identity_spoof", "backdate", "const_speed", "random_speed", "const_pos",
            "random_pos_offset", "eventual_stop")
GOALS = ("congestion_spoof", "clear_road_spoof")
TWIN_WINDOW = 8
ROW = 14
MAX_SPEED = 89.0

Option = tuple[float, float, float]


class Context:

    def __init__(self, noise: dict[str, Noise], steps: int = 1, *, innovations: bool = True) -> None:
        self.twin = TrafficDigitalTwin(TWIN_WINDOW)
        self.kalman, self.motion = KalmanTrafficTwin(), MotionTwin(noise)
        self.builder, self.steps, self.innovations = FeatureBuilder(True), steps, innovations
        self._past: dict[str, deque[np.ndarray]] = {}

    def warm(self, messages: Sequence[Telemetry]) -> None:
        for m in messages:
            self.twin.observe(m)
            if self.innovations:
                self.kalman.observe(m)
                self.motion.observe(m)

    def _row(self, m: Telemetry, state: TwinState) -> np.ndarray:
        if not self.innovations:
            return np.concatenate([self.builder.build(m, state, commit=False).values, np.zeros(5)])
        kalman = self.kalman.predict(m)
        return np.concatenate([self.builder.build(m, state, commit=False).values,
                               [kalman.speed_divergence, kalman.occupancy_divergence], self.motion.innovations(m)])

    def _view(self, m: Telemetry, row: np.ndarray) -> np.ndarray:
        if self.steps == 1:
            return row
        past = list(self._past.get(m.device_id, ()))
        view = np.full((self.steps, len(row)), np.nan, dtype=np.float32)
        view[-1] = row
        if past:
            view[-1 - len(past):-1] = past
        return view.ravel()

    def probe(self, m: Telemetry) -> np.ndarray:
        return self._view(m, self._row(m, self.twin.predict(m)))

    def probe_all(self, candidates: Sequence[Telemetry]) -> np.ndarray:
        first = candidates[0]
        state = self.twin.predict(first)
        before = self.builder._previous.get(first.device_id)
        if (self.innovations or before is None or first.device_type != before.device_type
                or any(c.device_id != first.device_id for c in candidates)):
            return np.vstack([self.probe(c) for c in candidates])
        speed, occupancy, position, clock = np.array(
            [(c.speed, c.occupancy, c.position, c.timestamp) for c in candidates], dtype=float).T
        rows = np.zeros((len(candidates), ROW))
        profile = DEFAULT_PROFILES.get(first.device_type)
        step = np.maximum(1e-6, clock - before.timestamp)
        rows[:, 0], rows[:, 1] = speed, occupancy
        rows[:, 2], rows[:, 3] = np.abs(speed - before.speed), np.abs(position - before.position)
        rows[:, 4], rows[:, 5] = step, 1.0 / step
        rows[:, 6] = 1.0 if profile is None else (speed < profile.min_speed) | (speed > profile.max_speed)
        rows[:, 7] = np.abs(state.predicted_speed - speed)
        rows[:, 8] = np.abs(state.predicted_occupancy - occupancy)
        return rows if self.steps == 1 else np.vstack([self._view(first, row) for row in rows])

    def build(self, m: Telemetry, state: TwinState, *, commit: bool = True) -> FeatureRecord:
        if commit:
            raise ValueError("use commit()")
        return FeatureRecord(m.message_id, self._view(m, self._row(m, state)))

    def commit(self, m: Telemetry) -> np.ndarray:
        state = self.twin.observe(m)
        row = self._row(m, state)
        view = self._view(m, row)
        self.builder.build(m, state)
        if self.innovations:
            self.kalman.commit(m)
            self.motion.observe(m)
        if self.steps > 1:
            self._past.setdefault(m.device_id, deque(maxlen=self.steps - 1)).append(row)
        return view


@dataclass(slots=True)
class Lane:

    attack: Attack
    joint: bool
    targets: dict[str, tuple[Telemetry | None, float]]
    context: Context
    strength: float
    options: list[Option]
    claimed: dict[str, Telemetry] = field(default_factory=dict)
    actual: dict[str, Telemetry] = field(default_factory=dict)
    heading: dict[str, float] = field(default_factory=dict)
    messages: list[Telemetry] = field(default_factory=list)
    views: list[np.ndarray] = field(default_factory=list)
    used: dict[str, Option] = field(default_factory=dict)


def options_for(kind: str, strength: float, joint: bool = False) -> list[Option]:
    grid = [float(s) for s in np.linspace(0.0, strength, LEVELS)]
    if joint:
        occupancy = [float(o) for o in np.linspace(0.0, strength, JOINT_OCCUPANCY_LEVELS)]
        options = list(itertools.product(grid, occupancy, (0.0, 0.5, 1.0)))
    elif kind in ONE_KNOB:
        options = [(s, 0.0, 0.0) for s in grid]
    else:
        options = [(s, o, 0.0) for s, o in itertools.product(grid, grid)]
    return sorted(options, key=size)


def size(option: Option) -> float:
    return math.hypot(option[0], option[1])


def choose(options: Sequence[Option], flags: np.ndarray, scores: np.ndarray) -> Option:
    quiet = np.flatnonzero(~flags)
    if not len(quiet):
        return options[int(np.argmin(scores))]
    top = size(options[quiet[-1]])
    equals = [i for i in quiet if size(options[i]) >= top - 1e-9]
    return options[min(equals, key=lambda i: scores[i])]


def _joint_options(lane: Lane, m: Telemetry) -> list[Telemetry]:
    before, real = lane.claimed.get(m.device_id), lane.actual.get(m.device_id)
    out = []
    for speed_strength, occupancy_strength, share in lane.options:
        lie = lane.attack.apply(m, speed_strength, occupancy_strength, message_id=m.message_id)
        if before is not None and real is not None:
            dt = max(1e-3, m.timestamp - real.timestamp)
            moved = m.position - real.position
            honest = m.speed / 3.6 * dt
            wanted = dt * m.speed / lie.speed if lie.speed > 1.0 and m.speed > 1.0 else dt
            lag = before.timestamp - real.timestamp
            step = dt + share * (wanted - dt)
            step = min(max(step, 0.1, dt - TIME_SHIFT_MAX_S - lag), max(0.1, dt + TIME_SHIFT_MAX_S - lag))
            claimed_distance = lie.speed / 3.6 * step
            if abs(moved) > 3 * honest + 5:
                distance = moved
            elif honest > 0.3:
                distance = moved * claimed_distance / honest
            else:
                distance = lane.heading.get(m.device_id, 1.0) * claimed_distance if claimed_distance > 0.3 else moved
            lie = replace(lie, timestamp=before.timestamp + step, position=round(before.position + distance, 4))
        out.append(lie)
    return out


def _candidates(lane: Lane, m: Telemetry) -> list[Telemetry]:
    if lane.joint:
        return _joint_options(lane, m)
    reference, progress = lane.targets[m.message_id]
    return [lane.attack.apply(m, s, o, message_id=m.message_id, reference=reference, progress=progress)
            for s, o, _ in lane.options]


def run_lanes(lanes: Sequence[Lane], test: Sequence[Telemetry], detector: AnomalyDetector) -> None:
    ordered = sorted(test, key=lambda m: (m.timestamp, m.message_id))
    for _, group in itertools.groupby(ordered, key=lambda m: m.timestamp):
        batch = list(group)
        open_: list[tuple[Lane, Telemetry, list[Telemetry]]] = []
        probes: list[np.ndarray] = []
        for lane in lanes:
            for m in batch:
                if m.message_id in lane.targets:
                    candidates = _candidates(lane, m)
                    open_.append((lane, m, candidates))
                    probes.append(lane.context.probe_all(candidates))
        sent: dict[tuple[int, str], Telemetry] = {}
        if probes:
            flags, scores = detector.predict(np.vstack(probes))
            flags, scores, at = np.asarray(flags, dtype=bool), np.asarray(scores, dtype=float), 0
            for lane, m, candidates in open_:
                part = slice(at, at + len(candidates))
                at += len(candidates)
                option = choose(lane.options, flags[part], scores[part])
                lane.used[m.message_id] = option
                sent[id(lane), m.message_id] = candidates[lane.options.index(option)]
        for lane in lanes:
            for m in batch:
                message = sent.get((id(lane), m.message_id), m)
                lane.messages.append(message)
                lane.views.append(lane.context.commit(message))
                if lane.joint and m.message_id in lane.targets:
                    real = lane.actual.get(m.device_id)
                    if real is not None and abs(m.position - real.position) > 0.1:
                        lane.heading[m.device_id] = math.copysign(1.0, m.position - real.position)
                    lane.claimed[m.device_id], lane.actual[m.device_id] = message, m


def random_targets(attack: Attack, test: Sequence[Telemetry], seed: int,
                   ratio: float = 0.15) -> dict[str, tuple[Telemetry | None, float]]:
    campaign = AdversarialCampaign(seed)
    chosen = campaign.random.sample(list(test), min(len(test), round(len(test) * ratio)))
    return {m.message_id: c for m, c in zip(chosen, campaign._contexts(attack, chosen, test), strict=True)}


def device_targets(test: Sequence[Telemetry], seed: int, *, focused: bool,
                   ratio: float = 0.15) -> dict[str, tuple[Telemetry | None, float]]:
    sent: dict[str, list[Telemetry]] = defaultdict(list)
    visits: dict[str, set[str]] = defaultdict(set)
    for m in test:
        sent[m.device_id].append(m)
        visits[m.intersection_id].add(m.device_id)
    draw = random.Random(seed)
    if focused:
        busy = sorted(visits, key=lambda i: (-len(visits[i]), i))[: max(1, len(visits) // 2)]
        order: list[str] = []
        for place in draw.sample(busy, len(busy)):
            passing = sorted(visits[place])
            order.extend(draw.sample(passing, max(1, len(passing) // 2)))
        rest = sorted(set(sent) - set(order))
        order = list(dict.fromkeys([*order, *draw.sample(rest, len(rest))]))
    else:
        order = draw.sample(sorted(sent), len(sent))
    targets: dict[str, tuple[Telemetry | None, float]] = {}
    for device in order:
        if len(targets) >= ratio * len(test):
            break
        targets.update({m.message_id: (None, 1.0) for m in sent[device]})
    return targets


def make_lane(name: str, train: Sequence[Telemetry], test: Sequence[Telemetry], *, seed: int, noise: dict[str, Noise],
              steps: int = 1, strength: float = 0.6, placement: str = "messages", joint: bool = False,
              innovations: bool = True) -> Lane:
    attack = ATTACKS[name]
    if joint and (placement == "messages" or name not in GOALS):
        raise ValueError("the joint attacker controls whole devices and has a goal for the speed")
    context = Context(noise, steps, innovations=innovations)
    context.warm(train)
    targets = (random_targets(attack, test, seed) if placement == "messages"
               else device_targets(test, seed, focused=placement == "focused"))
    return Lane(attack, joint, targets, context, strength, options_for(attack.kind, strength, joint))


def twin_error(train: Sequence[Telemetry], test: Sequence[Telemetry], sent: Sequence[Telemetry],
               flags: np.ndarray) -> tuple[float, float]:
    reported: dict[str, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=TWIN_WINDOW))
    true: dict[str, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=TWIN_WINDOW))
    for m in train:
        reported[m.intersection_id].append((m.speed, m.occupancy))
        true[m.intersection_id].append((m.speed, m.occupancy))
    genuine = {m.message_id: m for m in test}
    total, count = np.zeros(2), 0
    for message, flagged in zip(sent, flags, strict=True):
        m, place = genuine[message.message_id], message.intersection_id
        true[place].append((m.speed, m.occupancy))
        if not flagged:
            reported[place].append((message.speed, message.occupancy))
        if reported[place]:
            total += np.abs(np.mean(reported[place], axis=0) - np.mean(true[place], axis=0))
            count += 1
    speed, occupancy = total / max(1, count)
    return float(speed), float(occupancy)


def scored(messages: Sequence[Telemetry], views: np.ndarray, attacked: dict[str, float], detector: AnomalyDetector,
           train: Sequence[Telemetry], test: Sequence[Telemetry], full: float) -> dict[str, float]:
    flags, scores = detector.predict(views)
    flags = np.asarray(flags, dtype=bool)
    truth = [m.message_id in attacked for m in messages]
    metrics = calculate_ml_metrics(truth, [bool(f) for f in flags],
                                   [float(s) if np.isfinite(s) else 1e6 for s in scores]).to_dict()
    through = sum(attacked[m.message_id] for m, f in zip(messages, flags, strict=True)
                  if not f and m.message_id in attacked)
    speed, occupancy = twin_error(train, test, messages, flags)
    return {**{k: float(metrics[k]) for k in ("f1", "precision", "recall", "false_positive_rate")},
            "mean_strength": float(np.mean(list(attacked.values()))) / full,
            "undetected_strength": through / (full * len(attacked)),
            "twin_speed_error": speed, "twin_occupancy_error": occupancy}


def score_lane(lane: Lane, detector: AnomalyDetector, train: Sequence[Telemetry],
               test: Sequence[Telemetry]) -> dict[str, float]:
    return scored(lane.messages, np.vstack(lane.views), {i: size(o) for i, o in lane.used.items()}, detector,
                  train, test, size(lane.options[-1]))


def campaign_scores(name: str, train: Sequence[Telemetry], test: Sequence[Telemetry], *, seed: int, mode: str,
                    detector: AnomalyDetector, noise: dict[str, Noise], steps: int = 1, strength: float = 0.6,
                    innovations: bool = True) -> dict[str, float]:
    context = Context(noise, steps, innovations=innovations)
    context.warm(train)
    adaptive = mode != "static"
    result = AdversarialCampaign(seed, search=mode if adaptive else "gradient").run(
        list(test), attack=ATTACKS[name], attack_ratio=0.15, strength=strength, mode="replace", adaptive=adaptive,
        detector=detector if adaptive else None,
        feature_builder=context if adaptive else None,
        predict_twin_state=context.twin.predict if adaptive else None)
    attacked = {i: 1.0 for i, label in result.labels.items() if label.label == "attack"}
    views = np.vstack([context.commit(m) for m in result.messages])
    out = scored(result.messages, views, attacked, detector, train, test, 1.0)
    if adaptive:
        out.pop("undetected_strength")
        out["mean_strength"] = result.mean_strength_used / strength
    return out
