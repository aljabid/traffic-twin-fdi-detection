from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from smart_city_security.schemas import Telemetry

CHANNELS = ("speed", "occupancy", "position")
RATIOS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
FLOOR = {"speed": 0.5, "occupancy": 0.01, "position": 0.5}
MIN_STEP_S = 0.1


@dataclass(frozen=True, slots=True)
class Noise:
    process: float
    measurement: float


class _Walk:
    __slots__ = ("p", "t", "x")

    def __init__(self, x: float, t: float, noise: Noise) -> None:
        self.x, self.p, self.t = x, noise.measurement, t

    def predict(self, t: float, noise: Noise) -> tuple[float, float]:
        return self.x, self.p + noise.process * max(MIN_STEP_S, t - self.t) + noise.measurement

    def update(self, x: float, t: float, noise: Noise) -> None:
        expected, total = self.predict(t, noise)
        gain = (total - noise.measurement) / total
        self.x = expected + gain * (x - expected)
        self.p = (1.0 - gain) * (total - noise.measurement)
        self.t = t


class _Motion:

    __slots__ = ("pvv", "pxv", "pxx", "t", "v", "x")

    def __init__(self, x: float, t: float, noise: Noise) -> None:
        self.x, self.v, self.t = x, 0.0, t
        self.pxx, self.pxv, self.pvv = noise.measurement, 0.0, 15.0**2

    def _ahead(self, t: float, noise: Noise) -> tuple[float, float, float, float]:
        dt = max(MIN_STEP_S, t - self.t)
        q = noise.process
        return (self.x + self.v * dt,
                self.pxx + 2 * dt * self.pxv + dt * dt * self.pvv + q * dt**4 / 4,
                self.pxv + dt * self.pvv + q * dt**3 / 2,
                self.pvv + q * dt * dt)

    def predict(self, t: float, noise: Noise) -> tuple[float, float]:
        x, pxx, _, _ = self._ahead(t, noise)
        return x, pxx + noise.measurement

    def update(self, x: float, t: float, noise: Noise) -> None:
        expected, pxx, pxv, pvv = self._ahead(t, noise)
        total = pxx + noise.measurement
        error, kx, kv = x - expected, pxx / total, pxv / total
        self.x, self.v, self.t = expected + kx * error, self.v + kv * error, t
        self.pxx, self.pxv, self.pvv = (1 - kx) * pxx, (1 - kx) * pxv, pvv - kv * pxv


def _track(channel: str) -> type[_Walk | _Motion]:
    return _Motion if channel == "position" else _Walk


def _innovations(channel: str, by_device: Iterable[Sequence[Telemetry]], noise: Noise) -> tuple[np.ndarray, np.ndarray]:
    errors, spreads = [], []
    for messages in by_device:
        track = _track(channel)(getattr(messages[0], channel), messages[0].timestamp, noise)
        for m in messages[1:]:
            value = getattr(m, channel)
            expected, variance = track.predict(m.timestamp, noise)
            errors.append(abs(value - expected))
            spreads.append(math.sqrt(variance))
            track.update(value, m.timestamp, noise)
    return np.asarray(errors), np.asarray(spreads)


def calibrate(benign: Sequence[Telemetry]) -> dict[str, Noise]:
    devices: dict[str, list[Telemetry]] = {}
    for m in sorted(benign, key=lambda m: (m.timestamp, m.message_id)):
        devices.setdefault(m.device_id, []).append(m)
    tracks = [ms for ms in devices.values() if len(ms) > 1]
    if not tracks:
        raise ValueError("calibration needs at least one device with two messages")
    fitted = {}
    for channel in CHANNELS:
        best: tuple[float, float, float] | None = None
        for ratio in RATIOS:
            errors, spreads = _innovations(channel, tracks, Noise(1.0, ratio))
            size = float(np.minimum(errors, np.quantile(errors, 0.95)).mean())
            if best is None or size < best[0]:
                best = size, ratio, float(np.quantile(errors / spreads, 0.8)) / 1.28
        assert best is not None
        _, ratio, level = best
        level = max(level, FLOOR[channel] / math.sqrt(1.0 + ratio))
        fitted[channel] = Noise(level**2, ratio * level**2)
    return fitted


class MotionTwin:
    def __init__(self, noise: dict[str, Noise]) -> None:
        self.noise = noise
        self._tracks: dict[str, dict[str, _Walk | _Motion]] = {}

    def innovations(self, m: Telemetry) -> list[float]:
        tracks = self._tracks.get(m.device_id)
        if tracks is None:
            return [0.0] * len(CHANNELS)
        out = []
        for channel in CHANNELS:
            expected, variance = tracks[channel].predict(m.timestamp, self.noise[channel])
            out.append(abs(getattr(m, channel) - expected) / math.sqrt(variance))
        return out

    def observe(self, m: Telemetry) -> None:
        tracks = self._tracks.get(m.device_id)
        if tracks is None:
            self._tracks[m.device_id] = {c: _track(c)(getattr(m, c), m.timestamp, self.noise[c]) for c in CHANNELS}
            return
        for channel in CHANNELS:
            tracks[channel].update(getattr(m, channel), m.timestamp, self.noise[channel])
