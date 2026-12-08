from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

KINDS = ("peer", "road", "spot")


@dataclass(frozen=True, slots=True)
class CorroborationConfig:
    kind: str = "peer"
    own_s: int = 30
    min_own: int = 5
    peer_s: int = 120
    min_peers: int = 2
    road_s: int = 60
    min_road: int = 10
    road_share: float = 0.5
    road_noise_kmh: float = 3.0
    road_bias_kmh: float = 1.0
    spot_noise_kmh: float = 1.0
    city_seed: int = 7


@dataclass(slots=True)
class Corroboration:
    config: CorroborationConfig
    edges: list[str]
    equipped: set[str] = field(default_factory=set)
    bias: dict[str, float] = field(default_factory=dict)
    own: dict[int, deque[tuple[int, str, float]]] = field(default_factory=dict)
    peers: dict[str, deque[tuple[int, int, float]]] = field(default_factory=dict)
    road: dict[str, deque[tuple[int, float]]] = field(default_factory=dict)
    spots: dict[int, tuple[int, float]] = field(default_factory=dict)
    noise: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    @classmethod
    def create(cls, config: CorroborationConfig, edges: list[str], seed: int) -> Corroboration:
        if config.kind not in KINDS:
            raise ValueError(f"unknown corroboration kind {config.kind!r}")
        city = np.random.default_rng(config.city_seed)
        chosen = city.choice(len(edges), round(config.road_share * len(edges)), replace=False)
        equipped = {edges[int(i)] for i in chosen}
        bias = {e: float(city.normal(0.0, config.road_bias_kmh)) for e in sorted(equipped)}
        return cls(config, edges, equipped, bias, noise=np.random.default_rng(seed + 9_000_000))

    def sense(self, t: int, edge: str, mean_speed_kmh: float) -> None:
        if edge in self.equipped:
            reading = mean_speed_kmh + self.bias[edge] + self.noise.normal(0.0, self.config.road_noise_kmh)
            self.road.setdefault(edge, deque()).append((t, max(0.0, reading)))

    def spot(self, t: int, device: int, edge: str, true_speed_kmh: float) -> None:
        if edge in self.equipped:
            self.spots[device] = (t, max(0.0, true_speed_kmh + self.noise.normal(0.0, self.config.spot_noise_kmh)))

    def report(self, t: int, device: int, edge: str, speed: float) -> None:
        self.own.setdefault(device, deque()).append((t, edge, speed))
        self.peers.setdefault(edge, deque()).append((t, device, speed))

    def _forget(self, t: int) -> None:
        for items in self.own.values():
            while items and t - items[0][0] >= self.config.own_s:
                items.popleft()
        for peer_items in self.peers.values():
            while peer_items and t - peer_items[0][0] >= self.config.peer_s:
                peer_items.popleft()
        for road_items in self.road.values():
            while road_items and t - road_items[0][0] >= self.config.road_s:
                road_items.popleft()

    def residuals(self, t: int, devices: list[tuple[int, str]], trusted: np.ndarray) -> dict[int, float]:
        self._forget(t)
        out: dict[int, float] = {}
        for device, edge in devices:
            if self.config.kind == "spot":
                measured = self.spots.get(device)
                latest = self.own.get(device)
                fresh = measured is not None and measured[0] == t and latest and latest[-1][0] == t
                out[device] = abs(latest[-1][2] - measured[1]) if fresh else float("nan")
                continue
            mine = [s for _, e, s in self.own.get(device, ()) if e == edge]
            if len(mine) < self.config.min_own:
                out[device] = float("nan")
                continue
            reference = self._reference(edge, device, trusted)
            out[device] = float("nan") if reference is None else abs(float(np.mean(mine)) - reference)
        return out

    def _reference(self, edge: str, device: int, trusted: np.ndarray) -> float | None:
        if self.config.kind == "road":
            readings = self.road.get(edge, ())
            if len(readings) < self.config.min_road:
                return None
            return float(np.mean([s for _, s in readings]))
        by_device: dict[int, list[float]] = {}
        for _, other, speed in self.peers.get(edge, ()):
            if other != device and trusted[other]:
                by_device.setdefault(other, []).append(speed)
        if len(by_device) < self.config.min_peers:
            return None
        return float(np.median([np.mean(v) for v in by_device.values()]))
