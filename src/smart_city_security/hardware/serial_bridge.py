from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import pickle
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from smart_city_security.digital_twin import TrafficDigitalTwin
from smart_city_security.hardware.ascon_mac import counter_nonce, verify
from smart_city_security.integration.hybrid_plus import HybridPlus, PlausibleForest
from smart_city_security.integration.real_data_experiment import _train_features, fit_detector
from smart_city_security.integration.supervised_baseline import TARGET_FPR
from smart_city_security.iot_sim.adversary import ATTACKS, REHEARSAL_ATTACKS, AdversarialCampaign
from smart_city_security.ml_detection import FeatureBuilder
from smart_city_security.schemas import Telemetry

FIELDS = ("device", "millis", "rtc", "position_cm", "speed_kmh", "occupancy", "attack")


@dataclass(frozen=True, slots=True)
class Reading:
    telemetry: Telemetry
    attack: int


NO_RTC_EPOCH = 1760000000


def parse(line: str, sequence: int, *, zone: str = "bench", clock: str = "rtc",
          offset_s: float = 0.0) -> Reading | None:
    parts = line.strip().split(",")
    if len(parts) != len(FIELDS) + 1 or parts[0] != "T":
        return None
    try:
        device, millis, rtc, position, speed, occupancy, attack = parts[1:]
        if clock == "millis":
            timestamp = NO_RTC_EPOCH + offset_s + int(millis) / 1000.0
        else:
            timestamp = float(rtc) + (int(millis) % 1000) / 1000.0
        telemetry = Telemetry(
            device_id=f"node-{device}", timestamp=round(timestamp, 3),
            position=float(position) / 100.0, speed=float(speed), intersection_id=zone,
            occupancy=min(1.0, max(0.0, float(occupancy))), signal_state="unknown",
            sequence_number=sequence, message_id=f"node-{device}-{sequence:07d}",
        )
        return Reading(telemetry, int(attack))
    except ValueError:
        return None


class Authenticator:

    def __init__(self, keys: dict[str, bytes], last: dict[str, tuple[int, int]] | None = None) -> None:
        self.keys = keys
        self.last: dict[str, tuple[int, int]] = dict(last or {})

    @classmethod
    def from_file(cls, path: Path, state: Path | None = None) -> Authenticator:
        import json

        table = json.loads(path.read_text(encoding="utf-8"))
        last = {}
        if state is not None and state.exists():
            last = {device: (int(pair[0]), int(pair[1]))
                    for device, pair in json.loads(state.read_text(encoding="utf-8")).items()}
        return cls({device: bytes.fromhex(key) for device, key in table.items() if not device.startswith("_")}, last)

    def save(self, state: Path) -> None:
        import json

        state.write_text(json.dumps({device: list(pair) for device, pair in self.last.items()}), encoding="utf-8")

    def check(self, line: str) -> tuple[str, str]:
        body, _, tag = line.strip().rpartition(",")
        parts = body.split(",")
        if len(parts) != len(FIELDS) + 3 or parts[0] != "T":
            return "malformed", ""
        plain = ",".join(parts[:-2])
        try:
            session, counter, received = int(parts[-2]), int(parts[-1]), bytes.fromhex(tag)
        except ValueError:
            return "malformed", plain
        if not (0 <= session < 2**64 and 0 <= counter < 2**64 and len(received) == 16):
            return "malformed", plain
        key = self.keys.get(parts[1])
        if key is None:
            return "unknown device", plain
        if not verify(key, counter_nonce(session, counter), body.encode("ascii"), received):
            return "bad tag", plain
        if (session, counter) <= self.last.get(parts[1], (0, 0)):
            return "replay", plain
        self.last[parts[1]] = (session, counter)
        return "ok", plain


def readings(lines: Iterable[str], *, clock: str = "rtc") -> Iterator[Reading]:
    sequence, offset, last = 0, 0.0, -1
    for line in lines:
        parts = line.split(",")
        if clock == "millis" and len(parts) == len(FIELDS) + 1 and parts[2].isdigit():
            millis = int(parts[2])
            if millis < last:
                offset += last / 1000.0 + 0.1
            last = millis
        reading = parse(line, sequence + 1, clock=clock, offset_s=offset)
        if reading is not None:
            sequence += 1
            yield reading


def _attack_features(benign: list[Telemetry], name: str, seed: int, strength: float,
                     speed_scale: float) -> np.ndarray:
    attack = ATTACKS[name]
    attack = dataclasses.replace(attack, speed_bias_kmh=attack.speed_bias_kmh * speed_scale)
    campaign = AdversarialCampaign(seed + 40_000).run(benign, attack=attack, attack_ratio=0.15,
                                                      strength=strength, mode="replace")
    twin, builder = TrafficDigitalTwin(8), FeatureBuilder(True)
    rows = np.vstack([builder.build(m, twin.observe(m)).values for m in campaign.messages])
    keep = np.asarray([campaign.labels[m.message_id].label == "attack" for m in campaign.messages])
    selected: np.ndarray = rows[keep]
    return selected


def fit(benign: list[Telemetry], *, seed: int = 4, strength: float = 0.6,
        speed_scale: float = 1.0) -> dict[str, Any]:
    features = _train_features(benign, twin_window=8, include_divergence=True)
    base_dims = _train_features(benign[:2], twin_window=8, include_divergence=False).shape[1]
    attacks = np.vstack([_attack_features(benign, a, seed, strength, speed_scale) for a in REHEARSAL_ATTACKS])
    lof, _ = fit_detector(benign, model="lof", include_divergence=False, contamination=TARGET_FPR,
                          seed=seed, calibrate=True)
    detector = HybridPlus(PlausibleForest(features, attacks, seed), lof, features, base_dims)
    return {"detector": detector, "warm": benign[-200:]}


class LiveScorer:

    def __init__(self, model: dict[str, Any]) -> None:
        self.detector = model["detector"]
        self.twin = TrafficDigitalTwin(8)
        self.builder = FeatureBuilder(True)
        for m in model["warm"]:
            self.builder.build(m, self.twin.observe(m))

    def score(self, telemetry: Telemetry) -> bool:
        row = self.builder.build(telemetry, self.twin.observe(telemetry)).values
        flags, _ = self.detector.predict(row.reshape(1, -1))
        return bool(flags[0])


def parse_schedule(text: str) -> list[tuple[float, int]]:
    out, start = [], 0.0
    for part in filter(None, text.split(",")):
        code, seconds = part.split(":")
        out.append((start, int(code)))
        start += float(seconds)
    out.append((start, -1))
    return out


def _serial_lines(port: str, baud: int) -> Any:
    import serial

    return serial.Serial(port, baud, timeout=2)


def _pq_session(node: Any, args: argparse.Namespace) -> Any:
    from smart_city_security.hardware.pq_session import handshake, open_port

    registry = json.loads(args.pq_registry.read_text(encoding="utf-8"))
    helper = open_port(args.pq_port)
    try:
        established = handshake(helper, args.device, int(time.time()), bytes.fromhex(registry[args.device]))
    finally:
        helper.close()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        line = node.readline().decode("ascii", errors="ignore")
        if line.startswith("# session key received") and line.split()[-1] == str(established.session):
            return established
    raise SystemExit("the node did not confirm the session key: check the wire from the ESP32 to RX1 (pin 19)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("record", "fit", "live"))
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--csv", type=Path, default=Path("results/hardware/recording.csv"))
    parser.add_argument("--model", type=Path, default=Path("results/hardware/hybrid_plus.pkl"))
    parser.add_argument("--log", type=Path, default=Path("results/hardware/live.csv"))
    parser.add_argument("--seconds", type=float, default=1800.0)
    parser.add_argument("--schedule", default="", help="live mode: code:seconds,... attack plan")
    parser.add_argument("--clock", choices=("rtc", "millis"), default="rtc",
                        help="time source; millis for recordings made before the 2026-10-20 firmware fix")
    parser.add_argument("--keys", type=Path, default=None, help="device keys (JSON): authenticate MAC lines")
    parser.add_argument("--raw", type=Path, default=None, help="also save every received line here")
    parser.add_argument("--state", type=Path, default=None,
                        help="last accepted (session, counter) per device, kept across runs")
    parser.add_argument("--pq-port", default=None, help="serial port of the node's ESP32: post-quantum session first")
    parser.add_argument("--pq-registry", type=Path, default=Path("configs/bench_node_pq.json"),
                        help="registered ML-DSA-65 public keys of the devices")
    parser.add_argument("--device", default="A1", help="device whose session the ESP32 sets up")
    parser.add_argument("--speed-scale", type=float, default=1.0,
                        help="fit mode: scale of the rehearsal attacks' speed biases (bench: 0.2)")
    args = parser.parse_args(argv)

    if args.mode == "fit":
        with args.csv.open(encoding="utf-8") as handle:
            rows = [r for r in readings(handle, clock=args.clock) if r.attack == 0]
        model = fit([r.telemetry for r in rows], speed_scale=args.speed_scale)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        args.model.write_bytes(pickle.dumps(model))
        print(f"trained on {len(rows)} benign readings -> {args.model}")
        return 0

    port = _serial_lines(args.port, args.baud)
    time.sleep(2.5)
    plan = parse_schedule(args.schedule) if args.schedule else []
    if plan:
        args.seconds = plan[-1][0]
    started = time.monotonic()
    deadline = started + args.seconds
    sent = -2
    out_path = args.csv if args.mode == "record" else args.log
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scorer = LiveScorer(pickle.loads(args.model.read_bytes())) if args.mode == "live" else None
    authenticator = Authenticator.from_file(args.keys, args.state) if args.keys else None
    if args.pq_port:
        if authenticator is None:
            raise SystemExit("--pq-port needs --keys")
        established = _pq_session(port, args)
        authenticator.keys[args.device] = established.key
        args.log.with_suffix(".session.json").write_text(json.dumps(
            {"device": established.device, "session": established.session,
             "device_encapsulation_ms": established.device_encapsulation_ms,
             "device_signing_ms": established.device_signing_ms, "host_ms": round(established.host_ms, 3),
             "total_ms": round(established.total_ms, 1)}, indent=1), encoding="utf-8")
    raw = args.raw.open("w", encoding="utf-8") if args.raw else None
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        sequence = 0
        while time.monotonic() < deadline:
            line = port.readline().decode("ascii", errors="ignore")
            if raw is not None and line:
                raw.write(line if line.endswith("\n") else line + "\n")
            if args.mode == "record":
                if line.startswith("T,"):
                    handle.write(line if line.endswith("\n") else line + "\n")
                continue
            if plan:
                elapsed = time.monotonic() - started
                code = next(c for (t0, c), (t1, _) in pairwise(plan) if t0 <= elapsed < t1)                     if elapsed < plan[-1][0] else 0
                if code != sent:
                    port.write(str(code).encode())
                    sent = code
            status, mac_ms = "none", 0.0
            if authenticator is not None and line.startswith("T,"):
                start = time.perf_counter()
                status, line = authenticator.check(line)
                mac_ms = (time.perf_counter() - start) * 1000.0
            reading = parse(line, sequence + 1, clock=args.clock)
            if reading is None or scorer is None:
                if status not in ("none", "ok"):
                    port.write(b"A\n")
                    writer.writerow([f"rejected-{sequence + 1}", line.split(",")[-1] if line else "", 1, 0.0,
                                     status, round(mac_ms, 3)])
                continue
            sequence += 1
            if status not in ("none", "ok"):
                port.write(b"A\n")
                writer.writerow([reading.telemetry.message_id, reading.attack, 1, 0.0, status, round(mac_ms, 3)])
                continue
            start = time.perf_counter()
            alarm = scorer.score(reading.telemetry)
            port.write(b"A\n" if alarm else b"N\n")
            writer.writerow([reading.telemetry.message_id, reading.attack, int(alarm),
                             round((time.perf_counter() - start) * 1000.0, 3), status, round(mac_ms, 3)])
    if raw is not None:
        raw.close()
    if authenticator is not None and args.state is not None:
        authenticator.save(args.state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
