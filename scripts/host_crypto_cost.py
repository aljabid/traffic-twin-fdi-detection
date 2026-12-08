from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, median, quantiles
from typing import Any

import cryptography

from smart_city_security.pqc import ClassicalBackend, PQCBackend
from smart_city_security.pqc.interfaces import CryptoBackend

DEVICE = "benchmark-device"
OPERATIONS = ("establish", "sign", "verify")


def measure(operation: Callable[[], object], runs: int) -> list[float]:
    times = []
    for _ in range(runs):
        started = time.perf_counter_ns()
        operation()
        times.append((time.perf_counter_ns() - started) / 1e6)
    return times


def operations(backend: CryptoBackend, payload: bytes) -> dict[str, Callable[[], object]]:
    signature = backend.sign(DEVICE, payload)
    if not backend.verify(DEVICE, payload, signature):
        raise RuntimeError(f"{backend.name} failed to verify its own signature")
    if backend.verify(DEVICE, payload + b"x", signature):
        raise RuntimeError(f"{backend.name} accepted a modified message")
    return {
        "establish": lambda: backend.establish_key(DEVICE),
        "sign": lambda: backend.sign(DEVICE, payload),
        "verify": lambda: backend.verify(DEVICE, payload, signature),
    }


def summary(times: list[float]) -> dict[str, float]:
    cuts = quantiles(times, n=100)
    values = {"median": median(times), "mean": fmean(times), "p05": cuts[4], "p95": cuts[94]}
    return {name: round(value, 4) for name, value in values.items()}


def run(rounds: int, runs_per_round: int, payload_bytes: int) -> dict[str, Any]:
    payload = b"x" * payload_bytes
    backends: dict[str, CryptoBackend] = {"classical": ClassicalBackend(), "pqc": PQCBackend()}
    calls = {name: operations(backend, payload) for name, backend in backends.items()}
    times: dict[str, dict[str, list[float]]] = {
        name: {operation: [] for operation in OPERATIONS} for name in backends
    }
    for suite in calls.values():
        for operation in suite.values():
            measure(operation, runs_per_round)
    for _ in range(rounds):
        for operation_name in OPERATIONS:
            for name in backends:
                times[name][operation_name] += measure(calls[name][operation_name], runs_per_round)
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "host": {
            "processor": platform.processor(),
            "system": platform.platform(),
            "python": platform.python_version(),
            "cryptography": cryptography.__version__,
        },
        "algorithms": {name: backend.name for name, backend in backends.items()},
        "rounds": rounds,
        "runs_per_operation": rounds * runs_per_round,
        "warmup_runs_per_operation": runs_per_round,
        "payload_bytes": payload_bytes,
        "milliseconds": {
            name: {operation: summary(values) for operation, values in suite.items()}
            for name, suite in times.items()
        },
        "pqc_to_classical_median_ratio": {
            operation: round(median(times["pqc"][operation]) / median(times["classical"][operation]), 2)
            for operation in OPERATIONS
        },
        "pqc_to_classical_ratio_per_round": {
            operation: [
                round(
                    median(times["pqc"][operation][start : start + runs_per_round])
                    / median(times["classical"][operation][start : start + runs_per_round]),
                    2,
                )
                for start in range(0, rounds * runs_per_round, runs_per_round)
            ]
            for operation in OPERATIONS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--runs-per-round", type=int, default=250)
    parser.add_argument("--payload-bytes", type=int, default=600)
    parser.add_argument("--output", default="results/crypto/host-crypto-cost.json")
    args = parser.parse_args()
    report = run(args.rounds, args.runs_per_round, args.payload_bytes)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["milliseconds"], indent=2))
    print(json.dumps(report["pqc_to_classical_median_ratio"]))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
