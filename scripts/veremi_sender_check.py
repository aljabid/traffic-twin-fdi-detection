from __future__ import annotations

import argparse
import json
import pickle
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from veremi_equal_fpr import evaluate_window

from smart_city_security.evaluation.real_datasets import data_root
from smart_city_security.evaluation.v2x_datasets import RawMessage, read_veremi, to_telemetry
from smart_city_security.integration.veremi_benchmark import (
    CATEGORIES,
    MIN_WINDOW_MESSAGES,
    _features,
    _window,
)


def split(raw: list[RawMessage], name: str) -> dict[str, Any]:
    stream, attacked = to_telemetry(raw, prefix=name)
    cut_train, cut_test = int(len(stream) * 0.45), int(len(stream) * 0.6)
    train, val, test = stream[:cut_train], stream[cut_train:cut_test], stream[cut_test:]

    def senders(part):
        return np.asarray([m.device_id[len(name) + 1:] for m in part])

    def labels(part):
        return np.asarray([m.message_id in attacked for m in part])

    return {
        "train": train, "train_rows": _features([], train), "train_senders": senders(train),
        "train_labels": labels(train),
        "val_features": _features(train, val), "val_senders": senders(val), "val_labels": labels(val),
        "test_features": _features(train, test), "test_senders": senders(test), "test_labels": labels(test),
    }


def without(part: dict[str, Any], excluded: set[str]) -> dict[str, Any]:
    keep = ~np.isin(part["train_senders"], list(excluded))
    keep_val = ~np.isin(part["val_senders"], list(excluded))
    return {
        "benign_train": [m for m, k, a in zip(part["train"], keep, part["train_labels"], strict=True) if k and not a],
        "attack_rows": part["train_rows"][keep & part["train_labels"]],
        "val_features": part["val_features"][keep_val], "val_labels": part["val_labels"][keep_val],
        "test_features": part["test_features"], "test_labels": part["test_labels"],
    }


def run_window(job: tuple[int, Path, float, int]) -> list[dict[str, Any]]:
    w, cache, window_s, seed = job
    parts = {}
    for a in CATEGORIES:
        msgs = _window(pickle.loads((cache / f"{a}.pkl").read_bytes()), w, window_s)
        if len(msgs) >= MIN_WINDOW_MESSAGES:
            parts[a] = split(msgs, a)
    units = []
    for target, part in parts.items():
        if not part["test_labels"].any():
            continue
        test = set(part["test_senders"])
        own, val = set(part["train_senders"]), set(part["val_senders"])
        everywhere = set().union(*(set(p["train_senders"]) for p in parts.values()))
        benign_val = ~part["val_labels"]
        prepared = {a: without(p, test) for a, p in parts.items()}
        units.append({
            "window": w, "attack": target, "test_senders": len(test),
            "shared_with_own_training": len(test & own), "shared_with_any_training": len(test & everywhere),
            "shared_with_validation": len(test & val),
            "validation_benign_messages": int(benign_val.sum()),
            "validation_benign_kept": int((~prepared[target]["val_labels"]).sum()),
            "scores": evaluate_window(prepared, target, seed=seed + w),
        })
        print(f"window {w} {target} done", flush=True)
    return units


def _read(source: Path, target: Path) -> None:
    if not target.exists():
        target.write_bytes(pickle.dumps(read_veremi(source, duration_s=None), 5))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--window-seconds", type=float, default=1500.0)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=2, help="windows scored at the same time")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "veremi_cache",
                        help="folder for the parsed messages (about 90 MB)")
    parser.add_argument("--output", default="results/ml/veremi-sender-check.json")
    args = parser.parse_args(argv)
    root = args.root or data_root() / "veremi"
    attacks = list(CATEGORIES)
    args.cache.mkdir(parents=True, exist_ok=True)
    for a in attacks:
        _read(root / f"{a}_1416.zip", args.cache / f"{a}.pkl")
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [(w, args.cache, args.window_seconds, args.seed) for w in range(args.windows)]
        units = [u for part in pool.map(run_window, jobs) for u in part]
    report = {
        "experiment": "veremi_sender_check", "generated_at": datetime.now(UTC).isoformat(),
        "attacks": attacks, "windows": args.windows, "window_seconds": args.window_seconds, "units": units,
    }
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
