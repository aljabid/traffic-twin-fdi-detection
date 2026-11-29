from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_city_security.evaluation.real_datasets import data_root
from smart_city_security.evaluation.v2x_datasets import read_veremi, to_telemetry
from smart_city_security.integration.hybrid_detector import HybridDetector
from smart_city_security.integration.hybrid_plus import HybridPlus, PlausibleForest
from smart_city_security.integration.real_data_experiment import _train_features, fit_detector
from smart_city_security.integration.sota_baselines import _ProbabilityDetector, plausibility
from smart_city_security.integration.supervised_baseline import TARGET_FPR, SupervisedDetector
from smart_city_security.integration.veremi_benchmark import (
    CATEGORIES,
    MIN_WINDOW_MESSAGES,
    SETTINGS,
    _features,
    _sample,
    _window,
)


def prepare(raw, name):
    stream, attacked = to_telemetry(raw, prefix=name)
    cut_train, cut_test = int(len(stream) * 0.45), int(len(stream) * 0.6)
    train, val, test = stream[:cut_train], stream[cut_train:cut_test], stream[cut_test:]
    train_rows = _features([], train)
    is_attack = np.asarray([m.message_id in attacked for m in train])
    return {
        "benign_train": [m for m in train if m.message_id not in attacked],
        "attack_rows": train_rows[is_attack],
        "val_features": _features(train, val),
        "val_labels": np.asarray([m.message_id in attacked for m in val]),
        "test_features": _features(train, test),
        "test_labels": np.asarray([m.message_id in attacked for m in test]),
    }


def _metrics(labels: np.ndarray, flags: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(flags & labels))
    fp = int(np.sum(flags & ~labels))
    fn = int(np.sum(~flags & labels))
    tn = int(np.sum(~flags & ~labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"f1": f1, "precision": precision, "recall": recall, "fpr": fp / (fp + tn) if fp + tn else 0.0}


def _at(scores: np.ndarray, benign_scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    threshold = float(np.quantile(benign_scores, 1.0 - TARGET_FPR))
    return _metrics(labels, scores > threshold)


def evaluate_window(prepared: dict[str, dict[str, Any]], target: str, *, seed: int) -> dict[str, Any]:
    benign_stream = prepared[target]["benign_train"]
    benign = _train_features(benign_stream, twin_window=8, include_divergence=True)
    base_dims = _train_features(benign_stream[:2], twin_window=8, include_divergence=False).shape[1]
    lof, _ = fit_detector(benign_stream, model="lof", include_divergence=False, contamination=TARGET_FPR,
                          seed=seed, calibrate=True)
    p = prepared[target]
    features, labels = p["test_features"], p["test_labels"]
    val_features, val_labels = p["val_features"], p["val_labels"]

    def score(detector, cols: slice | None = None) -> dict[str, Any]:
        x_test = features if cols is None else features[:, cols]
        x_val = val_features if cols is None else val_features[:, cols]
        flags, s = detector.predict(x_test)
        _, s_val = detector.predict(x_val)
        s, s_val = np.asarray(s, float), np.asarray(s_val, float)
        out = {
            "train": _metrics(labels, np.asarray(flags, bool)),
            "validation": _at(s, s_val[~val_labels], labels) if (~val_labels).any() else None,
            "equal": _at(s, s[~labels], labels),
        }
        out["auc"] = float(roc_auc_score(labels, s)) if 0 < labels.sum() < len(labels) else None
        return out

    out: dict[str, Any] = {"lof": score(lof, slice(0, base_dims))}
    for setting in SETTINGS:
        allowed = [
            t for t in prepared
            if setting == "seen" or (setting == "unseen_type" and t != target)
            or (setting == "unseen_category" and CATEGORIES[t] != CATEGORIES[target])
        ]
        rows = [_sample(prepared[t]["attack_rows"], seed) for t in allowed if len(prepared[t]["attack_rows"])]
        if not rows:
            continue
        attack_rows = np.vstack(rows)
        forest = SupervisedDetector(benign, attack_rows, seed)
        forest_plus = PlausibleForest(benign, attack_rows, seed)
        detectors = {
            "forest": forest,
            "forest_plus": forest_plus,
            "hybrid": HybridDetector(forest, lof, benign, base_dims),
            "hybrid_plus": HybridPlus(forest_plus, lof, benign, base_dims),
            "plausibility_knn": _ProbabilityDetector(
                "plausibility_knn",
                make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance")),
                plausibility, benign, attack_rows),
        }
        out[setting] = {name: score(det) for name, det in detectors.items()}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--window-seconds", type=float, default=1500.0)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--output", default="results/ml/veremi-equal-fpr.json")
    args = parser.parse_args(argv)
    root = args.root or data_root() / "veremi"
    attacks = list(CATEGORIES)
    raw = {a: read_veremi(root / f"{a}_1416.zip", duration_s=None) for a in attacks}
    report: dict[str, Any] = {
        "experiment": "veremi_equal_fpr", "generated_at": datetime.now(UTC).isoformat(),
        "attacks": attacks, "windows": args.windows, "window_seconds": args.window_seconds,
        "target_fpr": TARGET_FPR, "units": [],
    }
    for w in range(args.windows):
        windows = {a: _window(raw[a], w, args.window_seconds) for a in attacks}
        prepared = {a: prepare(msgs, a) for a, msgs in windows.items() if len(msgs) >= MIN_WINDOW_MESSAGES}
        for target in prepared:
            if not prepared[target]["test_labels"].any():
                continue
            scores = evaluate_window(prepared, target, seed=args.seed + w)
            report["units"].append({"window": w, "attack": target, "scores": scores})
            print(f"window {w} {target} done", flush=True)
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
