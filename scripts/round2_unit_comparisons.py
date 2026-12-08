from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_city_security.evaluation.independent_streams import STREAMS
from smart_city_security.integration.attacker_audit import FAMILIES

SOURCES = ("sumo", "ngsim", "pneuma")
PLANNED = ("static", "gradient", "grid")
TIERS = ("planned", "surrogate", "informed", "forest-surrogate")
UNITS = ROOT / "results" / "ml" / "attacker_audit_units"


def units(name: str, tier: str = "planned", order: tuple[str, ...] | None = None) -> dict[str, dict]:
    suffix = "_surrogate-forest" if tier == "forest-surrogate" else ""
    found = {}
    for f in sorted(UNITS.glob(f"*_{name}{suffix}.json")):
        if f.name == f"{f.name.split('_')[0]}_{name}{suffix}.json":
            found[f.name.split("_")[0]] = json.loads(f.read_text(encoding="utf8"))
    if order is not None:
        return {s: found[s] for s in order if s in found}
    return found


def family_f1(attacks: dict, family: str, tier: str) -> float:
    a = attacks[family]
    if tier == "planned":
        return min(a[m]["f1"] for m in PLANNED)
    if tier == "forest-surrogate":
        return a["f1"]
    return a[tier]["f1"]


def score(name: str, tier: str, order: tuple[str, ...] | None = None) -> dict[str, float]:
    return {s: float(np.mean([family_f1(u["attacks"], f, tier) for f in FAMILIES]))
            for s, u in units(name, tier, order).items()}


def balanced(d: dict[str, float], rng: np.random.Generator | None = None) -> float:
    parts = []
    for g in SOURCES:
        v = np.array([x for k, x in d.items() if k.split("-")[0] == g])
        if len(v):
            parts.append(np.mean(rng.choice(v, len(v)) if rng is not None else v))
    return float(np.mean(parts))


def interval(d: dict[str, float], rng: np.random.Generator) -> tuple[float, float]:
    lo, hi = np.quantile([balanced(d, rng) for _ in range(2000)], [0.025, 0.975])
    return lo, hi


def paired(a: dict[str, float], b: dict[str, float], rng: np.random.Generator) -> str:
    d = {k: a[k] - b[k] for k in a if k in b}
    lo, hi = interval(d, rng)
    return f"{balanced(d):+.3f} [{lo:+.3f},{hi:+.3f}] better {sum(v > 0 for v in d.values())}/{len(d)}"


def e1() -> None:
    print("E1. fused forest + LSTM against the plausibility forest")
    fl, fp = units("forest_lstm"), units("forest_plus")
    print("units forest_lstm", len(fl), "forest_plus", len(fp))
    for att in ("surrogate", "planned", "informed"):
        a = {s: float(np.mean([family_f1(fl[s]["attacks"], f, att) for f in FAMILIES])) for s in fl}
        b = {s: float(np.mean([family_f1(fp[s]["attacks"], f, att) for f in FAMILIES])) for s in fl}
        d = {s: a[s] - b[s] for s in fl}
        lo, hi = interval(d, np.random.default_rng(0))
        print(f"{att:9s} forest_lstm {balanced(a):.3f} forest_plus {balanced(b):.3f} diff {balanced(d):+.4f} "
              f"[{lo:+.4f},{hi:+.4f}] better {sum(v > 0 for v in d.values())}/{len(d)}")
    fpr = {s: fl[s]["benign"]["false_positive_rate"] for s in fl}
    print("benign FPR forest_lstm", round(balanced(fpr), 4), "max stream", round(max(fpr.values()), 4))
    print("benign FPR forest_plus", round(balanced({s: fp[s]["benign"]["false_positive_rate"] for s in fp}), 4))


def e2() -> None:
    print("\nE2. attacks planned on the plausibility forest and on a supervised forest")
    rng = np.random.default_rng(0)
    names = ["forest_plus", "forest", "hybrid_plus", "plus_motion", "lstm", "transformer", "forest_lstm",
             "forest_transformer"]
    res = {}
    print(f"{'detector':14s} {'plaus-surr':>10s} {'forest-surr':>12s} n")
    for n in names:
        a, b = score(n, "surrogate", STREAMS), score(n, "forest-surrogate", STREAMS)
        res[n] = b
        print(f"{n:14s} {balanced(a) if a else float('nan'):10.3f} {balanced(b) if b else float('nan'):12.3f} "
              f"{len(a)}/{len(b)}")
    print("paired vs forest_plus under forest surrogate (detector - forest_plus):")
    for n in names[1:]:
        print(f"  {n:14s} {paired(res[n], res['forest_plus'], rng).replace('better', 'better on')}")
    print("checks: forest_plus - forest (no checks) under forest surrogate:")
    print(f"  {paired(res['forest_plus'], res['forest'], rng).replace('better', 'better on')}")


def e5() -> None:
    rng = np.random.default_rng(0)
    twin = json.loads((ROOT / "results" / "ml" / "revision-twin-accuracy-round2.json")
                      .read_text(encoding="utf8"))["per_stream"]
    ladder = (("forest_plus_no_twin", "no twin"), ("forest_plus", "window twin"),
              ("plus_kalman", "+ Kalman"), ("plus_motion", "+ calibrated"))
    print("\nE5.1 LADDER (source-balanced F1; paired difference vs the step named)")
    for tier in TIERS:
        print(f"  [{tier}]")
        cells = {n: score(n, tier) for n, _ in ladder}
        for n, label in ladder:
            if cells[n]:
                print(f"    {label:14s} {balanced(cells[n]):.3f}  n={len(cells[n])}")
        for a, b in (("forest_plus", "forest_plus_no_twin"), ("plus_kalman", "forest_plus"),
                     ("plus_motion", "forest_plus"), ("plus_motion", "plus_kalman")):
            if cells[a] and cells[b]:
                print(f"    {a} - {b}: {paired(cells[a], cells[b], rng)}")

    print("\nE5.2 TWIN QUALITY vs GAIN (Spearman over streams; within-source in brackets)")
    gains = (("window", "forest_plus", "forest_plus_no_twin"), ("kalman", "plus_kalman", "forest_plus"),
             ("calibrated", "plus_motion", "forest_plus"))
    for tier in TIERS:
        for name, a, b in gains:
            sa, sb = score(a, tier), score(b, tier)
            common = sorted(k for k in sa if k in sb)
            if len(common) < 5:
                continue
            gain = [sa[k] - sb[k] for k in common]
            for err in ("speed", "position"):
                key = f"{name}_{err}"
                if key not in twin[common[0]]:
                    continue
                e = [twin[k][key] for k in common]
                rho, p = spearmanr(e, gain)
                inner = []
                for g in SOURCES:
                    idx = [i for i, k in enumerate(common) if k.startswith(g)]
                    r, _ = spearmanr([e[i] for i in idx], [gain[i] for i in idx])
                    inner.append(f"{g} {r:+.2f}")
                print(f"  {tier:16s} {name:10s} {err:8s} rho {rho:+.2f} p {p:.3f} n {len(common)}  "
                      f"({', '.join(inner)})")

    print("\nE5.3 PER FAMILY: plus_motion - forest_plus, source-balanced")
    for tier in TIERS:
        ua, ub = units("plus_motion", tier), units("forest_plus", tier)
        common = [k for k in ua if k in ub]
        if not common:
            continue
        row = []
        for f in FAMILIES:
            d = {k: family_f1(ua[k]["attacks"], f, tier) - family_f1(ub[k]["attacks"], f, tier) for k in common}
            row.append((f, balanced(d), sum(v > 0 for v in d.values()), sum(v < 0 for v in d.values())))
        print(f"  [{tier}] n={len(common)}")
        for f, m, up, down in sorted(row, key=lambda r: -r[1]):
            print(f"    {f:28s} {m:+.3f}  up {up:2d} down {down:2d}")


def main(argv: list[str] | None = None) -> int:
    global UNITS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--units", type=Path, default=UNITS)
    UNITS = parser.parse_args(argv).units
    e1()
    e2()
    e5()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
