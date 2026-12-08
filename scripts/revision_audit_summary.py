from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_city_security.evaluation.real_datasets import data_root
from smart_city_security.iot_sim.adversary import (
    F2MD_ATTACKS,
    NOVEL_ATTACKS,
    NOVEL_ATTACKS_2,
    REHEARSAL_ATTACKS,
)

SETS = {"known": REHEARSAL_ATTACKS, "novel A": NOVEL_ATTACKS, "novel B": NOVEL_ATTACKS_2, "set C": F2MD_ATTACKS}
SETS["all 15"] = tuple(f for s in SETS.values() for f in s)
PLANNED = ("static", "gradient", "grid")
ATTACKERS = ("planned", "surrogate", "informed")
GOALS = ("congestion_spoof", "clear_road_spoof")
SOURCES = ("sumo", "ngsim", "pneuma")


def value(attack: dict, attacker: str, measure: str) -> float:
    if attacker != "planned":
        return attack[attacker][measure]
    values = [attack[m][measure] for m in PLANNED if measure in attack[m]]
    return min(values) if measure == "f1" else max(values)


def combine(by_stream: dict[str, float], rng: np.random.Generator | None = None) -> float:
    means = []
    for source in SOURCES:
        values = [v for s, v in by_stream.items() if s.startswith(source)]
        if values:
            means.append(np.mean(rng.choice(values, len(values)) if rng else values))
    return float(np.mean(means))


def interval(by_stream: dict[str, float], rounds: int = 2000) -> list[float]:
    rng = np.random.default_rng(0)
    return [round(float(q), 4) for q in np.quantile([combine(by_stream, rng) for _ in range(rounds)], [0.025, 0.975])]


def describe(by_stream: dict[str, float]) -> dict:
    return {"mean": round(combine(by_stream), 4), "ci95": interval(by_stream), "streams": len(by_stream),
            **{source: round(float(np.mean(v)), 4) for source in SOURCES
               if (v := [x for s, x in by_stream.items() if s.startswith(source)])}}


def paired(a: dict[str, float], b: dict[str, float]) -> dict:
    common = sorted(set(a) & set(b))
    difference = {s: a[s] - b[s] for s in common}
    values = np.array(list(difference.values()))
    return {**describe(difference), "better": int((values > 0).sum()),
            "p_wilcoxon": float(wilcoxon(values).pvalue) if len(values) > 5 and values.any() else None}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--units", type=Path, default=data_root() / "revision" / "attacker_audit")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ml" / "attacker-audit.json")
    args = parser.parse_args()
    units: dict[str, dict[str, dict]] = defaultdict(dict)
    plain = {f.stem.partition("_")[2]: json.loads(f.read_text(encoding="utf-8"))
             for f in args.units.glob("undefended_*.json")}
    for file in sorted(f for f in args.units.glob("*.json")
                       if not f.name.startswith("undefended_") and "_surrogate-" not in f.name):
        unit = json.loads(file.read_text(encoding="utf-8"))
        units[unit["detector"]][unit["stream"]] = unit
    report: dict = {"units": {d: len(u) for d, u in units.items()}, "families": {}, "devices": {}, "benign": {},
                    "paired_f1": {}}
    table: dict = defaultdict(dict)
    report["undefended_twin_speed_error"] = {
        **{g: describe({s: float(np.mean([a[f]["twin_speed_error"] for f in fs])) for s, a in plain.items()})
           for g, fs in SETS.items()},
        **{f"{p}/{c}": describe({s: float(np.mean([a[f"{g}/{p}/{c}"]["twin_speed_error"] for g in GOALS]))
                                 for s, a in plain.items()})
           for p in ("scattered", "focused") for c in ("fields", "joint")}}
    for detector, streams in units.items():
        report["benign"][detector] = {k: describe({s: u["benign"][k] for s, u in streams.items()})
                                      for k in ("false_positive_rate", "twin_speed_error")}
        block = report["families"][detector] = {}
        for attacker in ATTACKERS:
            for measure in ("f1", "recall", "false_positive_rate", "twin_speed_error", "undetected_strength"):
                if attacker == "planned" and measure != "f1" and measure != "twin_speed_error":
                    continue
                for group, families in SETS.items():
                    by_stream = {s: float(np.mean([value(u["attacks"][f], attacker, measure) for f in families]))
                                 for s, u in streams.items()}
                    block.setdefault(attacker, {}).setdefault(measure, {})[group] = describe(by_stream)
                    if measure == "f1":
                        table[attacker, group][detector] = by_stream
        block = report["devices"][detector] = {}
        for placement in ("scattered", "focused"):
            for craft in ("fields", "joint"):
                for attacker in ("surrogate", "informed"):
                    for measure in ("f1", "recall", "undetected_strength", "twin_speed_error"):
                        block.setdefault(f"{placement}/{craft}", {}).setdefault(attacker, {})[measure] = describe({
                            s: float(np.mean([u["attacks"][f"{g}/{placement}/{craft}"][attacker][measure]
                                              for g in GOALS])) for s, u in streams.items()})
    for (attacker, group), rows in table.items():
        report["paired_f1"][f"{attacker}/{group}"] = {
            f"{d} - {reference}": paired(v, rows[reference])
            for reference in ("forest", "forest_plus", "hybrid_plus") if reference in rows
            for d, v in rows.items() if d != reference}
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(f"{'F1':26s}" + "".join(f"{a[:8]:>8s}/{g:8s}" for a in ATTACKERS for g in ("known", "all 15")))
    for detector, block in report["families"].items():
        cells = "".join(f"{block[a]['f1'][g]['mean']:17.3f}" for a in ATTACKERS for g in ("known", "all 15"))
        print(f"{detector:22s}{report['units'][detector]:4d}{cells}   benign fpr "
              f"{report['benign'][detector]['false_positive_rate']['mean']:.3f}")
    print(f"\n{'informed, whole devices':26s}" + "".join(f"{p:>18s}" for p in report["devices"][detector]))
    for detector, block in report["devices"].items():
        print(f"{detector:26s}" + "".join(
            f"{c['informed']['undetected_strength']['mean']:9.2f} {c['informed']['twin_speed_error']['mean']:8.2f}"
            for c in block.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
