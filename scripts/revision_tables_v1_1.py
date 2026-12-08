from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smart_city_security.iot_sim.adversary import (
    NOVEL_ATTACKS,
    NOVEL_ATTACKS_2,
    REHEARSAL_ATTACKS,
)

SOURCES = ("sumo", "ngsim", "pneuma")
ALL = [*REHEARSAL_ATTACKS, *NOVEL_ATTACKS, *NOVEL_ATTACKS_2]
GROUPS = {"known": list(REHEARSAL_ATTACKS), "novel_a": list(NOVEL_ATTACKS), "novel_b": list(NOVEL_ATTACKS_2),
          "all_ten": ALL}
TABLE2 = ("hybrid_plus", "hybrid", "gradient_boosting", "forest", "plausibility_knn", "lof", "kalman_chi2")


def cells(results: Path, prefixes: list[str]) -> dict:
    out: dict = {}
    for p in prefixes:
        for s in SOURCES:
            report = json.loads((results / f"{p}-{s}.json").read_text(encoding="utf-8"))
            for source, block in report["datasets"].items():
                for unit in block["units"]:
                    for det, scores in unit["scores"].items():
                        row = out.setdefault(det, {}).setdefault((source, unit["seed"]), {})
                        row.update({a: v["worst_case"] for a, v in scores.items()})
    return out


def leave_out(results: Path) -> dict:
    out: dict = {}
    for s in SOURCES:
        loo = json.loads((results / f"leave-one-out-{s}.json").read_text(encoding="utf-8"))
        lco = json.loads((results / f"leave-category-out-{s}.json").read_text(encoding="utf-8"))
        for unit in loo["datasets"][s]["units"]:
            for setting in ("seen", "unseen"):
                for det, scores in unit[setting].items():
                    out.setdefault(setting, {}).setdefault(det, {})[(s, unit["seed"])] = {
                        a: v["worst_case"] for a, v in scores.items()}
            out.setdefault("seen", {}).setdefault("lof", {})[(s, unit["seed"])] = {
                a: v["worst_case"] for a, v in unit["lof"].items()}
        for unit in lco["datasets"][s]["units"]:
            for det, scores in unit["unseen_category"].items():
                out.setdefault("category", {}).setdefault(det, {})[(s, unit["seed"])] = {
                    a: v["worst_case"] for a, v in scores.items()}
    return out


def unit_means(table: dict, attacks: list[str]) -> dict:
    return {k: float(np.mean([v[a] for a in attacks])) for k, v in table.items()}


def summary(values: list[float]) -> dict:
    return {"mean": round(float(np.mean(values)), 3), "n": len(values)}


def paired(a: dict, b: dict, keys: list) -> dict:
    d = np.array([a[k] - b[k] for k in keys])
    rng = np.random.default_rng(0)
    boot = rng.choice(d, (10_000, len(d)), replace=True).mean(axis=1)
    sd = d.std(ddof=1)
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return {"mean_diff": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(boot, 0.025)), 4),
                                                           round(float(np.quantile(boot, 0.975)), 4)],
            "cohen_dz": round(float(d.mean() / sd), 2) if sd > 0 else None,
            "units_better": f"{int((d > 0).sum())}/{len(d)}", "wilcoxon_p": p}


def by_source(keys: list) -> dict:
    return {"pooled": keys, **{s: [k for k in keys if k[0] == s] for s in SOURCES}}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "ml")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ml" / "revision-per-source.json")
    args = parser.parse_args()
    out: dict = {}

    design = cells(args.results, ["sota", "hybrid", "hybrid-confirm", "hybrid-novel2", "hybrid-plus"])
    t2: dict = {}
    for det in TABLE2:
        for g, attacks in GROUPS.items():
            m = unit_means(design[det], attacks)
            for scope, keys in by_source(sorted(m)).items():
                t2.setdefault(det, {}).setdefault(g, {})[scope] = summary([m[k] for k in keys])
    out["table2_per_source"] = t2

    confirm = cells(args.results, ["hybrid-plus-confirm"])
    t3: dict = {}
    for det in confirm:
        for g, attacks in GROUPS.items():
            m = unit_means(confirm[det], attacks)
            for scope, keys in by_source(sorted(m)).items():
                t3.setdefault(det, {}).setdefault(g, {})[scope] = summary([m[k] for k in keys])
    out["table3_per_source"] = t3

    lo = leave_out(args.results)
    t1: dict = {}
    for det in ("forest", "forest_plus", "hybrid", "hybrid_plus", "lof"):
        for setting in ("seen", "unseen", "category"):
            if det not in lo.get(setting, {}):
                continue
            m = unit_means(lo[setting][det], ALL)
            for scope, keys in by_source(sorted(m)).items():
                t1.setdefault(det, {}).setdefault(setting, {})[scope] = summary([m[k] for k in keys])
    out["table1_per_source"] = t1

    effects: dict = {}

    def add(name: str, a_tab: dict, b_tab: dict, attacks: list[str]) -> None:
        a, b = unit_means(a_tab, attacks), unit_means(b_tab, attacks)
        keys = sorted(set(a) & set(b))
        effects[name] = {scope: paired(a, b, ks) for scope, ks in by_source(keys).items()}

    add("hybrid_minus_forest_known", design["hybrid"], design["forest"], GROUPS["known"])
    add("hybrid_minus_forest_novel_a", design["hybrid"], design["forest"], GROUPS["novel_a"])
    add("hybrid_minus_forest_novel_b", design["hybrid"], design["forest"], GROUPS["novel_b"])
    add("hybridplus_minus_forest_all_ten", design["hybrid_plus"], design["forest"], ALL)
    add("hybridplus_minus_plausknn_all_ten", design["hybrid_plus"], design["plausibility_knn"], ALL)
    add("confirm_hybridplus_minus_hybrid_all_ten", confirm["hybrid_plus"], confirm["hybrid"], ALL)
    add("confirm_hybridplus_minus_plausknn_all_ten", confirm["hybrid_plus"], confirm["plausibility_knn"], ALL)
    add("confirm_hybridplus_minus_plausforest_all_ten", confirm["hybrid_plus"], confirm["forest_plus"], ALL)
    add("category_hybridplus_minus_forest", lo["category"]["hybrid_plus"], lo["category"]["forest"], ALL)
    out["paired_effects"] = effects

    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")

    def row(tab: dict, det: str, g: str) -> str:
        return " ".join(f"{tab[det][g][sc]['mean']:.3f}" for sc in ("pooled", *SOURCES))

    print("Table 2 per source (pooled sumo ngsim pneuma)")
    for det in TABLE2:
        print(f"  {det:18s} " + " | ".join(f"{g}: {row(t2, det, g)}" for g in GROUPS))
    print("Table 1 per source")
    for det, per_source in t1.items():
        print(f"  {det:12s} " + " | ".join(f"{s}: {row(t1, det, s)}" for s in per_source))
    print("Paired effects")
    for name, scopes in effects.items():
        print(f"  {name}")
        for sc, e in scopes.items():
            print(f"     {sc:7s} {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
