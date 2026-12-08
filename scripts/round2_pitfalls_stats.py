from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "ml"
ATTACKS = ("congestion_spoof", "replay_stale")


def read(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def interval(diff, rng) -> tuple[float, float, float]:
    diff = np.asarray(diff)
    boots = [rng.choice(diff, len(diff)).mean() for _ in range(10000)]
    return diff.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def diff_text(diff, rng) -> str:
    mean, low, high = interval(diff, rng)
    return f"diff {mean:.3f} [{low:.3f}, {high:.3f}]"


def main() -> None:
    rng = np.random.default_rng(0)
    net = read("network-ngsim.json")["datasets"]["ngsim"]["units"]
    pi = [np.mean([u["results"]["divergence=false/ideal"][a]["worst_case"] for a in ATTACKS]) for u in net]
    ph = [np.mean([u["results"]["divergence=false/hrllc"][a]["worst_case"] for a in ATTACKS]) for u in net]
    print(f"published ordering: ideal {np.mean(pi):.3f} hrllc {np.mean(ph):.3f} (n={len(net)})")
    for name in ("supervised-ngsim.json", "supervised-grid-ngsim.json"):
        s = read(name)["datasets"]["ngsim"]["units"]
        print(name, f"{np.mean([np.mean([v['adaptive'] for v in u['known'].values()]) for u in s]):.3f}",
              list(s[0]["known"].keys()))

    units = read("pitfalls-clean-ngsim.json")["units"]
    order = [u for u in units if u["task"] == "ordering"]
    mask = [u for u in units if u["task"] == "masking"]
    ideal, hrllc = ([np.mean([u[p][a]["worst_case"] for a in ATTACKS]) for u in order] for p in ("ideal", "hrllc"))
    print(f"\nclean ordering: ideal {np.mean(ideal):.3f} hrllc {np.mean(hrllc):.3f} n={len(order)}",
          diff_text(np.subtract(hrllc, ideal), rng))
    for s in sorted({u["stream"] for u in order}):
        a = [np.mean([u["ideal"][x]["worst_case"] for x in ATTACKS]) for u in order if u["stream"] == s]
        b = [np.mean([u["hrllc"][x]["worst_case"] for x in ATTACKS]) for u in order if u["stream"] == s]
        print(f"  {s}: {np.mean(a):.3f} -> {np.mean(b):.3f}")
    gradient, grid = ([np.mean(list(u[k].values())) for u in mask] for k in ("gradient", "grid"))
    print(f"clean masking: gradient {np.mean(gradient):.3f} grid {np.mean(grid):.3f} n={len(mask)}",
          diff_text(np.subtract(grid, gradient), rng))
    for s in sorted({u["stream"] for u in mask}):
        a = [np.mean(list(u["gradient"].values())) for u in mask if u["stream"] == s]
        b = [np.mean(list(u["grid"].values())) for u in mask if u["stream"] == s]
        print(f"  {s}: {np.mean(a):.3f} -> {np.mean(b):.3f}")


if __name__ == "__main__":
    main()
