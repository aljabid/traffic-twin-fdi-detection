from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIX = ["sumo-1", "sumo-6", "ngsim-1", "ngsim-3", "pneuma-1", "pneuma-6"]
VARIANTS = ("w32", "w128", "s4", "s16")


def unit(path: Path) -> tuple:
    d = json.loads(path.read_text(encoding="utf8"))
    types = [k for k in d["attacks"] if "/" not in k]
    assert len(types) == 15, types
    planned = np.mean([min(d["attacks"][t][a]["f1"] for a in ("static", "gradient", "grid")) for t in types])
    surrogate = np.mean([d["attacks"][t]["surrogate"]["f1"] for t in types])
    informed = np.mean([d["attacks"][t]["informed"]["f1"] for t in types])
    return (planned, surrogate, informed, d["benign"]["false_positive_rate"], d.get("parameters"),
            d.get("scoring_ms_per_message"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--units", type=Path, default=ROOT / "results" / "ml" / "attacker_audit_units")
    parser.add_argument("--variants", type=Path, default=ROOT / "results" / "ml" / "sequence_variants_units")
    args = parser.parse_args(argv)
    every = sorted({p.name.split("_")[0] for p in args.units.glob("*_forest_plus.json")})
    print(f"check on all {len(every)} streams:",
          np.round(np.mean([unit(args.units / f"{s}_forest_plus.json")[:4] for s in every], axis=0), 3))
    for model in ("lstm", "transformer"):
        print("check", model, np.round(np.mean([unit(args.units / f"{x}_{model}.json")[:4] for x in every], axis=0), 3))
    detectors = [("forest_plus", args.units)]
    for model in ("lstm", "transformer"):
        detectors += [(model, args.units)] + [(f"{model}_{v}", args.variants) for v in VARIANTS]
    print(f"{'six streams':18s} planned surrogate informed fpr params ms")
    for name, folder in detectors:
        rows = [unit(folder / f"{s}_{name}.json") for s in SIX]
        a = np.array([r[:4] for r in rows])
        ms = np.mean([r[5] for r in rows]) if rows[0][5] is not None else float("nan")
        print(f"{name:18s} {a[:, 0].mean():.3f} {a[:, 1].mean():.3f} {a[:, 2].mean():.3f} {a[:, 3].mean():.3f} "
              f"{rows[0][4]} {ms:.3f}  planned range {a[:, 0].min():.3f}-{a[:, 0].max():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
