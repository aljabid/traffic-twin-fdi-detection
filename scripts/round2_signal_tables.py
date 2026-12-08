from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "ml"


def load(*names: str) -> dict:
    out: dict = {}
    for name in names:
        out.update(json.loads((ROOT / name).read_text(encoding="utf8"))["conditions"])
    return out


HYBRID = load("signal-response.json", "signal-weaker.json")
FOREST = load("signal-response-forest.json", "signal-weaker-forest.json")
HALF = load("signal-corroboration.json")
COVER = load("signal-corroboration-coverage.json")
TWIN = np.array(HYBRID["twin"]["runs"])


def signed(x: float) -> str:
    return ("+" if x >= 0 else "$-$") + f"{abs(x):.1f}"


def interval(diff: np.ndarray) -> str:
    rng = np.random.default_rng(0)
    boot = [rng.choice(diff, diff.size).mean() for _ in range(10000)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return f"{signed(diff.mean())} [{signed(low)}, {signed(high)}]"


def cell(conditions: dict, key: str, ref: str = "twin") -> tuple[str, int]:
    diff = np.array(conditions[key]["runs"]) - np.array(conditions[ref]["runs"])
    return interval(diff), int((diff > 0).sum())


def shared(key: str, name: str) -> str:
    a, _ = cell(HYBRID, key)
    b, _ = cell(FOREST, key)
    assert a == b, (key, a, b)
    return f"{name} & \\multicolumn{{2}}{{c}}{{{a}}} \\\\"


def both(key: str, name: str) -> str:
    return f"{name} & {cell(HYBRID, key)[0]} & {cell(FOREST, key)[0]} \\\\"


def signal_table() -> list[str]:
    return [
        shared("fixed", "fixed plan (twin ignored)"),
        shared("attack10", "10 liars"),
        shared("attack20", "20 liars"),
        shared("attack40", "40 liars"),
        shared("attack40@0.5", "40 liars, half strength"),
        shared("attack40@0.25", "40 liars, quarter strength"),
        "\\midrule",
        both("attack40/first-flag-permanent", "revocation at the first flag"),
        both("attack40/count-permanent", "count limit, revocation"),
        both("attack40/count-graduated", "count limit, graduated"),
        both("attack40/cusum-graduated", "cumulative sum, graduated"),
        "\\midrule",
        both("attack40@0.5/count-graduated", "half strength, count, graduated"),
        both("attack40@0.5/cusum-graduated", "half strength, cum.\\ sum, graduated"),
        both("attack40@0.25/count-graduated", "quarter strength, count, graduated"),
        both("attack40@0.25/cusum-graduated", "quarter strength, cum.\\ sum, graduated"),
        "\\midrule",
        both("clean/first-flag-permanent", "no liars, revocation at the first flag"),
        both("clean/count-graduated", "no liars, count limit, graduated"),
        both("clean/cusum-graduated", "no liars, cumulative sum, graduated"),
    ]


def signal_facts() -> list[str]:
    out = []
    for det, c in (("hybrid", HYBRID), ("forest", FOREST)):
        for s in ("attack40", "attack40@0.5", "attack40@0.25"):
            for p in ("count-graduated", "cusum-graduated"):
                txt, worse = cell(c, f"{s}/{p}", ref=s)
                r = c[f"{s}/{p}"]["response"]
                out.append(f"{det:7s} {s:14s} {p:16s} vs none {txt} (worse {worse}/10)"
                           f" med {r['median_delay_s']} c300 {r['contained_300s']:.2f} expo {r['exposure']:.3f}"
                           f" honest susp {r['honest_ever_suspended']:.3f} revoked {r['honest_revoked']:.3f}"
                           f" worse-than-twin {cell(c, f'{s}/{p}')[1]}/10")
        for k in ("clean/count-graduated", "clean/cusum-graduated", "clean/first-flag-permanent",
                  "attack40/first-flag-permanent", "attack40/count-permanent"):
            r = c[k]["response"]
            out.append(f"{det:7s} {k:30s} honest susp {r['honest_ever_suspended']:.3f} "
                       f"revoked {r['honest_revoked']:.3f} c300 {r.get('contained_300s', 0):.2f} "
                       f"med {r.get('median_delay_s')}")
    return out


CASES = [("attack10", "10 liars"), ("attack20", "20 liars"), ("attack40", "40 liars"),
         ("attack40@0.5", "40 liars, half strength"), ("attack40@0.25", "40 liars, quarter strength"),
         ("attack40~b", "40 liars below the sensor threshold"), ("clean", "no liars")]
LABELS = (None, "spot25", "spot", "spot100")


def source(label: str) -> dict:
    return HALF if label in ("spot", "forest+spot") else COVER


def added(case: str, label: str | None) -> str:
    if label is None:
        if case == "clean":
            return "0"
        if case.endswith("~b"):
            return interval(np.array(HALF[case]["added_runs"]))
        return interval(np.array(HYBRID[case]["runs"]) - TWIN)
    return interval(np.array(source(label)[f"{case}/{label}"]["added_runs"]))


def response(case: str, label: str, key: str) -> float:
    return source(label)[f"{case}/{label}"]["response"][key]


def corroboration_table() -> list[str]:
    rows = [f"{name} & " + " & ".join(added(case, lab) for lab in LABELS) + r" \\" for case, name in CASES]
    rows.append(r"\midrule")
    for case, name in CASES[:-1]:
        rows.append(f"{name}: contained within 5 min (\\%) & -- & "
                    + " & ".join(f"{100 * response(case, lab, 'contained_300s'):.0f}" for lab in LABELS[1:])
                    + r" \\")
    rows.append(r"\midrule")
    rows.append("no liars: honest service lost (\\%) & 0 & "
                + " & ".join(f"{100 * response('clean', lab, 'honest_service_loss'):.2f}" for lab in LABELS[1:])
                + r" \\")
    rows.append("no liars: honest vehicles revoked (\\%) & 0 & "
                + " & ".join(f"{100 * response('clean', lab, 'honest_revoked'):.1f}" for lab in LABELS[1:])
                + r" \\")
    return rows


def corroboration_facts() -> list[str]:
    out = ["% facts for the text"]
    for lab in LABELS[1:]:
        for case, _ in CASES:
            r = source(lab)[f"{case}/{lab}"]["response"]
            out.append(f"% {lab:8s} {case:14s} median_delay {r.get('median_delay_s', float('nan')):7.1f} "
                       f"contained60 {r.get('contained_60s', float('nan')):.2f} "
                       f"ever {r.get('contained_ever', float('nan')):.2f} "
                       f"honest_susp {r['honest_ever_suspended']:.3f} revoked {r['honest_revoked']:.4f} "
                       f"loss {r['honest_service_loss']:.4f} exposure {r.get('exposure', float('nan')):.3f}")
    for case in ("clean", "attack40", "attack40@0.25", "attack40~b"):
        key = f"{case}/forest+spot"
        if key in HALF:
            r = HALF[key]["response"]
            out.append(f"% forest+spot {case:14s} added {added(case, 'forest+spot')} "
                       f"revoked {r['honest_revoked']:.3f} loss {r['honest_service_loss']:.4f} "
                       f"susp {r['honest_ever_suspended']:.3f} "
                       f"contained300 {r.get('contained_300s', float('nan')):.2f}")
    return out


if __name__ == "__main__":
    print("%% signal-control table")
    print("\n".join(signal_table()))
    print()
    print("\n".join(signal_facts()))
    print("\n%% corroboration table")
    print("\n".join(corroboration_table()))
    print()
    print("\n".join(corroboration_facts()))
