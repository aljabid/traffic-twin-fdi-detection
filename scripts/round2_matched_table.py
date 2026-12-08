from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "ml"
OWN = json.loads((ROOT / "attacker-audit.json").read_text(encoding="utf8"))
MATCHED = json.loads((ROOT / "attacker-audit-matched.json").read_text(encoding="utf8"))
ROWS = (("plausibility forest", "forest_plus"),
        ("\\quad without twin residuals", "forest_plus_no_twin"),
        ("\\quad + Kalman innovations", "plus_kalman"),
        ("\\quad + calibrated-twin innovations", "plus_motion"),
        ("\\quad without occupancy", "forest_plus_no_occupancy"),
        ("\\quad rehearsing the informed attacker", "hardened"),
        ("Hybrid+", "hybrid_plus"),
        ("supervised forest (no checks)", "forest"),
        ("LSTM", "lstm"),
        ("transformer", "transformer"))
CELLS = (("planned", "known"), ("planned", "all 15"), ("surrogate", "all 15"), ("informed", "all 15"))
CHECKS = (
    ("2 forest_plus - hybrid_plus, planned all 15", "planned", "all 15", "forest_plus - hybrid_plus"),
    ("2b hybrid_plus - forest_plus, planned known", "planned", "known", "hybrid_plus - forest_plus"),
    ("3 forest_plus - forest, planned all 15", "planned", "all 15", "forest_plus - forest"),
    ("3b forest_plus - forest, planned known", "planned", "known", "forest_plus - forest"),
    ("4 lstm - forest_plus, planned all 15", "planned", "all 15", "lstm - forest_plus"),
    ("4 transformer - forest_plus, planned all 15", "planned", "all 15", "transformer - forest_plus"),
    ("5 no_twin - forest_plus, surrogate all 15", "surrogate", "all 15", "forest_plus_no_twin - forest_plus"),
    ("x plus_motion - forest_plus, surrogate all 15", "surrogate", "all 15", "plus_motion - forest_plus"),
    ("x forest_plus - forest, informed all 15", "informed", "all 15", "forest_plus - forest"),
    ("x hybrid_plus - forest_plus, surrogate all 15", "surrogate", "all 15", "hybrid_plus - forest_plus"))


def f1(report: dict, det: str, tier: str, group: str) -> float:
    return report["families"][det][tier]["f1"][group]["mean"]


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def paired_lines(report: dict, key: str, ref: str) -> list[str]:
    out = []
    for tier, group in CELLS + (("planned", "set C"), ("surrogate", "known"), ("informed", "known")):
        p = report["paired_f1"][f"{tier}/{group}"].get(f"{key} - {ref}")
        if p:
            out.append(f"{tier[:4]}/{group}: {p['mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] "
                       f"{p['better']}/{p['streams']} S{p['sumo']:+.3f} N{p['ngsim']:+.3f} P{p['pneuma']:+.3f}")
    return out


def check(report: dict, attacker: str, group: str, key: str) -> str:
    p = report["paired_f1"].get(f"{attacker}/{group}", {}).get(key)
    if p is None:
        return "n/a"
    return (f"{p['mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] better {p['better']}/{p['streams']} "
            f"p={p['p_wilcoxon']}")


def main() -> None:
    print("% rows: matched F1 (own-threshold F1 in the audit table) and false alarms own -> matched")
    for label, det in ROWS:
        cells = " & ".join(f"{f1(MATCHED, det, t, g):.3f}" for t, g in CELLS)
        print(f"{label} & {cells} & {pct(OWN['benign'][det]['false_positive_rate']['mean'])} & "
              f"{pct(MATCHED['benign'][det]['false_positive_rate']['mean'])} \\\\")
    print("\n% largest change of any F1 cell, own -> matched")
    for _, det in ROWS:
        d = [f1(MATCHED, det, t, g) - f1(OWN, det, t, g) for t, g in CELLS]
        print(f"%  {det:26s} " + " ".join(f"{x:+.3f}" for x in d))
    for ref in ("forest_plus", "forest"):
        print(f"\n% paired against {ref}: own | matched")
        for _, det in ROWS:
            if det == ref:
                continue
            print(f"%  {det}")
            for a, b in zip(paired_lines(OWN, det, ref), paired_lines(MATCHED, det, ref), strict=False):
                print(f"%     own {a}\n%     mat {b}")
    print("\n% matched benign rate per detector: mean, per source")
    for _, det in ROWS:
        b = MATCHED["benign"][det]["false_positive_rate"]
        print(f"%  {det:26s} {b['mean']:.4f} S{b['sumo']:.4f} N{b['ngsim']:.4f} P{b['pneuma']:.4f}")
    print("\nPre-registered checks (own -> matched):")
    for label, attacker, group, key in CHECKS:
        print(f"  {label}\n     own     {check(OWN, attacker, group, key)}\n"
              f"     matched {check(MATCHED, attacker, group, key)}")


if __name__ == "__main__":
    main()
