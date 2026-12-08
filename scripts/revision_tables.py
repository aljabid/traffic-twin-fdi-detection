from __future__ import annotations

import json
import sys
from pathlib import Path

INDENT = r"\quad "
END = r" \\"
NAMES = {"forest_plus": "plausibility forest", "forest": "supervised forest (no checks)", "hybrid_plus": "Hybrid+",
         "hybrid": "hybrid", "lof": "LOF", "gradient_boosting": "gradient boosting",
         "plausibility_knn": "plausibility + kNN", "kalman_chi2": "Kalman + chi-squared", "lstm": "LSTM",
         "transformer": "transformer", "plus_kalman": INDENT + "+ Kalman innovations",
         "plus_motion": INDENT + "+ calibrated-twin innovations",
         "forest_plus_no_occupancy": INDENT + "without occupancy",
         "forest_plus_after": INDENT + "+ messages after a lie", "hardened": INDENT + "rehearsing the informed attacker",
         "hybrid_plus_no_occupancy": INDENT + "without occupancy", "hybrid_plus_after": INDENT + "+ messages after a lie",
         "forest_plus_no_twin": INDENT + "without twin residuals", "forest_lstm": "plausibility forest + LSTM, fused",
         "forest_transformer": "plausibility forest + transformer, fused"}
ORDER = (("forest_plus", "forest_plus_no_twin", "plus_kalman", "plus_motion", "forest_plus_no_occupancy", "forest_plus_after", "hardened"),
         ("hybrid_plus", "hybrid_plus_no_occupancy", "hybrid_plus_after"),
         ("forest", "hybrid", "lof", "gradient_boosting", "plausibility_knn", "kalman_chi2", "lstm", "transformer"),
         ("forest_lstm", "forest_transformer"))
GROUPS = ("known", "novel A", "novel B", "set C", "all 15")
DEVICES = ("forest_plus", "plus_motion", "hybrid_plus", "forest", "lstm", "transformer")
CASES = ("scattered/fields", "scattered/joint", "focused/fields", "focused/joint")
STREAMS = 26


def families(report: dict) -> list[str]:
    done = [d for block in ORDER for d in block if report["units"].get(d) == STREAMS]
    rows = {d: [report["families"][d]["planned"]["f1"][g]["mean"] for g in GROUPS]
            + [report["families"][d][a]["f1"]["all 15"]["mean"] for a in ("surrogate", "informed")] for d in done}
    best = [max(column) for column in zip(*rows.values(), strict=True)]
    lines = [r"\begin{tabular}{lcccccccc}\toprule",
             r" & \multicolumn{5}{c}{planned attackers (worst of three)} & surrogate & informed & false" + END,
             "Detector & known & novel A & novel B & set C & all 15 & all 15 & all 15 & alarms" + END]
    for block in ORDER:
        lines.append(r"\midrule")
        for d in block:
            if d not in done:
                lines.append(f"% pending: {d}, {report['units'].get(d, 0)} of {STREAMS} streams")
                continue
            cells = [rf"\textbf{{{v:.3f}}}" if v == b else f"{v:.3f}" for v, b in zip(rows[d], best, strict=True)]
            rate = 100 * report["benign"][d]["false_positive_rate"]["mean"]
            lines.append(f"{NAMES[d]} & {' & '.join(cells)} & {rate:.1f}" + r"\%" + END)
    return [*lines, r"\bottomrule\end{tabular}"]


def devices(report: dict) -> list[str]:
    lines = [r"\begin{tabular}{lcccccccc}\toprule",
             r" & \multicolumn{4}{c}{surrogate attacker} & \multicolumn{4}{c}{informed attacker}" + END,
             r" & \multicolumn{2}{c}{scattered} & \multicolumn{2}{c}{focused}" * 2 + END,
             "Detector" + " & fields & joint" * 4 + END + r" \midrule"]
    for d in DEVICES:
        cells = [f"{report['devices'][d][c][a]['f1']['mean']:.2f} / "
                 f"{report['devices'][d][c][a]['undetected_strength']['mean']:.2f}"
                 for a in ("surrogate", "informed") for c in CASES]
        lines.append(f"{NAMES[d]} & {' & '.join(cells)}" + END)
    return [*lines, r"\bottomrule\end{tabular}"]


def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).write_text("\n".join(["% families", *families(report), "", "% devices", *devices(report), ""]),
                                 encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
