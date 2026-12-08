from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "ml"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "figures" / "fig3_pitfalls_r2.png"
SOURCES = ("sumo", "ngsim", "pneuma")
LABELS = {"sumo": "SUMO", "ngsim": "NGSIM", "pneuma": "pNEUMA"}
DARK, GOLD, INK, GRID = "#3d3d3d", "#d39b1f", "#111111", "#dddddd"
FS = 11
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS - 1,
                     "legend.fontsize": FS - 1, "axes.edgecolor": INK, "text.color": INK,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def series():
    fixed, jitter, grad, grid = [], [], [], []
    for source in SOURCES:
        net = json.loads((RESULTS / f"network-{source}.json").read_text(encoding="utf-8"))
        units = next(iter(net["datasets"].values()))["units"]
        for preset, store in (("ideal", fixed), ("hrllc", jitter)):
            store.append(np.mean([u["results"][f"divergence=false/{preset}"][a]["worst_case"]
                                  for u in units for a in net["attacks"]]))
        for name, store in (("supervised", grad), ("supervised-grid", grid)):
            sup = json.loads((RESULTS / f"{name}-{source}.json").read_text(encoding="utf-8"))
            units = next(iter(sup["datasets"].values()))["units"]
            store.append(np.mean([s["adaptive"] for u in units for s in u["known"].values()]))
    return fixed, jitter, grad, grid


def main() -> Path:
    fixed, jitter, grad, grid = series()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.6, 2.75))
    x = np.arange(len(SOURCES))
    for ax, (left, right), (l_label, r_label), title, ylabel in (
        (ax_a, (fixed, jitter), ("fixed tie order", "randomised by 10 ms jitter"),
         "(a) Injected copies: tie order", "Mean worst-case F1"),
        (ax_b, (grad, grid), ("gradient attacker", "gradient-free grid attacker"),
         "(b) Tree model: attacker type", "Adaptive F1, known families"),
    ):
        ax.bar(x - 0.19, left, 0.36, color=DARK, label=l_label)
        ax.bar(x + 0.19, right, 0.36, color=GOLD, label=r_label)
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            ax.annotate(f"{a:.2f}", (i - 0.19, a), ha="center", va="bottom", fontsize=FS - 1.5)
            ax.annotate(f"{b:.2f}", (i + 0.19, b), ha="center", va="bottom", fontsize=FS - 1.5)
        ax.set_xticks(x, [LABELS[s] for s in SOURCES])
        ax.set_ylim(0, 0.95)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
        ax.set_title(title, loc="left", fontsize=FS)
    fig.tight_layout(w_pad=1.5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight")
    plt.close(fig)
    for name, values in (("fixed", fixed), ("jitter", jitter), ("gradient", grad), ("grid", grid)):
        print(name, [round(v, 3) for v in values])
    return OUT


if __name__ == "__main__":
    print(main())
