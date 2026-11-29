from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "figures" / "fig1_system_v2.png"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "figure.facecolor": "white", "savefig.facecolor": "white"})

FS = 10.5
PAD = 0.07
GREY = "#ececec"
W, H = 6.75, 8.6
MAIN_X, MAIN_W = 0.42, 3.05
SIDE_X, SIDE_W = 3.85, 2.5
GAP = 0.40
LW = 0.7


def text_height(ax, text):
    t = ax.text(0, 0, text, fontsize=FS, linespacing=1.22)
    h = t.get_window_extent(ax.figure.canvas.get_renderer()).height / ax.figure.dpi
    t.remove()
    return h


def box(ax, x, top, w, text, fill="white", dashed=False, bold_first=True):
    h = text_height(ax, text) + 2 * PAD
    ax.add_patch(Rectangle((x, top - h), w, h, fc=fill, ec="black", lw=0.6, zorder=2,
                           ls=(0, (4, 2)) if dashed else "-"))
    title, _, rest = text.partition("\n")
    ax.text(x + PAD, top - PAD, title, fontsize=FS, ha="left", va="top", linespacing=1.22, zorder=3,
            fontweight="bold" if bold_first else "normal")
    if rest:
        ax.text(x + PAD, top - PAD, "\n" + rest, fontsize=FS, ha="left", va="top", linespacing=1.22, zorder=3)
    return top - h, top


def arrow(ax, p0, p1, dashed=False):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=LW, color="black",
                                 shrinkA=0, shrinkB=0, zorder=4, ls=(0, (4, 2)) if dashed else "-"))


def line(ax, xs, ys, dashed=False):
    ax.plot(xs, ys, color="black", lw=LW, zorder=4, ls=(0, (4, 2)) if dashed else "-")


def main() -> Path:
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    steps = [
        (
            "Physical system: a signalised road network\nvehicles, roadside sensors and signals;\n"
            "bench: ATmega2560 node, HC-SR04 ranger\n(position, speed), photoresistor (occupancy)"
        ),
        (
            "Telemetry message\nid, time, position, speed, occupancy,\nintersection, signal state;\n"
            "1 Hz (bench: 10 Hz over USB serial)"
        ),
        "Authenticated channel\nsession set-up once (key exchange and\none signature); MAC on every message",
        (
            "Feature builder\nspeed, occupancy, change since the device's\nlast message, timing, plausibility "
            "$c_i$, $a_i$,\nand the twin's residuals"
        ),
        (
            "Detector: a gate in front of the twin\nforest with plausibility features, fused\n"
            "with LOF (Hybrid+); 5% benign alarm\nbudget; operator alarm after k of n flags"
        ),
        (
            "Traffic digital twin\nper-intersection traffic state; predicts the\nnext speed and occupancy "
            "(mean of the\nlast 8 reports, or a Kalman filter)"
        ),
    ]
    top = H - 0.12
    spans = []
    for text in steps:
        bottom, t = box(ax, MAIN_X, top, MAIN_W, text)
        spans.append((bottom, t))
        top = bottom - GAP
    cx = MAIN_X + MAIN_W / 2
    for (b0, _), (_, t1) in pairwise(spans):
        arrow(ax, (cx, b0), (cx, t1))
    b4, t5 = spans[4][0], spans[5][1]
    ax.text(cx + 0.08, (b4 + t5) / 2, "update (commit)", fontsize=FS - 0.5, ha="left", va="center")

    def mid(i):
        return (spans[i][0] + spans[i][1]) / 2

    side_in = ("Compromised device\nvalid credentials; replaces its own\nreadings; may query the detector's\n"
               "score to adapt")
    h = text_height(ax, side_in) + 2 * PAD
    y = mid(1)
    box(ax, SIDE_X, y + h / 2, SIDE_W, side_in, fill=GREY)
    arrow(ax, (SIDE_X, y), (MAIN_X + MAIN_W, y))

    side_cost = ("Measured on the boards\nper-message HMAC: 54 ms (8-bit),\n0.14 ms (ESP32); Ascon: 2.9 ms\n"
                 "(8-bit, emulated); per-message\nsignature: too slow")
    h = text_height(ax, side_cost) + 2 * PAD
    y = mid(2)
    box(ax, SIDE_X, y + h / 2, SIDE_W, side_cost, fill=GREY)
    arrow(ax, (MAIN_X + MAIN_W, y), (SIDE_X, y))

    side_ctrl = "Signal control and routing\nuse the twin's state estimate\n(closing this loop is outside\nthis study)"
    h = text_height(ax, side_ctrl) + 2 * PAD
    y_ctrl = spans[5][0] + h / 2 + 0.02
    b_ctrl, _ = box(ax, SIDE_X, y_ctrl + h / 2, SIDE_W, side_ctrl, dashed=True)
    arrow(ax, (MAIN_X + MAIN_W, y_ctrl), (SIDE_X, y_ctrl))

    xr = MAIN_X + MAIN_W + 0.16
    y_twin_out = spans[5][1] - 0.14
    y_fb = mid(3)
    line(ax, [MAIN_X + MAIN_W, xr, xr], [y_twin_out, y_twin_out, y_fb])
    arrow(ax, (xr, y_fb), (MAIN_X + MAIN_W, y_fb))
    ax.text(xr + 0.06, (y_twin_out + y_fb) / 2 + 0.05, "prediction:\nresiduals", fontsize=FS - 0.5,
            ha="left", va="center", linespacing=1.15)

    xf = SIDE_X + SIDE_W + 0.16
    y_phys = mid(0)
    line(ax, [SIDE_X + SIDE_W, xf, xf], [y_ctrl, y_ctrl, y_phys], dashed=True)
    line(ax, [xf, MAIN_X + MAIN_W + 0.0], [y_phys, y_phys], dashed=True)
    arrow(ax, (MAIN_X + MAIN_W + 0.25, y_phys), (MAIN_X + MAIN_W, y_phys), dashed=True)
    ax.text(xf - 0.06, y_phys + 0.07, "signal timing (not studied)", fontsize=FS - 0.5, ha="right", va="bottom")

    lx = 0.16
    y_from, y_to = mid(4), mid(0)
    line(ax, [MAIN_X, lx, lx], [y_from, y_from, y_to])
    arrow(ax, (lx, y_to), (MAIN_X, y_to))
    ax.text(lx - 0.05, (y_from + y_to) / 2, "verdict per message (bench: red/green LED, buzzer)",
            fontsize=FS - 0.5, rotation=90, ha="right", va="center")

    low = min(spans[-1][0], b_ctrl) - 0.06
    ax.set_ylim(low, H)
    fig.set_size_inches(W, H - low)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    print(main())
