"""Rebuild the four README plots from the recorded evaluation tables."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TEAL, BLUE, INK, SLATE = "#00786e", "#4551af", "#102e45", "#43576c"


def table(name):
    with (RESULTS / "tables" / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def plot():
    plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": SLATE,
                         "xtick.color": SLATE, "ytick.color": SLATE})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    fig.subplots_adjust(left=.12, right=.97, bottom=.13, top=.89, hspace=.69, wspace=.32)
    titles = [
        ("Hallway  /  Sender substitutions", "States where subsequent reward changed (%)"),
        ("Broadcast  /  Receiver training", "Accuracy with ordinary round robin (%)"),
        ("Broadcast  /  Missed deadlines", "Training gain with previous-action fallback (pp)"),
        ("MNIST-sum  /  Transmission timing", "Accuracy gain over random admission (pp)"),
    ]
    for i, (ax, (title, metric)) in enumerate(zip(axes.flat, titles)):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if i < 2 else "y", color="#dbe4eb")
        ax.text(0, 1.20, title, transform=ax.transAxes, fontsize=15, weight="bold")
        ax.text(0, 1.07, metric, transform=ax.transAxes, color=SLATE)
    a, b, c, d = axes.flat
    fresh = json.loads((RESULTS / "tmlr_revision/results/editorial_audit.json").read_text())["fresh"]
    for y, row in enumerate(fresh):
        mean, low, high = row["metrics"]["effect"]
        a.errorbar(mean, y, xerr=[[mean-low], [high-mean]], color=TEAL, fmt="o", capsize=5, lw=2)
        a.text(27, y, f"{mean:.1f}%", va="center", ha="left")
    a.set_yticks(range(len(fresh)), [f"{r['condition'].split('_')[1][:-2]} ms · " +
                                     ("RR" if r["arm"] == "rr_cap" else "DAC") for r in fresh])
    a.set(xlim=(0, 33), ylim=(3.5, -.5), xticks=[0, 5, 10, 15, 20, 25])
    rows = {r["arm"]: float(r["accuracy_pct"]) for r in table("receiver_controls_acting_rows")
            if r["access"] == "normal"}
    vals = [rows[k] for k in ("adapted", "original", "shuffled")]
    b.barh(range(3), vals, height=.52, color=[TEAL, BLUE, "#768899"])
    for y, val in enumerate(vals):
        b.text(val+1, y, f"{val:.1f}%", va="center")
    b.set_yticks(range(3), ["True labels", "Original", "Shuffled labels"])
    b.set(xlim=(0, 76), ylim=(2.5, -.5), xticks=[0, 20, 40, 60])
    b.xaxis.set_major_formatter(PercentFormatter(100))
    for ax, data, key, label, color in [
        (c, [r for r in table("hard_action") if r["fallback"] == "hold"], "post_cost_us",
         "Added processing time (μs)", BLUE),
        (d, table("external_deadlines"), "deadline_us", "Reception deadline (μs)", TEAL),
    ]:
        x = [int(r[key]) for r in data]
        y = [float(r["gain_pp"]) for r in data]
        errors = [[abs(v-float(r[k])) for v, r in zip(y, data)] for k in ("ci_low", "ci_high")]
        ax.errorbar(x, y, yerr=errors, fmt="o-", color=color, lw=2.3, capsize=5)
        ax.set_xticks(x)
        ax.set_xlabel(label, labelpad=8)
        ax.set_ylim(-.6, max(float(r["ci_high"]) for r in data)*1.10)
        ax.margins(x=.09)
    fig.text(.055, .022, "Whiskers show 95% intervals across training seeds.    pp = percentage points.    MNIST-sum uses the original random schedule.",
             color=SLATE, fontsize=11)
    fig.savefig(ROOT / "docs/project_results.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
