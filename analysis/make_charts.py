"""
Charts for the end-term report and slides, from analysis/analysis_results.json,
results.json and diagnostics/edition_similarity.json.

  python analysis/make_charts.py      (run from the repo root; needs matplotlib)

Writes  : analysis/charts/*.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = json.loads(Path("analysis/analysis_results.json").read_text(encoding="utf-8"))
OUT = Path("analysis/charts")
OUT.mkdir(parents=True, exist_ok=True)
C = A["configs"]

INK, GREY, GRID = "#1F2A44", "#6B7280", "#E5E7EB"
BLUE, ORANGE, GREEN, PURPLE, LIGHT = "#2B6CB0", "#DD6B20", "#2F855A", "#6B46C1", "#A0AEC0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("saved", OUT / name)


# 1. ablation: Recall@5 vs strict@5 for A-D (published run)
cfgs = [("A", "A\nDense"), ("B", "B\n+ BM25 (RRF)"), ("C", "C\n+ Re-ranker"), ("D@0.15", "D\n+ Recency")]
fig, ax = plt.subplots(figsize=(8, 4.6))
x = range(len(cfgs))
rec = [C[k]["published"]["recall"] for k, _ in cfgs]
st = [C[k]["published"]["strict"] for k, _ in cfgs]
ax.bar([i - 0.19 for i in x], rec, width=0.38, color=LIGHT, label="Recall@5 (right section, any year)")
ax.bar([i + 0.19 for i in x], st, width=0.38, color=BLUE, label="strict@5 (current 2025 passage)")
for i, (r, s) in enumerate(zip(rec, st)):
    ax.text(i - 0.19, r + 0.015, f"{r:.3f}", ha="center", fontsize=9.5, color=GREY)
    ax.text(i + 0.19, s + 0.015, f"{s:.3f}", ha="center", fontsize=10, fontweight="bold", color=INK)
ax.set_xticks(list(x), [l for _, l in cfgs])
ax.set_ylim(0, 1.0)
style(ax, "Gains come from picking the current edition, not the topic", "score")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9.5)
save(fig, "ablation.png")

# 2. tie robustness: strict@5 and MRR ranges over random tie orders
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, metric, title in ((axes[0], "strict", "strict@5"), (axes[1], "mrr", "MRR")):
    for i, (k, lab) in enumerate(cfgs):
        s = C[k][metric]
        col = GREEN if k.startswith("D") else BLUE
        ax.plot([i, i], [s["min"], s["max"]], color=col, lw=6, solid_capstyle="round", alpha=0.35)
        ax.plot(i, s["mean"], "o", color=col, ms=8)
        ax.plot(i, C[k]["published"][metric], "x", color=INK, ms=8, mew=2)
    ax.set_xticks(range(len(cfgs)), [l for _, l in cfgs], fontsize=9)
    ax.set_ylim(0.2, 0.95)
    style(ax, title)
axes[0].plot([], [], "o", color=BLUE, label=f"mean over {A['tie_orders']} tie orders")
axes[0].plot([], [], "x", color=INK, mew=2, label="published run")
axes[0].plot([], [], color=BLUE, lw=6, alpha=0.35, label="min-max range")
axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
fig.suptitle("Without recency, results depend on how exact ties are broken; D is stable", x=0.02, ha="left",
             fontsize=13, fontweight="bold", color=INK)
save(fig, "tie_robustness.png")

# 3. recency weight sweep
sweep = A["sweep"]
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(sweep, [C[f"D@{w}"]["strict"]["mean"] for w in sweep], "o-", color=BLUE, lw=2, label="strict@5")
ax.plot(sweep, [C[f"D@{w}"]["mrr"]["mean"] for w in sweep], "s-", color=ORANGE, lw=2, label="MRR")
ax.plot(sweep, [C[f"D@{w}"]["recall"]["mean"] for w in sweep], "^--", color=LIGHT, lw=1.5, label="Recall@5")
ax.axvline(0.15, color=GREY, ls=":", lw=1)
ax.text(0.16, 0.52, "weight used\nin 4_evaluate.py", fontsize=8.5, color=GREY, va="top")
ax.set_xscale("symlog", linthresh=0.05)
ax.set_xlim(-0.004, 1.2)
ax.set_xticks(sweep, [str(w) for w in sweep], fontsize=8.5, rotation=45)
ax.set_xlabel("recency weight (0 = Config C, no recency)")
ax.set_ylim(0.3, 0.95)
style(ax, "Recency weight sweep (mean over tie orders)", "score")
ax.legend(frameon=False, fontsize=9.5, loc="lower right")
save(fig, "recency_sweep.png")

# 4. staleness: older-edition passages in the top 5
order = [("A", "A Dense"), ("B", "B Hybrid"), ("C", "C Re-ranker"), ("T", "Year as\ntie-break"), ("D@0.15", "D Recency\n(0.15)"),
         ("L-C", "Latest-only\nindex")]
fig, ax = plt.subplots(figsize=(8.6, 4.4))
vals = [C[k]["stale_per_q"]["mean"] for k, _ in order]
cols = [LIGHT, LIGHT, LIGHT, PURPLE, GREEN, GREY]
ax.bar(range(len(order)), vals, color=cols, width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold", color=INK)
ax.set_xticks(range(len(order)), [l for _, l in order], fontsize=9.5)
ax.set_ylim(0, 5)
style(ax, "Outdated passages handed to the generator (avg. per question, top 5)", "older-edition passages")
save(fig, "staleness.png")

# 5. comparison with baselines: strict@5 mean
order2 = [("A", "A Dense"), ("B", "B Hybrid"), ("C", "C Re-ranker"), ("T", "Year as tie-break"), ("D@0.15", "D Recency (0.15)"),
          ("L-A", "Latest-only: dense"), ("L-B", "Latest-only: hybrid"), ("L-C", "Latest-only: re-ranker")]
fig, ax = plt.subplots(figsize=(8.6, 4.8))
vals = [C[k]["strict"]["mean"] for k, _ in order2]
cols = [LIGHT, LIGHT, LIGHT, PURPLE, GREEN, GREY, GREY, GREY]
ax.barh(range(len(order2))[::-1], vals, color=cols, height=0.6)
for i, v in enumerate(vals):
    ax.text(v + 0.01, len(order2) - 1 - i, f"{v:.3f}", va="center", fontsize=10, color=INK)
ax.set_yticks(range(len(order2))[::-1], [l for _, l in order2])
ax.set_xlim(0, 1)
ax.set_xlabel("strict@5 (mean over tie orders)")
ax.xaxis.grid(True, color=GRID); ax.yaxis.grid(False)
ax.set_title("strict@5 against simple baselines", loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "baselines.png")

# 6. edition similarity
d = json.loads(Path("diagnostics/edition_similarity.json").read_text(encoding="utf-8"))["against"]
fig, ax = plt.subplots(figsize=(7.4, 4))
labs = ["identical", "at least 95% similar"]
for j, (yr, col) in enumerate((("2024", BLUE), ("2023", LIGHT))):
    v = [d[yr]["identical"], d[yr]["at_least_95"]]
    ax.bar([i + (j - 0.5) * 0.36 for i in range(2)], v, width=0.36, color=col, label=f"vs {yr} edition")
    for i, vv in enumerate(v):
        ax.text(i + (j - 0.5) * 0.36, vv + 0.015, f"{vv:.1%}", ha="center", fontsize=10, color=INK)
ax.set_xticks(range(2), labs)
ax.set_ylim(0, 0.85)
style(ax, "How much of the 2025 edition is copied from earlier editions", "share of 2025 chunks")
ax.legend(frameon=False)
save(fig, "edition_similarity.png")
