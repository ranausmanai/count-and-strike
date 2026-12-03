"""Figures for the ASI 2027 paper. Uses aggregate result files only (plus per-team-match lag estimates)."""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Arc
sys.path.insert(0, os.path.dirname(__file__))
import sc
ROOT = sc.ROOT; OUT = os.path.join(ROOT, "figures", "asi"); W = "Women's Super League"; LG = ("NWSL", W); NAME = {"NWSL": "NWSL 2025 (discovery)", W: "WSL 2025/26 (confirmation)"}
INK, MUTED, GRID, GREEN, LGREEN, RED, AMBER, GREY, BLUE = "#16201b", "#5d6862", "#e2e4de", "#1e7a52", "#8fc3a9", "#c94a30", "#d9921f", "#b9c0bb", "#3b6fc0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": INK, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
R = json.load(open(os.path.join(ROOT, "results", "asi_results.json"))); A = json.load(open(os.path.join(ROOT, "results", "asi_results_addendum.json"))); T = A["tests"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=220, bbox_inches="tight", pad_inches=0.06, facecolor="white"); plt.close(fig)


# Fig 1: the hero. Box entries and shots within 10 s of a switch, with and without a runner beyond
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=False)
for ax, key, ttl in ((axs[0], "D1_runner_box10", "Penalty-area entry within 10 s"), (axs[1], "D1_runner_shot10", "Shot within 10 s")):
    x = np.arange(2); w = 0.36
    c = [T[key][lg]["rate_c"] * 100 for lg in LG]; t = [T[key][lg]["rate_t"] * 100 for lg in LG]
    ax.bar(x - w / 2, c, w, color=GREY, label="No runner beyond"); ax.bar(x + w / 2, t, w, color=GREEN, label="Runner beyond, already moving")
    for i in range(2):
        ax.text(i - w / 2, c[i] + 0.5, f"{c[i]:.1f}%", ha="center", fontsize=10.5); ax.text(i + w / 2, t[i] + 0.5, f"{t[i]:.1f}%", ha="center", fontsize=10.5, weight="bold", color=GREEN)
    ax.set_xticks(x); ax.set_xticklabels(["NWSL", "WSL"]); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(0, max(t) * 1.45); ax.set_title(ttl, fontsize=11, loc="left", color=INK)
axs[0].legend(frameon=False, fontsize=9.5, loc="upper left")
save(fig, "fig_runner.png")

# Fig 2: forest of everything we tested on switches (AIPW, percentage points of box entry)
rows = [("Runner beyond at reception  ✓", T["D1_runner_box10"]), ("Overlap / underlap at reception", T["D2_lap_box10"]), ("Receiver already moving forward", T["D3_moving_box10"]),
        ("Space at reception ≥ 10 m (vs < 7 m)", T["D4_space_box10"]), ("Defender slow to close (≥ 4 s vs ≤ 2 s)", T["D4_recovery_box10"]),
        ("Faster switch (same distance)", R["A4_fast_box10"]), ("One-pass switch (vs relayed)", R["A5_direct_box10"]), ("Timing of the forward action inside the window", R["A3b_timing_among_forward"])]
fig, ax = plt.subplots(figsize=(8.2, 3.9))
for i, (lab, r) in enumerate(rows[::-1]):
    for lg, col, dy in (("NWSL", LGREEN, 0.16), (W, GREEN, -0.16)):
        a = r[lg]["aipw"]; e = a["est"] * 100; s = a["se"] * 100 * 1.96
        ax.plot([e - s, e + s], [i + dy, i + dy], color=col, lw=2.2); ax.plot(e, i + dy, "o", color=col, ms=6.5)
ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=10, color=INK)
ax.set_xlabel("Change in penalty-area entries within 10 s (percentage points, doubly robust, 95% CI)", fontsize=9.5)
ax.plot([], [], "o-", color=LGREEN, label="NWSL"); ax.plot([], [], "o-", color=GREEN, label="WSL"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.spines["left"].set_visible(False)
save(fig, "fig_forest.png")

# Fig 3: block lag distribution
G = pd.read_parquet(os.path.join(sc.DATA, "proc", "lags.parquet"))
fig, ax = plt.subplots(figsize=(4.4, 3.0))
for lg, col in (("NWSL", LGREEN), (W, GREEN)):
    v = G[G.comp == lg].lag_s; ax.hist(v, bins=np.arange(0.5, 2.7, 0.2) - 0.1, alpha=0.75, color=col, label=f"{'NWSL' if lg == 'NWSL' else 'WSL'}: mean {v.mean():.2f} s", edgecolor="white")
ax.set_xlabel("Lag of the defending block behind the ball (s)", fontsize=9.5); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(0, ax.get_ylim()[1] * 1.35); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
save(fig, "fig_lag.png")

# Fig 4: the nest. Retention by supporters already there vs arriving
E = A["E4_descriptive"]; fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
for ax, key, ttl, col in ((axs[0], "retained_by_nest", "Supporters already within 10 m at the kick", GREEN), (axs[1], "retained_by_arrivers", "Runners who arrive during the flight", AMBER)):
    x = np.arange(3); w = 0.36
    for j, lg in enumerate(LG):
        v = [E[lg][key][str(k)][0] * 100 for k in range(3)]
        b = ax.bar(x + (j - 0.5) * w, v, w, color=col, alpha=0.55 if j == 0 else 1.0, label="NWSL" if j == 0 else "WSL")
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * w, vi + 1, f"{vi:.0f}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(["0", "1", "2+"]); ax.set_title(ttl, fontsize=10.5, loc="left", color=INK); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(0, 75); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
axs[0].set_ylabel("Ball kept 5 s later", fontsize=9.5)
save(fig, "fig_nest.png")

# Fig 5: convergence during the flight
fig, ax = plt.subplots(figsize=(3.6, 3.0))
m = {k: np.mean([E[lg][k] for lg in LG]) for k in ("att_kick", "att_arr", "def_kick", "def_arr")}
ax.plot([0, 1], [m["def_kick"], m["def_arr"]], "-o", color=RED, lw=2.5); ax.plot([0, 1], [m["att_kick"], m["att_arr"]], "-o", color=GREEN, lw=2.5)
ax.text(1.05, m["def_arr"], f"defenders {m['def_arr']:.2f}", va="center", color=RED, fontsize=10); ax.text(1.05, m["att_arr"], f"attackers {m['att_arr']:.2f}", va="center", color=GREEN, fontsize=10)
ax.text(-0.05, m["def_kick"] + 0.07, f"{m['def_kick']:.2f}", ha="right", color=RED, fontsize=10); ax.text(-0.05, m["att_kick"] - 0.1, f"{m['att_kick']:.2f}", ha="right", color=GREEN, fontsize=10)
ax.set_xticks([0, 1]); ax.set_xticklabels(["at the kick", "at arrival"]); ax.set_xlim(-0.35, 1.9); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(0.3, 2.2)
ax.set_title("Players within 10 m of the landing point", fontsize=10, loc="left", color=INK)
save(fig, "fig_converge.png")

# Fig 6: schematic of a static switch vs a movement switch
def pitch(ax):
    ax.add_patch(Rectangle((0, 0), 52.5, 68, fc="#1e4a38", ec="none"))
    kw = dict(color="#d7e6db", lw=1.3)
    ax.plot([0, 52.5, 52.5, 0, 0], [0, 0, 68, 68, 0], **kw); ax.plot([36, 36, 52.5], [13.8, 54.2, 54.2], **kw); ax.plot([36, 52.5], [13.8, 13.8], **kw)
    ax.plot([47, 47, 52.5], [24.8, 43.2, 43.2], **kw); ax.plot([47, 52.5], [24.8, 24.8], **kw); ax.add_patch(Arc((0, 34), 18.3, 18.3, theta1=-90, theta2=90, **kw))
    ax.set_xlim(-1, 53.5); ax.set_ylim(-1, 69); ax.set_aspect("equal"); ax.axis("off")
def dot(ax, x, y, c): ax.add_patch(Circle((x, y), 1.3, fc=c, ec="white", lw=1, zorder=4))
def arr(ax, a, b, c, ls="-", lw=2, rad=0.0): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=c, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=3))
fig, axs = plt.subplots(1, 2, figsize=(8.2, 4.6))
for ax, move in ((axs[0], False), (axs[1], True)):
    pitch(ax)
    for x, y in ((14, 56), (20, 62), (24, 52)): dot(ax, x, y, "#d9553a")
    for x, y in ((22, 57), (27, 60), (30, 50), (33, 42), (36, 34), (35, 24), (30, 44), (27, 36)): dot(ax, x, y, "#3b6fc0")
    dot(ax, 26, 12, "#d9553a"); arr(ax, (15, 55), (25.5, 13.5), "#f0b13c", rad=0.18)
    if move:
        dot(ax, 31, 6, "#d9553a"); arr(ax, (32, 6), (44, 9), "#ffffff", ls="--"); arr(ax, (27, 12.5), (33, 16), "#ffffff", ls="--", lw=1.6)
        ax.set_title("Movement switch: a runner is already going", fontsize=10.5, color=INK)
        ax.text(26, -6, f"box entry {np.mean([T['D1_runner_box10'][lg]['rate_t'] for lg in LG])*100:.0f}%   ·   shot {np.mean([T['D1_runner_shot10'][lg]['rate_t'] for lg in LG])*100:.0f}%", ha="center", fontsize=11, weight="bold", color=GREEN)
    else:
        ax.set_title("Static switch: nobody runs beyond", fontsize=10.5, color=INK)
        ax.text(26, -6, f"box entry {np.mean([T['D1_runner_box10'][lg]['rate_c'] for lg in LG])*100:.0f}%   ·   shot {np.mean([T['D1_runner_shot10'][lg]['rate_c'] for lg in LG])*100:.0f}%", ha="center", fontsize=11, weight="bold", color=MUTED)
    ax.set_ylim(-9, 69)
save(fig, "fig_schematic.png")
print("ok")
