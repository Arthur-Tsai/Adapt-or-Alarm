import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Calibri", "font.size": 17})

BLACK, GRAY, LIGHT = "#000000", "#7F7F7F", "#EDEDED"
RED, BLUE, GREEN = "#B03A2E", "#2F5D8C", "#3C7A4B"


def box(ax, x, y, w, h, text, fc="white", ec=BLACK, fs=18, bold=True, color=BLACK, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", color=color, linespacing=1.3)


def arrow(ax, p, q, color=BLACK, lw=2.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=20, color=color, lw=lw, linestyle=ls))


def canvas(w, h):
    S = 0.75  # smaller canvas, same font sizes -> text looks ~33% larger
    fig = plt.figure(figsize=(w * S, h * S), dpi=200)
    return fig


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def smooth(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    k = np.ones(3) / 3
    return np.convolve(x, k, mode="same")


# ------------------------------------------------------------------ A
fig = canvas(14, 5.2)
ax = fig.add_axes([0.0, 0.0, 0.56, 1.0]); ax.set_xlim(0, 10); ax.set_ylim(0, 7.4); ax.axis("off")
box(ax, 0.0, 2.85, 2.45, 1.6, "Camera\nobservation", fc=LIGHT, ec=LIGHT)
box(ax, 3.0, 4.6, 3.45, 1.7, "Adapted model\n(TTT on adapter)", ec=BLUE, color=BLUE)
box(ax, 3.0, 1.0, 3.45, 1.7, "Frozen copy\n(never updated)", ec=GRAY, color=BLACK)
box(ax, 7.75, 4.85, 2.2, 1.2, "Actions", fc=LIGHT, ec=LIGHT)
box(ax, 7.75, 1.25, 2.2, 1.2, "Alarm", fc=RED, ec=RED, color="white")
arrow(ax, (2.5, 3.9), (2.95, 5.3)); arrow(ax, (2.5, 3.4), (2.95, 2.0))
arrow(ax, (6.5, 5.45), (7.7, 5.45), color=BLUE)
arrow(ax, (6.5, 1.85), (7.7, 1.85), color=RED)
ax.text(7.1, 1.95 + 0.2, "residual", ha="center", va="bottom", fontsize=15, color=RED)
ax.text(7.1, 5.55 + 0.2, "act", ha="center", va="bottom", fontsize=15, color=BLUE)
arrow(ax, (4.7, 4.55), (4.7, 2.75), color=GRAY, ls="--")
ax.text(4.85, 3.65, "executed actions", ha="left", va="center", fontsize=14, color=GRAY)

ax2 = fig.add_axes([0.62, 0.17, 0.36, 0.7])
t = np.arange(60)
base = 0.25 + 0.02 * smooth(60, 1)
fail = (t >= 30) & (t <= 44)
frozen = base + np.where(t >= 10, 0.15, 0) + np.where(fail, 0.38, 0)
adapted = base + np.where(fail, 0.38 * np.exp(-(t - 30) / 4), 0)
ax2.axvspan(30, 44, color=RED, alpha=0.08)
ax2.text(37, 0.2, "failure", ha="center", fontsize=15, color=RED)
ax2.axvspan(10, 60, ymin=0, ymax=0.04, color=GRAY, alpha=0.4)
ax2.text(11, 0.07, "benign shift starts", fontsize=13, color=GRAY)
ax2.plot(t, frozen, color=BLACK, lw=2.4, label="frozen copy")
ax2.plot(t, adapted, color=BLUE, lw=2.0, ls="--", label="adapted model")
ax2.axhline(0.55, color=RED, lw=1.4, ls=":")
ax2.text(59, 0.57, "threshold", ha="right", fontsize=13, color=RED)
ax2.set_ylim(0, 1.05); ax2.set_xlim(0, 60)
ax2.set_xlabel("time in episode"); ax2.set_ylabel("residual")
ax2.set_xticks([]); ax2.set_yticks([])
for s in ("top", "right"): ax2.spines[s].set_visible(False)
ax2.legend(loc="upper left", fontsize=13, frameon=False)
fig.text(0.62, 0.92, "Frozen copy cannot be blinded,\nbut stays high under benign shift", fontsize=15, color=BLACK, va="bottom")
save(fig, "principle_A.png")

# ------------------------------------------------------------------ B
fig = canvas(14, 5.4)
ax = fig.add_axes([0.06, 0.13, 0.92, 0.84])
n = 90
t = np.arange(n)
clean = 0.22
r = clean + 0.012 * smooth(n, 3)
r = r + 0.12                                   # shift present from the start
drift = np.clip((t - 26) / 22.0, 0, 1) * 0.25  # slow drift mid-episode (k = 26 to 48)
r = r + drift
fail = (t >= 64) & (t <= 69)
r = r + np.where(fail, 0.45, 0)                # sudden failure
beta, thr = 0.15, 0.2
b = np.zeros(n); b[0] = r[0]
for k in range(1, n):
    b[k] = (1 - beta) * b[k - 1] + beta * r[k]
c = r - np.concatenate([[r[0]], b[:-1]])
alarm = c > thr
ax.axhline(clean, color=GRAY, lw=1.4, ls=":")
ax.text(1, clean - 0.035, "level without any shift", fontsize=15, color="#555555", va="top")
ax.plot(t, r, color=BLACK, lw=2.4, label="residual  r(k)")
ax.plot(t, b, color=BLUE, lw=2.4, ls="--", label="slow baseline  b(k)  (EMA)")
ax.fill_between(t, b, r, where=alarm, color=RED, alpha=0.3, interpolate=True)
ax.annotate("shift present from the start:\nbaseline starts there \u2192 no alarm", xy=(12, 0.345), xytext=(1, 0.66),
            fontsize=16, color=BLUE, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6))
ax.annotate("slow drift mid-episode:\nbaseline keeps up → no alarm, learned", xy=(38, 0.47), xytext=(30, 0.86),
            fontsize=16, color=BLUE, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6))
ax.annotate("failure: sudden jump\n\u2192 alarm", xy=(66, 1.0), xytext=(89, 1.2), ha="right",
            fontsize=16, color=RED, arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6))
ax.axvspan(52, 64, color=GRAY, alpha=0.15)
ax.text(58, 0.025, "held for D replans;\nalarm follows \u2192 not learned", ha="center", fontsize=15, color="#555555")
ax.set_ylim(0, 1.4); ax.set_xlim(0, n - 1)
ax.set_xlabel("replan index k"); ax.set_ylabel("residual")
ax.set_xticks([]); ax.set_yticks([])
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(loc="upper left", fontsize=15, frameon=False)
save(fig, "principle_B.png")
print("B alarms at", list(t[alarm]))

# ------------------------------------------------------------------ C
fig = canvas(14, 5.2)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 14); ax.set_ylim(0, 5.2); ax.axis("off")
eps = [("E1", True, [2]), ("E2", False, []), ("E3", True, [1, 4]), ("E4", True, []), ("E5", False, [])]
x0, w, gap = 0.4, 2.35, 0.25
for i, (name, ok, fa) in enumerate(eps):
    x = x0 + i * (w + gap)
    ec = GREEN if ok else RED
    ax.add_patch(FancyBboxPatch((x, 2.7), w, 1.5, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white" if ok else LIGHT, ec=ec, lw=2))
    ax.text(x + 0.15, 3.95, name, fontsize=17, weight="bold", va="center")
    ax.text(x + w - 0.15, 3.95, "success" if ok else "failure", fontsize=15, va="center", ha="right", color=ec, weight="bold")
    segw = (w - 0.3) / 6
    for j in range(6):
        fc = "#F2C9C4" if j in fa else ("#E3E3E3")
        ax.add_patch(Rectangle((x + 0.15 + j * segw, 2.9), segw * 0.9, 0.6, fc=fc, ec="white"))
    if fa:
        ax.text(x + w / 2, 2.45, "false alarms", ha="center", fontsize=14, color=RED)
        arrow(ax, (x + w / 2, 2.25), (5.6 if x < 5.6 else 8.0, 1.5), color=RED, lw=1.6)
    if not ok:
        ax.text(x + w / 2, 2.45, "not used", ha="center", fontsize=14, color=GRAY)
box(ax, 4.6, 0.55, 4.6, 0.95, "TTT buffer: confirmed false alarms", fc="#F7E3E0", ec=RED, fs=16, color=BLACK)
box(ax, 10.4, 0.55, 3.2, 0.95, "Update adapter\nafter the episode", ec=BLUE, color=BLUE, fs=15)
arrow(ax, (9.25, 1.02), (10.35, 1.02), color=BLUE)
ax.text(12.0, 0.25, "used from the next episode on", fontsize=14, color=BLUE, ha="center", va="center")
ax.text(0.4, 4.75, "Episode stream →", fontsize=17, weight="bold")
save(fig, "principle_C.png")

# ------------------------------------------------------------------ D
fig = canvas(14, 5.6)
ax = fig.add_axes([0.0, 0.03, 0.45, 0.94]); ax.set_xlim(0, 20); ax.set_ylim(0, 15); ax.set_aspect("equal"); ax.axis("off")
# relevance map: gripper near (8,10), object near (12,6)
yy, xx = np.mgrid[0:15, 0:20] + 0.5
A = np.exp(-((xx - 8) ** 2 + (yy - 10) ** 2) / 3.0) + 0.9 * np.exp(-((xx - 12.5) ** 2 + (yy - 5.5) ** 2) / 2.5)
flat = A.ravel(); thr = np.sort(flat)[-32]
top = A >= thr
H = top.copy()
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        H |= np.roll(np.roll(top, dy, 0), dx, 1)
for i in range(15):
    for j in range(20):
        if top[i, j]: fc = RED
        elif H[i, j]: fc = "#E8A69E"
        else: fc = "#C9D7E6"
        ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, fc=fc, ec="white", lw=0.6))
ax.add_patch(Rectangle((6.6, 9.6), 2.8, 3.4, fc="none", ec=BLACK, lw=2.2))
ax.text(8.0, 13.6, "gripper", ha="center", fontsize=19, weight="bold", bbox=dict(fc="white", ec="none", pad=1.5))
ax.add_patch(Circle((12.5, 5.5), 1.5, fc="none", ec=BLACK, lw=2.2))
ax.text(12.5, 3.2, "target", ha="center", va="top", fontsize=19, weight="bold", bbox=dict(fc="white", ec="none", pad=1.5))

ax2 = fig.add_axes([0.48, 0.05, 0.52, 0.9]); ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis("off")
ax2.add_patch(Rectangle((0.2, 8.0), 0.8, 0.8, fc=RED)); ax2.add_patch(Rectangle((1.05, 8.0), 0.8, 0.8, fc="#E8A69E"))
ax2.text(2.1, 8.4, "High relevance H\n(top-32 + one-ring border)", va="center", fontsize=20)
ax2.text(2.1, 6.9, "→ used only for alarms", va="center", fontsize=21, color=RED, weight="bold")
ax2.add_patch(Rectangle((0.2, 4.8), 0.8, 0.8, fc="#C9D7E6"))
ax2.text(2.1, 5.2, "Low relevance L\n(everything else)", va="center", fontsize=20)
ax2.text(2.1, 3.7, "→ used only for the TTT loss", va="center", fontsize=21, color=BLUE, weight="bold")
ax2.text(0.2, 1.4, "Relevance = chained attention\naction → 64 queries → patches\n(computed with the frozen model)", fontsize=18, color="#404040", va="center")
save(fig, "principle_D.png")
print("done")
