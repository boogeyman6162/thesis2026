import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(17, 11.6))
ax.set_xlim(0, 170); ax.set_ylim(0, 116); ax.axis("off")
INK = "#222222"
BLUE, GRAY, ORANGE, GREEN = ("#e3eefb", "#2a6fc4"), ("#f1f1f1", "#777777"), ("#fdeedd", "#d07a1c"), ("#e2f3e6", "#2f8a4a")

def box(x, y, text, c, w=36, h=9, bold=False):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=c[0], ec=c[1], lw=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=11, color=INK, weight="bold" if bold else "normal", linespacing=1.35)

def diamond(x, y, text, w=36, h=15):
    ax.add_patch(Polygon([(x - w/2, y), (x, y + h/2), (x + w/2, y), (x, y - h/2)], fc=ORANGE[0], ec=ORANGE[1], lw=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5, color=INK, linespacing=1.3)

def arrow(*pts):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1.4, solid_capstyle="round")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, shrinkA=0, shrinkB=0))

def note(x, y, t, ha="left"):
    ax.text(x, y, t, fontsize=10.5, weight="bold", color=ORANGE[1], ha=ha, va="center")

def ending(x, result):
    diamond(x, 30, "Risk > alarm limit?")
    arrow((x - 9, 26.25), (x - 9, 18)); arrow((x + 9, 26.25), (x + 9, 18))
    note(x - 10, 22, "Yes", "right"); note(x + 10, 22, "No")
    box(x - 9, 14, "ALARM", ("#fbe3e3", "#c03a3a"), w=16, h=8, bold=True)
    box(x + 9, 14, "Normal", GREEN, w=16, h=8, bold=True)
    ax.text(x, 4.5, result, ha="center", va="center", fontsize=11.5, weight="bold", color=INK, linespacing=1.4)

A, B, C = 21, 70, 148
for x, t in [(A, "1. Always 2 sensors"), (B, "2. Two-step (proposed)"), (C, "3. Always 5 sensors")]:
    ax.text(x, 113, t, ha="center", va="center", fontsize=14, weight="bold", color=INK)
    box(x, 104, "New inspection", GRAY)
    arrow((x, 99.5), (x, 95.5))

for x in (A, B):
    box(x, 91, "Measure Speed, Torque", BLUE)
    arrow((x, 86.5), (x, 82.5))
    box(x, 78, "Counted Wear,\n" + ("first-day" if x == A else "last measured") + " Air, Process", GRAY)
    arrow((x, 73.5), (x, 69.5))
    box(x, 65, "Extra Trees gives risk", GREEN)
arrow((A, 60.5), (A, 37.5))

arrow((B, 60.5), (B, 57.5))
diamond(B, 50, "Risk > suspicion limit?")
arrow((B, 42.5), (B, 37.5)); note(B + 1.5, 40.3, "No")
R = 109
arrow((B + 18, 50), (R - 14, 50)); note(B + 19, 52, "Yes")
box(R, 50, "Measure Air,\nProcess, Wear", BLUE, w=28)
arrow((R, 45.5), (R, 34.5))
box(R, 30, "Extra Trees gives\nnew risk", GREEN, w=28)
arrow((R - 14, 30), (B + 18, 30))

box(C, 91, "Measure Speed, Torque,\nAir, Process, Wear", BLUE)
arrow((C, 86.5), (C, 69.5))
box(C, 65, "Extra Trees gives risk", GREEN)
arrow((C, 60.5), (C, 37.5))

ending(A, "Average sensors: 2.00\nRecall: 78.92%")
ending(B, "Average sensors: 2.29\nRecall: 85.53%")
ending(C, "Average sensors: 5.00\nRecall: 85.71%")
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "three_workflows.png"), dpi=200, bbox_inches="tight", facecolor="white")
