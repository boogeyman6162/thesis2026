"""ROC and Precision-Recall curve of the main model only. usage, from the repo root: python figures/extra_trees_curves.py"""
import json, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

g = {}
for c in json.load(open("master_code/COLAB_FINAL.ipynb"))["cells"]:      # blocks 1-6: data, rules, Extra Trees on 25 tests
    s = "".join(c["source"])
    if c["cell_type"] == "code" and re.search(r"BLOCK [1-6]:", s):
        exec(re.sub(r"^!pip.*$", "", s, flags=re.M), g)
fail, risk = g["all_risk"]["Extra Trees"]
c = g["all_count"]["Extra Trees"]
recall, precision, false_alarm = c.TP / (c.TP + c.FN), c.TP / (c.TP + c.FP), c.FP / (c.FP + c.TN)
fpr, tpr, _ = roc_curve(fail, risk)
pre, rec, _ = precision_recall_curve(fail, risk)
base = fail.mean()

BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
for ax in axes:
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1.03); ax.grid(color="#eeeeee", linewidth=0.8); ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    for side in ax.spines.values(): side.set_visible(False)

def point(ax, x, y, text, tx, ty):
    ax.plot(x, y, "o", color=INK, markersize=9, markeredgecolor="white", markeredgewidth=2, zorder=5)
    ax.annotate(text, (x, y), (tx, ty), fontsize=10.5, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkB=6))

ax = axes[0]
ax.fill_between(fpr, tpr, color=BLUE, alpha=0.10, linewidth=0); ax.plot(fpr, tpr, color=BLUE, linewidth=2)
ax.plot([0, 1], [0, 1], color="#a0a0a0", linewidth=1.2); ax.text(0.60, 0.53, "Random guess (area 0.5)", fontsize=10, color=MUTED)
ax.text(0.50, 0.76, f"Area = {roc_auc_score(fail, risk):.3f}", fontsize=17, color=INK, ha="center")
point(ax, false_alarm, recall, f"My alarm limit\nrecall {100*recall:.1f}%, false alarm {100*false_alarm:.1f}%", 0.10, 0.64)
ax.set_title("ROC curve, Extra Trees", loc="left", fontsize=13, color=INK)
ax.set_xlabel("False alarm rate (normal machines)", color=MUTED); ax.set_ylabel("Recall (failures caught)", color=MUTED)

ax = axes[1]
ax.fill_between(rec, pre, color=BLUE, alpha=0.10, linewidth=0); ax.plot(rec, pre, color=BLUE, linewidth=2)
ax.plot([0, 1], [base, base], color="#a0a0a0", linewidth=1.2); ax.text(0.02, base + 0.02, f"Random guess (area {base:.3f})", fontsize=10, color=MUTED)
ax.text(0.40, 0.42, f"Area = {average_precision_score(fail, risk):.3f}", fontsize=17, color=INK, ha="center")
point(ax, recall, precision, f"My alarm limit\nrecall {100*recall:.1f}%, precision {100*precision:.1f}%", 0.34, 0.68)
ax.set_title("Precision-Recall curve, Extra Trees", loc="left", fontsize=13, color=INK)
ax.set_xlabel("Recall (failures caught)", color=MUTED); ax.set_ylabel("Precision (alarms that are real)", color=MUTED)
plt.tight_layout(w_pad=3)
plt.savefig("figures/extra_trees_curves.png", dpi=200, facecolor="white")
# how the recall changes along the curve
for q in [0.002, 0.0087, 0.05, 0.10]: print("false alarm", q, "recall", round(float(np.interp(q, fpr, tpr)), 3))
