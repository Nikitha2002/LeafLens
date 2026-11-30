"""13_conclusion_figs.py - plain-language summary figures for the Conclusion tab (no model jargon)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, os

BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "savefig.facecolor": "white"})
FIG = os.path.join(ROOT, "figures")
M = json.load(open(os.path.join(ROOT, "results/metrics.json")))
R = json.load(open(os.path.join(ROOT, "results/robustness.json")))

# 1. headline
fig, ax = plt.subplots(figsize=(8.6, 3.0))
rows = [("Looks at colour only", M["baseline"]["accuracy"], GRAY), ("Learns from the leaf photos alone", M["scratch"]["accuracy"], ORANGE),
        ("Starts with experienced vision, then\nadapts to leaves", M["transfer_finetune"]["accuracy"], BLUE)]
for i, (n, v, c) in enumerate(rows[::-1]):
    ax.barh(i, 100, color="#eef1ef", height=0.58); ax.barh(i, v * 100, color=c, height=0.58)
    ax.text(v * 100 - 1.5, i, f"{v*100:.0f}", ha="right", va="center", color="white", fontsize=16, weight="bold")
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=10.5); ax.set_xlim(0, 100); ax.set_xticks([])
ax.set_title("Out of 100 leaves it had never seen, how many were named correctly?", fontsize=11, loc="left", color=INK)
plt.savefig(os.path.join(FIG, "concl_headline.png")); plt.close()

# 2. sick vs healthy
fig, ax = plt.subplots(figsize=(8.6, 2.5))
data = [("Sick leaves (709)", 705, 4, "spotted as sick", "called healthy (missed)"), ("Healthy leaves (327)", 315, 12, "called healthy", "false alarm")]
for i, (n, a, b, la, lb) in enumerate(data[::-1]):
    ax.barh(i, a, color=AQUA, height=0.55); ax.barh(i, b, left=a, color=ORANGE, height=0.55)
    ax.text(a / 2, i, f"{a}  {la}", ha="center", va="center", color="white", fontsize=10, weight="bold")
    ax.text(a + b + 6, i, f"{b}  {lb}", va="center", fontsize=9.5, color=ORANGE, weight="bold")
ax.set_yticks(range(2)); ax.set_yticklabels([d[0] for d in data[::-1]], fontsize=10.5); ax.set_xlim(0, 900); ax.set_xticks([])
ax.set_title("Sick or healthy? The best program's answers on the test leaves", fontsize=11, loc="left", color=INK)
plt.savefig(os.path.join(FIG, "concl_sick_healthy.png")); plt.close()

# 3. field conditions, best model
names = {"Original": "Normal photo", "Dim light": "Dim light", "Bright glare": "Bright glare", "Noisy": "Grainy photo", "Finger over lens": "Finger over lens",
         "Tilted 35 degrees": "Tilted photo", "Heavy compression": "Heavily compressed", "Blurry": "Blurry photo"}
vals = sorted(((names[k], R[k]["transfer_finetune"] * 100) for k in R), key=lambda t: -t[1])
fig, ax = plt.subplots(figsize=(8.6, 3.6))
for i, (n, v) in enumerate(vals[::-1]):
    ax.barh(i, v, color=BLUE if n == "Normal photo" else (ORANGE if v < 60 else "#7aa9e6"), height=0.62)
    ax.text(v + 1, i, f"{v:.0f}", va="center", fontsize=10, color=INK)
ax.set_yticks(range(len(vals))); ax.set_yticklabels([n for n, _ in vals[::-1]], fontsize=10); ax.set_xlim(0, 105); ax.set_xticks([])
ax.set_title("Messy photos cost accuracy (best program, out of 100 leaves)", fontsize=11, loc="left", color=INK)
plt.savefig(os.path.join(FIG, "concl_field.png")); plt.close()
print("ok")
