"""07_arch_figs.py - draw the architecture of every model (figures/arch_*.png)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import ROOT
import os

BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
FIG = os.path.join(ROOT, "figures")
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.bbox": "tight", "savefig.facecolor": "white", "figure.dpi": 130})


def box(ax, x, y, w, h, title, sub="", fc="#eef5fd", ec=BLUE, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.5))
    ax.text(x + w / 2, y + h * (0.62 if sub else 0.5), title, ha="center", va="center", fontsize=fs, weight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=fs - 1.6, color="#444444", linespacing=1.2)


def arrow(ax, x1, x2, y):
    ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.4))


# ---------------------------------------------------------------- baseline
fig, ax = plt.subplots(figsize=(10.5, 1.9)); ax.axis("off"); ax.set_xlim(0, 10.5); ax.set_ylim(0, 1.9)
items = [("Leaf photo", "128 x 128 pixels"), ("Colour summary", "64-bin HSV histogram\n+ 6 channel statistics"),
         ("Standardise", "zero mean, unit spread"), ("Logistic regression", "one weight vector per class\n(no hidden layers)"),
         ("38 probabilities", "one per class")]
for i, (t, s) in enumerate(items):
    x = i * 2.1 + 0.05
    box(ax, x, 0.25, 1.8, 1.3, t, s, fc="#f4f4f4" if i != 3 else "#fff1ea", ec=GRAY if i != 3 else ORANGE)
    if i < 4: arrow(ax, x + 1.82, x + 2.12, 0.9)
plt.savefig(f"{FIG}/arch_baseline.png"); plt.close()

# ---------------------------------------------------------------- scratch CNN
fig, ax = plt.subplots(figsize=(12.5, 3.3)); ax.axis("off"); ax.set_xlim(0, 12.5); ax.set_ylim(0, 3.3)
spec = [("Input", "96x96x3", "#f4f4f4", GRAY, 1.0), ("Augment", "flip, rotate,\nzoom, light\n(training only)", "#fff7e6", "#d28e05", 1.2),
        ("Stage 1", "1 x Conv3x3\n32 filters\nBN + ReLU\nMaxPool", "#eef5fd", BLUE, 1.25),
        ("Stage 2", "2 x Conv3x3\n64 filters\nBN + ReLU\nMaxPool", "#eef5fd", BLUE, 1.25),
        ("Stage 3", "2 x Conv3x3\n128 filters\nBN + ReLU\nMaxPool", "#eef5fd", BLUE, 1.25),
        ("Stage 4", "Conv3x3\n256 filters\nBN + ReLU", "#eef5fd", BLUE, 1.25),
        ("Pool + Dropout", "global average\npooling (256)\ndropout 0.4", "#f4f4f4", GRAY, 1.3),
        ("Output", "Dense 38\nsoftmax", "#fff1ea", ORANGE, 1.0)]
x = 0.05
for t, s, fc, ec, w in spec:
    box(ax, x, 0.55, w, 2.2, t, s, fc=fc, ec=ec, fs=8.6)
    if t != "Output": arrow(ax, x + w + 0.01, x + w + 0.2, 1.65)
    x += w + 0.22
ax.text(0.05, 0.2, "Feature maps: 96x96 -> 48x48 -> 24x24 -> 12x12 -> 12x12;  filters double each stage (32 -> 256);  about 0.58 million trainable numbers",
        fontsize=8.5, color="#444444")
plt.savefig(f"{FIG}/arch_scratch_cnn.png"); plt.close()

# ---------------------------------------------------------------- ResNet50 transfer
fig, ax = plt.subplots(figsize=(12.5, 3.9)); ax.axis("off"); ax.set_xlim(0, 12.5); ax.set_ylim(0, 3.9)
stages = [("Input", "160x160x3", GRAY, "#f4f4f4", 0.95), ("conv1 + pool", "7x7 conv\n64 filters", BLUE, "#e6eefb", 1.2),
          ("conv2", "3 residual\nblocks\n256", BLUE, "#e6eefb", 1.2), ("conv3", "4 blocks\n512", BLUE, "#e6eefb", 1.2),
          ("conv4", "6 blocks\n1024", BLUE, "#e6eefb", 1.2), ("conv5", "3 blocks\n2048", ORANGE, "#fff1ea", 1.2),
          ("Pool", "average\n(2048)", GRAY, "#f4f4f4", 0.95), ("New head", "Dropout\nDense 38", AQUA, "#e5f8f3", 1.1)]
x = 0.05
for t, s, ec, fc, w in stages:
    box(ax, x, 1.2, w, 2.0, t, s, fc=fc, ec=ec, fs=8.8)
    if t != "New head": arrow(ax, x + w + 0.01, x + w + 0.17, 2.2)
    x += w + 0.19
ax.add_patch(FancyBboxPatch((0.05, 0.55), 5.95, 0.34, boxstyle="round,pad=0.01", fc=BLUE, ec=BLUE, alpha=0.85))
ax.text(3.0, 0.72, "Pretrained on ImageNet; frozen (run once, cached)", ha="center", va="center", color="white", fontsize=8.2, weight="bold")
ax.add_patch(FancyBboxPatch((6.1, 0.55), 1.3, 0.34, boxstyle="round,pad=0.01", fc=ORANGE, ec=ORANGE))
ax.text(6.75, 0.72, "Model 3: retrain", ha="center", va="center", color="white", fontsize=7.4, weight="bold")
ax.add_patch(FancyBboxPatch((7.5, 0.55), 3.95, 0.34, boxstyle="round,pad=0.01", fc=AQUA, ec=AQUA))
ax.text(9.5, 0.72, "new, trained on leaves (Models 2, 3)", ha="center", va="center", color="white", fontsize=8.2, weight="bold")
ax.text(0.05, 3.62, "ResNet50: each 'residual block' adds a shortcut that skips over its convolutions, which lets 50 layers train reliably", fontsize=8.8, color="#444444")
plt.savefig(f"{FIG}/arch_resnet_transfer.png"); plt.close()

# ---------------------------------------------------------------- residual block close-up
fig, ax = plt.subplots(figsize=(6.2, 3.7)); ax.axis("off"); ax.set_xlim(0, 6.2); ax.set_ylim(0, 3.7)
box(ax, 0.1, 1.5, 0.9, 0.7, "x", "block input", fc="#f4f4f4", ec=GRAY, fs=9)
box(ax, 1.5, 2.4, 1.2, 0.7, "1x1 conv", "reduce", fs=8.5); box(ax, 2.9, 2.4, 1.2, 0.7, "3x3 conv", "look", fs=8.5); box(ax, 4.3, 2.4, 1.2, 0.7, "1x1 conv", "expand", fs=8.5)
arrow(ax, 1.0, 1.5, 2.75); arrow(ax, 2.7, 2.9, 2.75); arrow(ax, 4.1, 4.3, 2.75)
ax.annotate("", xy=(5.0, 1.55), xytext=(0.55, 1.5), arrowprops=dict(arrowstyle="-", color=AQUA, lw=2))
ax.text(2.8, 1.18, "shortcut: x is carried around the convolutions", ha="center", fontsize=8.5, color=AQUA, weight="bold")
ax.annotate("", xy=(5.0, 1.9), xytext=(4.9, 2.4), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.4))
ax.add_patch(plt.Circle((5.0, 1.55), 0.3, fc="white", ec=INK, lw=1.5)); ax.text(5.0, 1.55, "+", ha="center", va="center", fontsize=15, weight="bold")
arrow(ax, 5.3, 6.1, 1.55)
ax.text(5.7, 1.9, "ReLU", fontsize=8, color="#444444", ha="center")
plt.savefig(f"{FIG}/arch_residual_block.png"); plt.close()
print("architecture figures written")
