"""11_conv_demo.py - illustrate what a convolution filter does on a real leaf photo (figures/analysis_convolution.png)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from common import *

m, cl = load_manifest()
r = m[(m.class_name == "Grape___Black_rot") & (m.split == "test")].iloc[3]
im = Image.open(os.path.join(RAW_IMG, r.class_name, r.file)).convert("RGB")
g = np.asarray(im.convert("L"), dtype=np.float32) / 255
kernels = {"Edge detector (vertical lines)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
           "Edge detector (horizontal lines)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
           "Spot detector (dark blob on light)": np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])}
fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
axes[0].imshow(im); axes[0].set_title("Photo (a diseased grape leaf)", fontsize=9)
for ax, (n, k) in zip(axes[1:], kernels.items()):
    out = np.abs(convolve2d(g, k, mode="same", boundary="symm"))
    ax.imshow(out, cmap="magma", vmax=np.percentile(out, 99)); ax.set_title(n, fontsize=9)
    ins = ax.inset_axes([0.0, 0.0, 0.24, 0.24]); ins.imshow(k, cmap="coolwarm", vmin=-4, vmax=4); ins.set_xticks([]); ins.set_yticks([])
    for (i, j), v in np.ndenumerate(k): ins.text(j, i, int(v), ha="center", va="center", fontsize=6)
for a in axes: a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "figures", "analysis_convolution.png"), bbox_inches="tight", facecolor="white")
print("ok")
