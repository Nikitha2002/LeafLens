"""
03_eda.py - exploratory figures for the Introduction and the Data & Preparation tab.
Palette = validated categorical slots 1-3 (blue #257de0, orange #f47230, aqua #00b894) on a white surface.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from common import *

BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cccccc", "axes.labelcolor": "#444444",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130, "savefig.bbox": "tight", "savefig.facecolor": "white"})
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
m, cl = load_manifest()
log = json.load(open(os.path.join(ROOT, "results", "cleaning_log.json")))


def img(row):
    return Image.open(os.path.join(RAW_IMG, row.class_name, row.file)).convert("RGB")


# ---------------------------------------------------------------- intro 1: a collage of real photos
pairs = [("Tomato___healthy", "Tomato___Late_blight"), ("Apple___healthy", "Apple___Apple_scab"),
         ("Grape___healthy", "Grape___Black_rot"), ("Potato___healthy", "Potato___Early_blight")]
rng = np.random.RandomState(3)
fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
for j, (h_, d_) in enumerate(pairs):
    for i, c in enumerate((h_, d_)):
        r = m[(m.class_name == c) & (m.split == "test")].sample(1, random_state=j + 7 * i).iloc[0]
        ax = axes[i, j]; ax.imshow(img(r)); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_edgecolor(AQUA if i == 0 else ORANGE); s.set_linewidth(3)
        crop, cond = c.split("___")
        ax.set_title(("Healthy " if i == 0 else "") + crop.replace(",_bell", "") if i == 0 else cond.replace("_", " "),
                     fontsize=10, color=INK, pad=4)
fig.suptitle("Healthy leaves (top, teal frame) and diseased leaves (bottom, orange frame)", fontsize=11, color=INK, y=1.0)
plt.tight_layout(h_pad=2.2); plt.savefig(f"{FIG}/intro_collage.png"); plt.close()

# ---------------------------------------------------------------- intro 2: waffle of crop loss (FAO: up to 40 %)
fig, ax = plt.subplots(figsize=(4.4, 4.6))
for k in range(100):
    r_, c_ = divmod(k, 10)
    ax.add_patch(Rectangle((c_, 9 - r_), 0.86, 0.86, color=ORANGE if k < 40 else BLUE, lw=0))
ax.set_xlim(-0.2, 10); ax.set_ylim(-0.2, 10); ax.axis("off")
ax.set_title("Out of every 100 crops that could be harvested,\nup to 40 are lost to pests and diseases", fontsize=10.5, color=INK)
ax.text(0, -0.9, "Source: FAO, Plant Production and Protection (fao.org)", fontsize=7.5, color="#666666")
plt.savefig(f"{FIG}/intro_waffle.png"); plt.close()

# ---------------------------------------------------------------- intro 3: farms per extension officer (GSMA)
fig, ax = plt.subplots(figsize=(6.2, 3.0))
names = ["FAO recommendation", "Kenya", "India"]; vals = [400, 1093, 1162]
b = ax.barh(names[::-1], vals[::-1], color=[ORANGE, ORANGE, AQUA], height=0.55)
for rect, v in zip(b, vals[::-1]): ax.text(v + 15, rect.get_y() + rect.get_height() / 2, f"{v:,} farms", va="center", fontsize=9, color=INK)
ax.set_xlim(0, 1450); ax.set_xlabel("Farms served by one agricultural adviser"); ax.set_title("Few advisers, many farms", fontsize=11, color=INK, loc="left")
ax.text(0, -0.32, "Source: GSMA, 'Detecting and managing crop pests and diseases with AI'", transform=ax.transAxes, fontsize=7.5, color="#666666")
plt.savefig(f"{FIG}/intro_advisers.png"); plt.close()

# ---------------------------------------------------------------- data 1: pipeline
steps = [("54,305", "photos listed in the\nPlantVillage repository"),
         (f"{log['raw_photos']:,}", "photos downloaded:\nup to 180 per class,\nwhole leaves"),
         (f"{log['raw_photos']-log['unreadable_removed']:,}", "pass the integrity\ncheck (0 broken)"),
         (f"{log['raw_photos']-log['unreadable_removed']-log['exact_duplicates_removed']:,}", "after removing exact\nduplicates (-1)"),
         (f"{log['clean_photos']:,}", "after removing near-\nduplicates (-5)"),
         ("70 / 15 / 15 %", "train / validation / test\n4,782 / 1,053 / 1,036\nsplit by leaf")]
fig, ax = plt.subplots(figsize=(11.5, 2.5)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 2.4)
for i, (big, small) in enumerate(steps):
    x = i * 1.95 + 0.05
    ax.add_patch(FancyBboxPatch((x, 0.35), 1.7, 1.6, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#eef5fd" if i < 5 else "#fff1ea", ec=BLUE if i < 5 else ORANGE, lw=1.4))
    ax.text(x + 0.85, 1.5, big, ha="center", va="center", fontsize=11.5 if i < 5 else 10.5, weight="bold", color=INK)
    ax.text(x + 0.85, 0.82, small, ha="center", va="center", fontsize=7.6, color="#444444", linespacing=1.25)
    if i < 5: ax.annotate("", xy=(x + 1.93, 1.15), xytext=(x + 1.72, 1.15), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.5))
plt.savefig(f"{FIG}/data_pipeline.png"); plt.close()

# ---------------------------------------------------------------- data 2: class counts
cc = m.groupby(["class_name", "is_healthy"]).size().reset_index(name="n").sort_values("n")
lab = [f"{r.class_name.split('___')[0].replace('_',' ').replace(',','')[:18]} - {r.class_name.split('___')[1].replace('_',' ')[:26]}" for r in cc.itertuples()]
fig, ax = plt.subplots(figsize=(7.6, 8.6))
ax.barh(range(len(cc)), cc.n, color=[AQUA if h else ORANGE for h in cc.is_healthy], height=0.7)
ax.set_yticks(range(len(cc))); ax.set_yticklabels(lab, fontsize=7.2); ax.set_xlabel("Photos after cleaning")
ax.set_title("38 classes, nearly balanced (healthy = aqua, diseased = orange)", fontsize=10.5, color=INK, loc="left")
ax.set_xlim(0, 215)
plt.savefig(f"{FIG}/data_class_counts.png"); plt.close()

# ---------------------------------------------------------------- data 3: sample of what the dataset looks like for ONE leaf
g = m.groupby("leaf_group").size().sort_values(ascending=False)
gid = [k for k in g.index if "official_map" in m[m.leaf_group == k].group_source.iloc[0] and 6 <= g[k] <= 14][0]
rows = m[m.leaf_group == gid].head(6)
fig, axes = plt.subplots(1, 6, figsize=(11, 2.2))
for ax, r in zip(axes, rows.itertuples()):
    ax.imshow(img(r)); ax.axis("off")
fig.suptitle("Six photographs of the SAME physical leaf (one leaf group) - they must never be split between training and testing",
             fontsize=9.5, color=INK, y=1.04)
plt.savefig(f"{FIG}/data_same_leaf.png"); plt.close()

# ---------------------------------------------------------------- data 4: random vs leaf-aware split schematic
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
cols = [BLUE, ORANGE, AQUA]
rs = np.random.RandomState(5)
for k, ax in enumerate(axes):
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.6); ax.axis("off")
    for leaf in range(6):
        for ph in range(4):
            if k == 0:
                s = rs.choice(3, p=[0.6, 0.2, 0.2])
            else:
                s = [0, 0, 0, 1, 2, 0][leaf]
            ax.add_patch(Rectangle((ph * 1.1 + 0.2, 5.4 - leaf * 0.9), 0.95, 0.72, fc=cols[s], ec="white"))
        ax.text(5.1, 5.75 - leaf * 0.9, f"leaf {leaf+1}", va="center", fontsize=8, color="#555555")
    ax.set_title(["Random split of photos: the same leaf lands in\ntrain AND test, so the test is too easy (leak)",
                  "Leaf-aware split (used here): every leaf stays\nentirely in one set, so the test is honest"][k], fontsize=9.5, color=INK, loc="left")
for i, (c, t) in enumerate(zip(cols, ["train", "validation", "test"])):
    axes[1].add_patch(Rectangle((7.2, 4.7 - i * 0.9), 0.5, 0.5, fc=c)); axes[1].text(7.9, 4.95 - i * 0.9, t, va="center", fontsize=9)
plt.savefig(f"{FIG}/data_split_schematic.png"); plt.close()

# ---------------------------------------------------------------- data 5: sample photos by split + brightness / sharpness
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
for ax, col, ttl, xl in ((axes[0], "brightness", "Brightness of photos", "mean grey level (0-255)"),
                         (axes[1], "sharpness", "Sharpness of photos", "variance of edge filter (log scale)")):
    for h_, c_, nm in ((1, AQUA, "healthy"), (0, ORANGE, "diseased")):
        v = m[m.is_healthy == h_][col]
        if col == "sharpness": v = np.log10(v)
        ax.hist(v, bins=40, alpha=0.7, color=c_, label=nm, lw=0)
    ax.set_title(ttl, fontsize=10, color=INK, loc="left"); ax.set_xlabel(xl); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/data_brightness_sharpness.png"); plt.close()

# stats for the site
st = {"brightness_mean": float(m.brightness.mean()), "sharpness_median": float(m.sharpness.median()),
      "healthy": int(m.is_healthy.sum()), "diseased": int((1 - m.is_healthy).sum()),
      "crops": int(m.crop.nunique()), "min_class": int(m.groupby("class_name").size().min()), "max_class": int(m.groupby("class_name").size().max())}
json.dump(st, open(os.path.join(ROOT, "results", "eda_stats.json"), "w"), indent=2)
print(st)
