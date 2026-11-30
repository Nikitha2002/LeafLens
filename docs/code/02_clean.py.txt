"""
02_clean.py - CLEAN and PREPARE the data (inputs: data/raw/manifest_raw.csv + downloaded photos).

Steps (each step's counts are written to results/cleaning_log.json and shown on the website)
  1. Integrity check       : can the file be opened and decoded as an RGB image of the expected size?
  2. Exact duplicates      : identical bytes (MD5) -> keep the first copy only
  3. Near duplicates       : 64-bit difference-hash (dHash); photos whose hashes differ in <= 3 bits are visually the
                             same picture. Keep one per near-duplicate cluster.
  4. Label preparation     : class name  ->  crop, condition, healthy/diseased flag, integer id (0..37)
  5. Leaf-aware split      : 70 / 15 / 15 % train / val / test, split by LEAF GROUP (never by photo) and stratified by class
  6. Image statistics      : size, brightness, sharpness (variance of Laplacian-like filter) for the EDA figures

Outputs: data/clean/manifest_clean.csv, data/clean/classes.csv, results/cleaning_log.json
"""
import os, json, hashlib, random
import numpy as np, pandas as pd
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW, CLEAN, RES = (os.path.join(ROOT, p) for p in ("data/raw", "data/clean", "results"))
os.makedirs(CLEAN, exist_ok=True); os.makedirs(RES, exist_ok=True)
random.seed(42); np.random.seed(42)
log = {}

m = pd.read_csv(os.path.join(RAW, "manifest_raw.csv"))
m["path"] = RAW + "/images/" + m.class_name + "/" + m.file
log["raw_photos"] = len(m)

# ---------- 1. integrity -------------------------------------------------------------
ok, w, h, bright, sharp, md5, dh = [], [], [], [], [], [], []
for p in m.path:
    try:
        with open(p, "rb") as f:
            md5.append(hashlib.md5(f.read()).hexdigest())
        im = Image.open(p); im.load()
        im = im.convert("RGB")
        a = np.asarray(im, dtype=np.float32)
        g = a.mean(axis=2)
        lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        w.append(im.width); h.append(im.height)
        bright.append(float(g.mean())); sharp.append(float(lap.var()))
        s = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
        bits = (s[:, 1:] > s[:, :-1]).flatten()
        dh.append(int("".join("1" if b else "0" for b in bits), 2))
        ok.append(True)
    except Exception as e:
        ok.append(False); w.append(0); h.append(0); bright.append(np.nan); sharp.append(np.nan); md5.append(""); dh.append(0)
m["readable"], m["width"], m["height"] = ok, w, h
m["brightness"], m["sharpness"], m["md5"], m["dhash"] = bright, sharp, md5, dh
log["unreadable_removed"] = int((~m.readable).sum())
m = m[m.readable].copy()
log["non_256x256_images"] = int(((m.width != 256) | (m.height != 256)).sum())

# ---------- 2. exact duplicates ------------------------------------------------------
dup = m.duplicated("md5", keep="first")
log["exact_duplicates_removed"] = int(dup.sum())
m = m[~dup].copy()

# ---------- 3. near duplicates (dHash within 3 bits, vectorised) --------------------------
m = m.reset_index(drop=True)
H = m.dhash.values.astype(np.uint64)
n = len(H)
drop = np.zeros(n, dtype=bool)
cross_class = 0
for i in range(n):
    if drop[i]:
        continue
    d = np.bitwise_count(H[i + 1:] ^ H[i])
    hit = np.where((d <= 3) & ~drop[i + 1:])[0] + i + 1
    for j in hit:
        if m.class_name[j] != m.class_name[i]:
            cross_class += 1
        drop[j] = True
log["near_duplicates_removed"] = int(drop.sum())
log["near_duplicate_pairs_with_different_class_label"] = int(cross_class)
m = m[~drop].copy().reset_index(drop=True)

# ---------- 4. labels ---------------------------------------------------------------
def nice(s):
    return s.replace("_", " ").replace("(including sour)", "").replace("  ", " ").strip(" ,")

parts = m.class_name.str.split("___", n=1)
m["crop"] = parts.str[0].map(lambda s: nice(s.replace(",_bell", " (bell)").replace("_(maize)", "")).replace("Pepper bell", "Pepper"))
m["condition"] = parts.str[1].map(lambda s: nice(s.rstrip("_")))
m["is_healthy"] = (m.condition.str.lower() == "healthy").astype(int)
classes = sorted(m.class_name.unique())
cid = {c: i for i, c in enumerate(classes)}
m["label"] = m.class_name.map(cid)
pd.DataFrame({"label": range(len(classes)), "class_name": classes,
              "crop": [m[m.class_name == c].crop.iloc[0] for c in classes],
              "condition": [m[m.class_name == c].condition.iloc[0] for c in classes],
              "n_photos": [int((m.class_name == c).sum()) for c in classes]}).to_csv(os.path.join(CLEAN, "classes.csv"), index=False)

# ---------- 5. leaf-aware split ---------------------------------------------------------
split = {}
rng = random.Random(42)
share = {"train": 0.70, "val": 0.15, "test": 0.15}
for cls, g in m.groupby("class_name"):
    sizes = g.groupby("leaf_group").size().to_dict()
    ids = list(sizes); rng.shuffle(ids)
    ids.sort(key=lambda k: -sizes[k])           # biggest leaves first (stable after shuffle), then fill the largest deficit
    tot = sum(sizes.values()); have = {"train": 0, "val": 0, "test": 0}
    for gid in ids:
        deficit = {k: share[k] * tot - have[k] for k in share}
        pick = max(deficit, key=deficit.get)
        split[gid] = pick; have[pick] += sizes[gid]
m["split"] = m.leaf_group.map(split)
log["split_counts"] = m.split.value_counts().to_dict()
log["classes"] = len(classes)
log["clean_photos"] = len(m)
log["leaf_groups"] = int(m.leaf_group.nunique())
log["groups_from_official_map"] = int(m[m.group_source == "official_map"].leaf_group.nunique())
log["groups_from_proxy_blocks"] = int(m[m.group_source == "proxy_block"].leaf_group.nunique())
# leak check: no leaf group appears in two splits
chk = m.groupby("leaf_group").split.nunique()
log["leaf_groups_in_more_than_one_split"] = int((chk > 1).sum())
log["classes_missing_from_a_split"] = [c for c in classes if m[(m.class_name == c)].split.nunique() < 3]

keep = ["file", "class_name", "label", "crop", "condition", "is_healthy", "leaf_group", "group_source", "split",
        "width", "height", "brightness", "sharpness", "md5"]
m[keep].to_csv(os.path.join(CLEAN, "manifest_clean.csv"), index=False)
json.dump(log, open(os.path.join(RES, "cleaning_log.json"), "w"), indent=2)
print(json.dumps(log, indent=2))
print(m.groupby("split").size())
