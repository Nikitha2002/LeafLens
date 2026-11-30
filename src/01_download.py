"""
01_download.py - GATHER the raw data.

Source: PlantVillage dataset (Hughes & Salathe 2015; Mohanty et al. 2016), GitHub: spMohanty/PlantVillage-Dataset
  * raw/color/<Crop___Condition>/<uuid>___<tag> <number>.JPG   54,305 leaf photographs, 38 classes
  * leaf_grouping/filtered_leafmaps/*.csv                          tells which photos show the SAME physical leaf

Because the same leaf is photographed several times, a random train/test split would put near-identical photos
on both sides ("data leakage"). We therefore keep the leaf grouping and later split by leaf.

Sampling (CPU-only project => we use a balanced subset): for every class, whole leaves are drawn at random
until the class has >= CAP photos (smaller classes are taken completely).

Outputs:  data/raw/images/<class>/<file>.JPG      (downloaded photos)
          data/raw/manifest_raw.csv               (one row per downloaded photo)
"""
import os, re, csv, random, hashlib, json, urllib.parse, urllib.request, concurrent.futures as cf
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "data", "raw")
CAP = 180
random.seed(42)
BASE = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/"

os.makedirs(RAW, exist_ok=True)
file_list_path = os.path.join(RAW, "file_list.txt")
if not os.path.exists(file_list_path):
    packaged = os.path.join(ROOT, "docs", "data", "file_list.txt")
    if os.path.exists(packaged):
        import shutil
        shutil.copyfile(packaged, file_list_path)
    else:
        raise FileNotFoundError("The PlantVillage file list is missing from docs/data/file_list.txt")
mapdir = os.path.join(RAW, "leafmaps")
os.makedirs(mapdir, exist_ok=True)
if not any(x.endswith(".csv") for x in os.listdir(mapdir)):
    api = "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/leaf_grouping/filtered_leafmaps"
    req = urllib.request.Request(api, headers={"User-Agent": "LeafLens-academic-project"})
    with urllib.request.urlopen(req, timeout=45) as response:
        listings = json.load(response)
    for entry in listings:
        if entry.get("name", "").endswith(".csv"):
            urllib.request.urlretrieve(entry["download_url"], os.path.join(mapdir, entry["name"]))
files = [l.strip() for l in open(file_list_path) if l.strip()]
rows = []
for f in files:
    _, _, cls, name = f.split("/", 3)
    rows.append((cls, name, f))
allf = pd.DataFrame(rows, columns=["class_name", "file", "repo_path"])
tag = allf.file.str.split("___", n=1).str[1]                  # e.g. "FREC_Scab 3335.JPG"
allf["tag"] = tag.fillna(allf.file)                           # a few files have no uuid prefix

# ---- leaf ids from the official leaf maps; classes without a map get a proxy: 5 consecutive photo numbers = 1 leaf
leaf = {}
mapdir = os.path.join(RAW, "leafmaps")
for fn in os.listdir(mapdir):
    cls = fn[:-4]
    m = pd.read_csv(os.path.join(mapdir, fn))
    leaf[cls] = {r["File Name"]: str(r["Leaf #"]) for _, r in m.iterrows()}


def leaf_id(r):
    cls, tag = r.class_name, r.tag
    if cls in leaf and tag in leaf[cls]:
        return f"{cls}|L{leaf[cls][tag]}", "official_map"
    # a few files are re-saved copies ("... 8315 copy 2.jpg"): strip the suffix so a copy stays with its original
    base = re.sub(r"\s*copy(\s*\d+)?(?=\.\w+$)", "", tag, flags=re.I)
    num = re.search(r"(\d+)\.\w+$", base)
    blk = int(num.group(1)) // 5 if num else int(hashlib.sha256(base.encode("utf-8")).hexdigest()[:12], 16) % 100000
    return f"{cls}|B{blk}", "proxy_block"


tmp = allf.apply(leaf_id, axis=1, result_type="expand")
allf["leaf_group"], allf["group_source"] = tmp[0], tmp[1]
print("total photos listed:", len(allf), "| distinct leaf groups:", allf.leaf_group.nunique())

# ---- balanced, leaf-aware sample
chosen = []
for cls, g in allf.groupby("class_name"):
    groups = list(g.groupby("leaf_group"))
    random.shuffle(groups)
    n = 0
    for gid, gg in groups:
        if n >= CAP:
            break
        chosen.append(gg)
        n += len(gg)
sample = pd.concat(chosen).reset_index(drop=True)
print("sampled photos:", len(sample), "| classes:", sample.class_name.nunique())


def fetch(r):
    out = os.path.join(RAW, "images", r.class_name, r.file)
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return True
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = BASE + urllib.parse.quote(r.repo_path)
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp, open(out, "wb") as fh:
                fh.write(resp.read())
            return True
        except Exception:
            pass
    return False


with cf.ThreadPoolExecutor(16) as ex:
    ok = list(ex.map(fetch, [r for r in sample.itertuples()]))
sample["downloaded"] = ok
print("downloaded OK:", sum(ok), "failed:", len(ok) - sum(ok))
sample.drop(columns=["repo_path"]).to_csv(os.path.join(RAW, "manifest_raw.csv"), index=False)
