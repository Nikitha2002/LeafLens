"""
12_build_site.py - assemble the project website (site/) from the real results.
Reads results/*.json|csv, fills the numbers into site_src/part_*.html, copies figures, data and code next to index.html.
"""
import json, re, shutil, glob
import numpy as np
import pandas as pd
from common import ROOT, os

SRC, SITE = os.path.join(ROOT, "site_src"), os.path.join(ROOT, "site")
AUTHOR = os.environ.get("PROJECT_AUTHOR", "LeafLens project team")
RES = os.path.join(ROOT, "results")
if os.path.exists(SITE):
    shutil.rmtree(SITE)
for d in ("assets", "data", "code", "results"):
    os.makedirs(os.path.join(SITE, d))

# ---------------------------------------------------------------- copy files
for f in glob.glob(os.path.join(ROOT, "figures", "*.png")):
    shutil.copy(f, os.path.join(SITE, "assets"))
raw = pd.read_csv(os.path.join(ROOT, "data/raw/manifest_raw.csv"))
raw["source_url"] = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/" + raw.class_name.str.replace(" ", "%20") + "/" + raw.file.str.replace(" ", "%20")
raw.to_csv(os.path.join(SITE, "data/manifest_raw.csv"), index=False)
for f in ("data/clean/manifest_clean.csv", "data/clean/classes.csv", "results/cleaning_log.json", "data/raw/file_list.txt"):
    shutil.copy(os.path.join(ROOT, f), os.path.join(SITE, "data"))
for f in glob.glob(os.path.join(ROOT, "src", "*.py")) + [os.path.join(ROOT, "src", "run_all.sh")]:
    shutil.copy(f, os.path.join(SITE, "code", os.path.basename(f) + ".txt"))  # hosts only serve .txt; real .py/.sh are in the zip
for f in ("metrics.json", "robustness.json", "test_predictions.csv", "top_confusions.json", "confusion_matrix_38_best.csv",
          "scratch_cnn_history.json", "transfer_frozen_history.json", "transfer_finetune_history.json", "scratch_cnn_summary.txt", "eda_stats.json"):
    if os.path.exists(os.path.join(RES, f)):
        shutil.copy(os.path.join(RES, f), os.path.join(SITE, "results"))

# ---------------------------------------------------------------- numbers
log = json.load(open(os.path.join(RES, "cleaning_log.json")))
eda = json.load(open(os.path.join(RES, "eda_stats.json")))
man = pd.read_csv(os.path.join(ROOT, "data/clean/manifest_clean.csv"))
cl = pd.read_csv(os.path.join(ROOT, "data/clean/classes.csv"))
hist = {k: json.load(open(os.path.join(RES, f"{k}_history.json"))) for k in ("scratch_cnn", "transfer_frozen", "transfer_finetune")}
T = {
    "AUTHOR": AUTHOR,
    "N_CLEAN": f"{log['clean_photos']:,}", "N_GROUPS": f"{log['leaf_groups']:,}",
    "N_EXACT": log["exact_duplicates_removed"], "N_NEAR": log["near_duplicates_removed"],
    "N_OFFICIAL": f"{log['groups_from_official_map']:,}", "N_PROXY": f"{log['groups_from_proxy_blocks']:,}",
    "N_TRAIN": f"{log['split_counts']['train']:,}", "MIN_CLASS": eda["min_class"], "MAX_CLASS": eda["max_class"],
    "N_HEALTHY": f"{eda['healthy']:,}", "N_DISEASED": f"{eda['diseased']:,}", "BRIGHT": f"{eda['brightness_mean']:.0f}",
    "P_SCRATCH": f"{int(re.search(r'Trainable params: ([\d,]+)', open(os.path.join(RES, 'scratch_cnn_summary.txt')).read()).group(1).replace(',', '')):,}", "P_FROZEN": f"{int(hist['transfer_frozen']['params_trainable']):,}",
    "P_FT": f"{int(hist['transfer_finetune']['params_trainable']):,}",
}
rows = []
for r in cl.itertuples():
    s = man[man.label == r.label].split.value_counts()
    rows.append(f"<tr><td class='num'>{r.label}</td><td>{r.crop}</td><td>{r.condition}</td><td class='num'>{s.get('train',0)}</td>"
                f"<td class='num'>{s.get('val',0)}</td><td class='num'>{s.get('test',0)}</td><td class='num'>{r.n_photos}</td></tr>")
T["CLASS_TABLE"] = "".join(rows)
purpose = {"train": "Learn the model's numbers", "val": "Choose settings, stop training at the right time", "test": "Final, one-time honest score"}
srows = []
for sp in ("train", "val", "test"):
    d = man[man.split == sp]
    srows.append(f"<tr><td>{sp}</td><td class='num'>{len(d):,}</td><td class='num'>{len(d)/len(man)*100:.1f}%</td>"
                 f"<td class='num'>{d.leaf_group.nunique():,}</td><td>{purpose[sp]}</td></tr>")
T["SPLIT_TABLE"] = "".join(srows)

# optional results/conclusion numbers
PCT = ("accuracy", "top3", "healthy_vs_diseased_acc", "diseased_recall", "crop_acc")
if os.path.exists(os.path.join(RES, "metrics.json")):
    M = json.load(open(os.path.join(RES, "metrics.json")))
    for k, v in M.items():
        for a_ in PCT:
            T[f"{k}__{a_}"] = f"{v[a_]*100:.1f}"
        T[f"{k}__macro_f1"] = f"{v['macro_f1']:.3f}"
        T[f"{k}__ci_lo"], T[f"{k}__ci_hi"] = f"{v['ci95'][0]*100:.1f}", f"{v['ci95'][1]*100:.1f}"
        T[f"{k}__minutes"] = f"{v['train_minutes']:.0f}" if v.get("train_minutes") else "n/a"
    T["best"] = json.load(open(os.path.join(RES, "best_model.json")))["best"]
    T["BEST_NAME"] = M[T["best"]]["name"]
    rows = []
    for k, v in M.items():
        cls = " class='best'" if k == T["best"] else ""
        rows.append(f"<tr{cls}><td>{v['name']}</td><td class='num'>{v['accuracy']*100:.1f}% <span style='color:var(--ink2);font-weight:400'>({v['ci95'][0]*100:.1f}-{v['ci95'][1]*100:.1f})</span></td>"
                    f"<td class='num'>{v['top3']*100:.1f}%</td><td class='num'>{v['macro_f1']:.3f}</td><td class='num'>{v['crop_acc']*100:.1f}%</td>"
                    f"<td class='num'>{v['healthy_vs_diseased_acc']*100:.1f}%</td><td class='num'>{v['diseased_recall']*100:.1f}%</td>"
                    f"<td class='num'>{v['train_minutes']:.0f} min</td></tr>" if v.get("train_minutes") else
                    f"<tr{cls}><td>{v['name']}</td><td class='num'>{v['accuracy']*100:.1f}% <span style='color:var(--ink2);font-weight:400'>({v['ci95'][0]*100:.1f}-{v['ci95'][1]*100:.1f})</span></td>"
                    f"<td class='num'>{v['top3']*100:.1f}%</td><td class='num'>{v['macro_f1']:.3f}</td><td class='num'>{v['crop_acc']*100:.1f}%</td>"
                    f"<td class='num'>{v['healthy_vs_diseased_acc']*100:.1f}%</td><td class='num'>{v['diseased_recall']*100:.1f}%</td><td class='num'>seconds</td></tr>")
    T["METRIC_TABLE"] = "".join(rows)
if os.path.exists(os.path.join(RES, "robustness.json")):
    R = json.load(open(os.path.join(RES, "robustness.json")))
    rrows = []
    for pert, d in R.items():
        rrows.append(f"<tr><td>{pert}</td><td class='num'>{d['scratch']*100:.1f}%</td><td class='num'>{d['transfer_frozen']*100:.1f}%</td><td class='num'>{d['transfer_finetune']*100:.1f}%</td></tr>")
        for k, v in d.items():
            T[f"rob__{pert.replace(' ', '_')}__{k}"] = f"{v*100:.1f}"
    T["ROB_TABLE"] = "".join(rrows)
    stress = [k for k in R if k != "Original"]
    for mk in ("scratch", "transfer_frozen", "transfer_finetune"):
        T[f"ROBMEAN_{mk}"] = f"{sum(R[k][mk] for k in stress) / len(stress) * 100:.1f}"
if os.path.exists(os.path.join(RES, "v1_scratch_cnn_history.json")):
    v1 = np.load(os.path.join(RES, "v1_scratch_test_probs.npy"))
    yt = man[man.split == "test"].label.values
    T["V1_ACC"] = f"{(v1.argmax(1) == yt).mean()*100:.1f}"
if os.path.exists(os.path.join(RES, "top_confusions.json")):
    tc = json.load(open(os.path.join(RES, "top_confusions.json")))
    T["TOP_CONF"] = "".join(f"<tr><td>{c['true']}</td><td>{c['predicted']}</td><td class='num'>{c['count']}</td></tr>" for c in tc)

parts = ["head", "intro", "data", "analysis", "results", "conclusion", "foot"]
html = ""
for p in parts:
    fn = os.path.join(SRC, f"part_{p}.html")
    if os.path.exists(fn):
        html += open(fn).read() + "\n"
html = html.replace("Python 3.13, TensorFlow 2.21 / Keras 3.15, scikit-learn, librosa-free; all code is in", "Python 3.13, TensorFlow 2.21 / Keras 3.15, scikit-learn, Pillow, NumPy, pandas; all code is in")
html = html.replace(":root[data-theme=\"dark\"] header.top,:root:not([data-theme=\"light\"]) header.top{--hdr:1}\n", "")
html = re.sub(r'href="code/([A-Za-z0-9_]+\.(?:py|sh))"', r'href="code/\1.txt"', html)
html = html.replace("and linked from each tab.</p>", "and linked from each tab (shown as .txt so any browser can open them; remove the .txt to run them).</p>")
missing = sorted(set(re.findall(r"\[\[([A-Za-z0-9_]+)\]\]", html)) - set(T))
for k, v in T.items():
    html = html.replace(f"[[{k}]]", str(v))
open(os.path.join(SITE, "index.html"), "w").write(html)
print("site built;", len(html) // 1024, "KB; unresolved tokens:", missing)


# ---------------------------------------------------------------- rubric check: 7-10 sentences per paragraph in Intro + Conclusion
def sentences(t):
    t = re.sub(r"<sup>.*?</sup>", "", t); t = re.sub(r"<[^>]+>", "", t)
    return len(re.findall(r"[.!?](?:\s|$)", t))


for tab in ("introduction", "conclusion"):
    m = re.search(rf'<section class="tab[^"]*" id="{tab}">(.*?)</section>', html, re.S)
    if not m:
        continue
    body = m.group(1).split("<h3>Sources")[0]
    counts = [sentences(p) for p in re.findall(r"<p>(.*?)</p>", body, re.S)]
    print(tab, "paragraph sentence counts:", counts, "OK" if all(7 <= c <= 10 for c in counts) else "<-- CHECK")
