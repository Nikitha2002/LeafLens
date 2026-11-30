"""
08_evaluate.py - turn the saved predictions into metrics, confusion matrices and figures.
Everything here is computed on the held-out TEST leaves (1,036 photos from leaves never seen in training/validation).
"""
import json, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from common import *

BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cccccc", "axes.labelcolor": "#444444", "xtick.color": "#555555",
                     "ytick.color": "#555555", "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})
FIG, RES = os.path.join(ROOT, "figures"), os.path.join(ROOT, "results")
m, cl = load_manifest()
te = (m.split == "test").values
y = m.label.values[te]
healthy_of = cl.condition.str.lower().eq("healthy").astype(int).values
crop_of = pd.factorize(cl.crop)[0]
crops = list(pd.factorize(cl.crop)[1])
short = [f"{c.crop}: {c.condition}"[:30] for c in cl.itertuples()]

MODELS = [("baseline", "Baseline: colour histogram + logistic regression", GRAY),
          ("scratch", "Model 1: CNN from scratch", ORANGE),
          ("transfer_frozen", "Model 2: ResNet50 frozen + new head", AQUA),
          ("transfer_finetune", "Model 3: ResNet50 conv5 fine-tuned", BLUE)]
P = {k: np.load(f"{RES}/{k}_test_probs.npy") for k, _, _ in MODELS}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


metrics = {}
for k, name, _ in MODELS:
    pr = P[k].argmax(1)
    acc = float((pr == y).mean())
    top3 = float(np.mean([y[i] in np.argsort(-P[k][i])[:3] for i in range(len(y))]))
    f1 = float(f1_score(y, pr, average="macro"))
    ph, yh = healthy_of[pr], healthy_of[y]
    dis_recall = float(((ph == 0) & (yh == 0)).sum() / (yh == 0).sum())
    hdis_acc = float((ph == yh).mean())
    crop_acc = float((crop_of[pr] == crop_of[y]).mean())
    lo, hi = wilson(int((pr == y).sum()), len(y))
    metrics[k] = dict(name=name, accuracy=acc, ci95=[lo, hi], top3=top3, macro_f1=f1, healthy_vs_diseased_acc=hdis_acc,
                      diseased_recall=dis_recall, crop_acc=crop_acc, n_test=int(len(y)))
    hn = {"scratch": "scratch_cnn"}.get(k, k)
    hs = json.load(open(f"{RES}/{hn}_history.json")) if os.path.exists(f"{RES}/{hn}_history.json") else {}
    metrics[k]["train_minutes"] = hs.get("train_minutes")
    tp = hs.get("params_trainable", hs.get("params"))
    if k == "scratch" and os.path.exists(f"{RES}/scratch_cnn_summary.txt"):          # total params also count BatchNorm running statistics
        tp = int(re.search(r"Trainable params: ([\d,]+)", open(f"{RES}/scratch_cnn_summary.txt").read()).group(1).replace(",", ""))
    metrics[k]["trainable_params"] = tp
json.dump(metrics, open(f"{RES}/metrics.json", "w"), indent=2)
for k in metrics: print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in metrics[k].items() if a != "name"})
best = max(("scratch", "transfer_frozen", "transfer_finetune"), key=lambda k: metrics[k]["accuracy"])
print("best NN:", best)
json.dump({"best": best}, open(f"{RES}/best_model.json", "w"))

# ------------------------------------------------------------------ comparison bars
fig, ax = plt.subplots(figsize=(8.6, 3.6))
names = ["Baseline\n(no neural net)", "Model 1\nCNN from scratch", "Model 2\nResNet50 frozen", "Model 3\nResNet50 fine-tuned"]
vals = [metrics[k]["accuracy"] * 100 for k, _, _ in MODELS]
bars = ax.bar(names, vals, color=[c for _, _, c in MODELS], width=0.6)
for b, k in zip(bars, [k for k, _, _ in MODELS]):
    lo, hi = metrics[k]["ci95"]
    ax.errorbar(b.get_x() + b.get_width() / 2, metrics[k]["accuracy"] * 100, yerr=[[metrics[k]["accuracy"] * 100 - lo * 100], [hi * 100 - metrics[k]["accuracy"] * 100]],
                color="#444444", capsize=4, lw=1.2)
    ax.text(b.get_x() + b.get_width() / 2, hi * 100 + 1.2, f"{metrics[k]['accuracy']*100:.1f}%", ha="center", fontsize=10, weight="bold", color=INK)
ax.set_ylim(0, 112); ax.set_ylabel("Accuracy on unseen test leaves (%)"); ax.set_yticks(range(0, 101, 20))
ax.set_title("Which of 38 leaf conditions? Test accuracy (bars: 95% confidence interval)", fontsize=10.5, color=INK, loc="left")
plt.savefig(f"{FIG}/res_model_comparison.png"); plt.close()

# ------------------------------------------------------------------ training curves
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
for ax, (k, ttl) in zip(axes, [("scratch_cnn", "Model 1: CNN from scratch"), ("transfer_frozen", "Model 2: frozen ResNet50 + head"), ("transfer_finetune", "Model 3: fine-tuned conv5")]):
    h = json.load(open(f"{RES}/{k}_history.json"))
    ep = np.arange(1, len(h["accuracy"]) + 1)
    ax.plot(ep, np.array(h["accuracy"]) * 100, color=ORANGE, lw=2, label="training")
    ax.plot(ep, np.array(h["val_accuracy"]) * 100, color=BLUE, lw=2, label="validation")
    ax.set_title(ttl, fontsize=9.5, color=INK, loc="left"); ax.set_xlabel("epoch (one pass over the training photos)")
    ax.set_ylim(0, 102); ax.grid(axis="y", color="#eeeeee")
axes[0].set_ylabel("accuracy (%)"); axes[0].legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(f"{FIG}/res_training_curves.png"); plt.close()

# ------------------------------------------------------------------ confusion matrices
cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe3fa", BLUE, "#0d3b73"])
pr = P[best].argmax(1)
cm = confusion_matrix(y, pr, labels=range(38))
cmn = cm / cm.sum(1, keepdims=True).clip(1)
fig, ax = plt.subplots(figsize=(10.5, 9.6))
im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
ax.set_xticks(range(38)); ax.set_xticklabels(short, rotation=90, fontsize=6.3); ax.set_yticks(range(38)); ax.set_yticklabels(short, fontsize=6.3)
ax.set_xlabel("Predicted by the network"); ax.set_ylabel("True condition (from the dataset)")
ax.set_title(f"Confusion matrix, {metrics[best]['name']} - share of each true class (rows) given each prediction", fontsize=10, color=INK, loc="left")
for s in ax.spines.values(): s.set_visible(False)
cb = plt.colorbar(im, fraction=0.03, pad=0.01); cb.set_label("share of the true class", fontsize=8)
plt.savefig(f"{FIG}/res_confusion_38.png"); plt.close()
np.savetxt(f"{RES}/confusion_matrix_38_best.csv", cm, fmt="%d", delimiter=",", header=",".join(short), comments="")

# healthy-vs-diseased 2x2 for all four models
fig, axes = plt.subplots(1, 4, figsize=(12, 3.1))
for ax, (k, name, col) in zip(axes, MODELS):
    ph, yh = healthy_of[P[k].argmax(1)], healthy_of[y]
    c2 = confusion_matrix(yh, ph, labels=[0, 1])
    ax.imshow(c2 / c2.sum(1, keepdims=True), cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{c2[i, j]}\n({c2[i, j]/c2[i].sum()*100:.1f}%)", ha="center", va="center", fontsize=9,
                    color="white" if c2[i, j] / c2[i].sum() > 0.5 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["diseased", "healthy"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["diseased", "healthy"])
    ax.set_title(["Baseline", "Model 1", "Model 2", "Model 3"][[m_[0] for m_ in MODELS].index(k)], fontsize=10, color=INK)
    ax.set_xlabel("predicted")
    for s in ax.spines.values(): s.set_visible(False)
axes[0].set_ylabel("true")
plt.tight_layout(); plt.savefig(f"{FIG}/res_confusion_healthy.png"); plt.close()

# crop level (which plant?) for best model
cc = np.zeros((len(crops), len(crops)), int)
for t, p_ in zip(y, pr): cc[crop_of[t], crop_of[p_]] += 1
fig, ax = plt.subplots(figsize=(6.6, 5.6))
ax.imshow(cc / cc.sum(1, keepdims=True), cmap=cmap, vmin=0, vmax=1)
ax.set_xticks(range(len(crops))); ax.set_xticklabels(crops, rotation=60, ha="right", fontsize=8); ax.set_yticks(range(len(crops))); ax.set_yticklabels(crops, fontsize=8)
for i in range(len(crops)):
    for j in range(len(crops)):
        if cc[i, j]: ax.text(j, i, cc[i, j], ha="center", va="center", fontsize=6.5, color="white" if cc[i, j] / cc[i].sum() > .5 else INK)
ax.set_xlabel("predicted crop"); ax.set_ylabel("true crop"); ax.set_title("Which plant is it? (counts of test photos)", fontsize=10, color=INK, loc="left")
for s in ax.spines.values(): s.set_visible(False)
plt.savefig(f"{FIG}/res_confusion_crop.png"); plt.close()

# ------------------------------------------------------------------ per-class F1 (best vs scratch)
pc = {k: precision_recall_fscore_support(y, P[k].argmax(1), labels=range(38), zero_division=0)[2] for k in ("scratch", best)}
order = np.argsort(pc[best])
fig, ax = plt.subplots(figsize=(7.4, 8.4))
ax.hlines(range(38), pc["scratch"][order], pc[best][order], color="#cccccc", lw=2)
ax.scatter(pc["scratch"][order], range(38), color=ORANGE, s=34, label="Model 1: CNN from scratch", zorder=3)
ax.scatter(pc[best][order], range(38), color=BLUE, s=34, label=metrics[best]["name"].split(": ")[1] if best != "scratch" else "best", zorder=3)
ax.set_yticks(range(38)); ax.set_yticklabels([short[i] for i in order], fontsize=7); ax.set_xlim(0.2, 1.03)
ax.set_xlabel("F1 score on test leaves (1.0 = perfect)"); ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.grid(axis="x", color="#eeeeee")
ax.set_title("Per-condition F1 score", fontsize=10.5, color=INK, loc="left")
plt.savefig(f"{FIG}/res_per_class_f1.png"); plt.close()

# ------------------------------------------------------------------ most confused pairs
pairs = [(cm[i, j], i, j) for i in range(38) for j in range(38) if i != j and cm[i, j] > 0]
pairs.sort(reverse=True)
top = pairs[:8]
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.barh([f"{short[i]}  ->  {short[j]}" for _, i, j in top][::-1], [c for c, _, _ in top][::-1], color=ORANGE, height=0.6)
ax.set_xlabel("test photos"); ax.set_title("The eight most frequent mix-ups (true -> predicted)", fontsize=10, color=INK, loc="left")
for yy, (c, _, _) in enumerate([t for t in top][::-1]): ax.text(c + 0.05, yy, str(c), va="center", fontsize=8)
ax.tick_params(axis="y", labelsize=7.5)
plt.savefig(f"{FIG}/res_top_confusions.png"); plt.close()
json.dump([{"true": short[i], "predicted": short[j], "count": int(c)} for c, i, j in top], open(f"{RES}/top_confusions.json", "w"), indent=1)

# ------------------------------------------------------------------ error gallery
wrong = np.where(pr != y)[0]
conf = P[best][np.arange(len(y)), pr]
sel = wrong[np.argsort(-conf[wrong])][:8]
tm = m[te].reset_index(drop=True)
fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.8))
for ax, i in zip(axes.ravel(), sel):
    r = tm.iloc[i]
    ax.imshow(Image.open(os.path.join(RAW_IMG, r.class_name, r.file)).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"true: {short[y[i]]}\nsaid: {short[pr[i]]} ({conf[i]*100:.0f}%)", fontsize=7.5, color=INK)
    for s in ax.spines.values(): s.set_edgecolor(ORANGE); s.set_linewidth(2.5)
for ax in axes.ravel()[len(sel):]: ax.axis("off")
plt.tight_layout(); plt.savefig(f"{FIG}/res_error_gallery.png"); plt.close()
print("wrong:", len(wrong), "of", len(y))

# ------------------------------------------------------------------ downloadable predictions
out = tm[["file", "class_name", "crop", "condition"]].copy()
for k, _, _ in MODELS:
    out[f"pred_{k}"] = [cl.class_name[i] for i in P[k].argmax(1)]
    out[f"conf_{k}"] = P[k].max(1).round(4)
out.to_csv(f"{RES}/test_predictions.csv", index=False)
