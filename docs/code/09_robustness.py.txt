"""
09_robustness.py - "Would it survive a farmer's phone?"  The test photos are re-photographed ON PAPER by simulating
common field problems (dim light, glare, blur, noise, a finger over the lens, a tilted shot, heavy compression).
No model is re-trained: this checks how gracefully each network copes with conditions it never saw in training.
Outputs: results/robustness.json, figures/res_robustness.png, figures/res_perturbation_examples.png
"""
import io, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import ImageFilter, ImageEnhance
import keras
from keras.applications import ResNet50
from keras.applications.resnet import preprocess_input
from common import *

BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})
m, cl = load_manifest()
tm = m[m.split == "test"].reset_index(drop=True)
y = tm.label.values
originals = [] if "--plot-only" in sys.argv else [Image.open(os.path.join(RAW_IMG, r.class_name, r.file)).convert("RGB") for r in tm.itertuples()]


def dim(im, rs): return ImageEnhance.Brightness(im).enhance(0.45)
def glare(im, rs): return ImageEnhance.Brightness(im).enhance(1.7)
def blur(im, rs): return im.filter(ImageFilter.GaussianBlur(3.5))
def noise(im, rs):
    a = np.asarray(im, np.float32) + rs.normal(0, 28, (im.height, im.width, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
def finger(im, rs):
    a = np.asarray(im).copy(); s = 100
    x0, y0 = rs.randint(40, 256 - s - 40, 2); a[y0:y0 + s, x0:x0 + s] = (205, 160, 140)     # skin-coloured patch ~15 % of the photo
    return Image.fromarray(a)
def tilt(im, rs): return im.rotate(35, resample=Image.BILINEAR, fillcolor=(128, 128, 128))
def jpeg(im, rs):
    b = io.BytesIO(); im.save(b, "JPEG", quality=8); b.seek(0); return Image.open(b).convert("RGB")


PERT = [("Original", lambda im, rs: im), ("Dim light", dim), ("Bright glare", glare), ("Blurry", blur), ("Noisy", noise),
        ("Finger over lens", finger), ("Tilted 35 degrees", tilt), ("Heavy compression", jpeg)]

PLOT_ONLY = "--plot-only" in sys.argv      # re-draw the chart from results/robustness.json without re-running the models
if not PLOT_ONLY:
    # ---- models
    base = ResNet50(weights=None, include_top=False, input_shape=(160, 160, 3))
    load_pretrained_resnet50(base, os.path.join(ROOT, "models/pretrained/resnet50_notop.h5"))
    conv4 = keras.Model(base.input, base.get_layer("conv4_block6_out").output)
    tail = keras.Model(base.get_layer("conv4_block6_out").output, base.output)
    scratch = keras.models.load_model(os.path.join(ROOT, "models/scratch_cnn.keras"))
    head = keras.models.load_model(os.path.join(ROOT, "models/transfer_frozen_head.keras"))
    ft = keras.models.load_model(os.path.join(ROOT, "models/transfer_finetune_conv5.keras"))

    out = {}
    examples = {}
    for name, fn in PERT:
        rs = np.random.RandomState(0)
        ims = [fn(im, rs) for im in originals]
        examples[name] = ims[:3]
        x128 = np.stack([np.asarray(i.resize((96, 96), Image.BILINEAR)) for i in ims])
        x160 = np.stack([np.asarray(i.resize((160, 160), Image.BILINEAR)) for i in ims]).astype("float32")
        p1 = scratch.predict(x128, batch_size=128, verbose=0).argmax(1)
        c4 = np.concatenate([conv4.predict(preprocess_input(x160[i:i + 64].copy()), batch_size=32, verbose=0) for i in range(0, len(x160), 64)])
        p3 = ft.predict(c4, batch_size=128, verbose=0).argmax(1)
        g = np.concatenate([tail.predict(c4[i:i + 128], batch_size=64, verbose=0).mean(axis=(1, 2)) for i in range(0, len(c4), 128)])
        p2 = head.predict(g, batch_size=128, verbose=0).argmax(1)
        out[name] = {"scratch": float((p1 == y).mean()), "transfer_frozen": float((p2 == y).mean()), "transfer_finetune": float((p3 == y).mean())}
        print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", "robustness.json"), "w"), indent=2)

else:
    out = json.load(open(os.path.join(ROOT, "results", "robustness.json")))

names = [n for n, _ in PERT]
fig, ax = plt.subplots(figsize=(11, 3.9))
w = 0.26
for k, (key, lab, c) in enumerate([("scratch", "Model 1: CNN from scratch", ORANGE), ("transfer_frozen", "Model 2: frozen ResNet50", AQUA), ("transfer_finetune", "Model 3: fine-tuned ResNet50", BLUE)]):
    ax.bar(np.arange(len(names)) + (k - 1) * w, [out[n][key] * 100 for n in names], w * 0.92, color=c, label=lab)
ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8.5); ax.set_ylabel("test accuracy (%)"); ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14)); ax.grid(axis="y", color="#eeeeee")
plt.savefig(os.path.join(ROOT, "figures", "res_robustness.png")); plt.close()

if not PLOT_ONLY:
  fig, axes = plt.subplots(1, len(PERT), figsize=(13, 1.9))
  for ax, n in zip(axes, names):
    ax.imshow(examples[n][1]); ax.axis("off"); ax.set_title(n, fontsize=7.5, color=INK)
  plt.savefig(os.path.join(ROOT, "figures", "res_perturbation_examples.png")); plt.close()
