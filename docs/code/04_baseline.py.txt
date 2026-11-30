"""
04_baseline.py - a NON-neural baseline so we can tell how much the neural networks really add.

Each photo is summarised by (a) a 4x4x4 colour histogram in HSV space (64 numbers) and (b) mean/std of each
colour channel (6 numbers). A multinomial logistic regression is trained on those 70 numbers.
Outputs probabilities for val and test:  results/baseline_{val,test}_probs.npy
"""
import time, json
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from PIL import Image

m, cl = load_manifest()
X = load_images(m, 128)


def feats(img):
    hsv = np.asarray(Image.fromarray(img).convert("HSV"), dtype=np.float32) / 255.0
    h, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(4, 4, 4), range=((0, 1),) * 3)
    h = (h / h.sum()).ravel()
    rgb = img.reshape(-1, 3).astype(np.float32) / 255.0
    return np.concatenate([h, rgb.mean(0), rgb.std(0)])


t = time.time()
F = np.stack([feats(x) for x in X])
y = m.label.values
tr, va, te = [(m.split == s).values for s in ("train", "val", "test")]
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
clf.fit(F[tr], y[tr])
for name, msk in (("val", va), ("test", te)):
    p = np.zeros((msk.sum(), 38), dtype=np.float32)
    p[:, clf.classes_] = clf.predict_proba(F[msk])
    np.save(os.path.join(ROOT, "results", f"baseline_{name}_probs.npy"), p)
    print(name, "accuracy", round(float((p.argmax(1) == y[msk]).mean()), 4))
print("time", round(time.time() - t, 1), "s")
json.dump({"train_minutes": (time.time() - t) / 60, "params_trainable": 70 * 38 + 38}, open(os.path.join(ROOT, "results", "baseline_history.json"), "w"))
