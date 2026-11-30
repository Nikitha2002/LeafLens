"""
10_gradcam.py - "what is the network looking at?"  Grad-CAM heat-maps (Selvaraju et al., 2017) for Model 1 and Model 3.
A heat-map marks the image regions whose features pushed the network towards its answer.
Output: figures/res_gradcam.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf, keras
from common import *

m, cl = load_manifest()
te = (m.split == "test").values
tm = m[te].reset_index(drop=True)
y = tm.label.values
X128 = load_images(m, 96)[te]
C4 = np.load(os.path.join(CACHE, "conv4_160.npy"))[te]
scratch = keras.models.load_model(os.path.join(ROOT, "models/scratch_cnn.keras"))
ft = keras.models.load_model(os.path.join(ROOT, "models/transfer_finetune_conv5.keras"))
short = [f"{c.crop}: {c.condition}" for c in cl.itertuples()]


def logit_head(model):
    """Same network, but the final softmax is removed: Grad-CAM on probabilities vanishes when the network is ~100% sure."""
    d = model.layers[-1]
    z = keras.layers.Dense(38, activation=None)
    out = z(d.input)
    z.set_weights(d.get_weights())
    return out


scratch_logits = logit_head(scratch)
ft_logits = logit_head(ft)


def cam_scratch(x):
    gm = keras.Model(scratch.input, [scratch.get_layer("last_conv").output, scratch_logits])
    with tf.GradientTape() as t:
        a, p = gm(x[None].astype("float32"), training=False); c = tf.argmax(p[0]); s = p[0, c]
    g = t.gradient(s, a); w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * a, -1))[0].numpy()
    return cam / (cam.max() + 1e-8), int(c)


def cam_ft(c4):
    a = tf.Variable(c4[None].astype("float32"))
    gm = keras.Model(ft.input, ft_logits)
    with tf.GradientTape() as t:
        p = gm(a, training=False); c = tf.argmax(p[0]); s = p[0, c]
    g = t.gradient(s, a); w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * a, -1))[0].numpy()
    return cam / (cam.max() + 1e-8), int(c)


rs = np.random.RandomState(11)
wanted = ["Tomato___Late_blight", "Apple___Apple_scab", "Grape___Black_rot", "Corn_(maize)___Common_rust_", "Potato___Early_blight", "Strawberry___Leaf_scorch"]
idx = []
for w in wanted:
    c = np.where(tm.class_name == w)[0]
    if len(c): idx.append(int(rs.choice(c)))
fig, axes = plt.subplots(3, len(idx), figsize=(2.2 * len(idx), 6.8))
for j, i in enumerate(idx):
    img = np.asarray(Image.open(os.path.join(RAW_IMG, tm.class_name[i], tm.file[i])).convert("RGB").resize((256, 256)))
    cs, ps = cam_scratch(X128[i]); cf, pf = cam_ft(C4[i])
    axes[0, j].imshow(img); axes[0, j].set_title(short[y[i]][:26], fontsize=7.5)
    for r, (cam, p) in enumerate(((cs, ps), (cf, pf)), start=1):
        up = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((256, 256), Image.BICUBIC)) / 255.0
        axes[r, j].imshow(img); axes[r, j].imshow(up, cmap="jet", alpha=0.45)
        axes[r, j].set_title(("OK: " if p == y[i] else "WRONG: ") + short[p][:24], fontsize=7, color="#00805f" if p == y[i] else "#c0392b")
    for r in range(3): axes[r, j].axis("off")
axes[0, 0].text(-0.06, 0.5, "photo", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
axes[1, 0].text(-0.06, 0.5, "Model 1 looks at", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
axes[2, 0].text(-0.06, 0.5, "Model 3 looks at", transform=axes[2, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "figures", "res_gradcam.png"), bbox_inches="tight", facecolor="white"); plt.close()
print("gradcam done")
