"""
06_transfer.py - Models 2 and 3: TRANSFER LEARNING from a ResNet50 that was already trained on ImageNet
(1.2 million everyday photos). The network has already learned edges, textures, spots and shapes; we reuse that.

  Model 2 "frozen"    : ResNet50 kept frozen -> 2048 numbers per photo -> small trained classifier (256 hidden units).
  Model 3 "fine-tune" : the last ResNet stage (conv5, 3 residual blocks) is ALSO re-trained on leaves, starting
                        from its ImageNet weights, with a gentle learning rate.

To make CPU training possible, the frozen part (up to conv4) is run ONCE per photo and cached.
Photos are 160x160. Outputs: results/transfer_*_{val,test}_probs.npy, models/transfer_*.keras, histories.
"""
import json, time
from common import *
import keras
from keras import layers
from keras.applications import ResNet50
from keras.applications.resnet import preprocess_input

keras.utils.set_random_seed(SEED)
SIZE = 160
m, cl = load_manifest()
X = load_images(m, SIZE)
y = m.label.values
tr, va, te = [(m.split == s).values for s in ("train", "val", "test")]

base = ResNet50(weights=None, include_top=False, input_shape=(SIZE, SIZE, 3))
print("pretrained layers loaded:", load_pretrained_resnet50(base, os.path.join(ROOT, "models/pretrained/resnet50_notop.h5")))
base.trainable = False
conv4 = keras.Model(base.input, base.get_layer("conv4_block6_out").output)
tail_in = base.get_layer("conv4_block6_out").output
tail = keras.Model(tail_in, base.output, name="conv5_tail")          # conv5 stage (shares the pretrained layers)

# ---- cache conv4 feature maps (float16) -------------------------------------------------
fn = os.path.join(CACHE, f"conv4_{SIZE}.npy")
if os.path.exists(fn):
    C4 = np.load(fn)
else:
    t = time.time()
    C4 = np.zeros((len(X), 10, 10, 1024), dtype=np.float16)
    for i in range(0, len(X), 64):
        C4[i:i + 64] = conv4.predict(preprocess_input(X[i:i + 64].astype("float32")), batch_size=32, verbose=0)
    np.save(fn, C4)
    print("conv4 features cached in", round((time.time() - t) / 60, 1), "min")

# frozen-model features = conv5 output pooled
t = time.time()
G = np.zeros((len(X), 2048), dtype=np.float32)
for i in range(0, len(X), 128):
    G[i:i + 128] = tail.predict(C4[i:i + 128].astype("float32"), batch_size=64, verbose=0).mean(axis=(1, 2))
print("conv5 pooled features:", G.shape, round(time.time() - t, 1), "s")
np.save(os.path.join(CACHE, "gap_frozen.npy"), G)


def save(name, model, histories, feats_val, feats_test, t0, extra=None):
    json.dump({k: [float(v) for v in vs] for k, vs in histories.history.items()} |
              {"train_minutes": (time.time() - t0) / 60, "params_trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights))} | (extra or {}),
              open(os.path.join(ROOT, "results", f"{name}_history.json"), "w"))
    for nm, F, msk in (("val", feats_val, va), ("test", feats_test, te)):
        p = model.predict(F, batch_size=128, verbose=0)
        np.save(os.path.join(ROOT, "results", f"{name}_{nm}_probs.npy"), p)
        print(name, nm, "accuracy", round(float((p.argmax(1) == y[msk]).mean()), 4))


# ---- Model 2: frozen ResNet50 + trained head ------------------------------------------
inp = keras.Input((2048,))
x = layers.Dropout(0.3)(inp)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
head = keras.Model(inp, layers.Dense(38, activation="softmax")(x), name="frozen_head")
head.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
t0 = time.time()
h = head.fit(G[tr], y[tr], validation_data=(G[va], y[va]), epochs=60, batch_size=64, verbose=2,
             callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
                        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, verbose=0)])
head.save(os.path.join(ROOT, "models", "transfer_frozen_head.keras"))
save("transfer_frozen", head, h, G[va], G[te], t0)

# ---- Model 3: fine-tune the conv5 stage + new head ------------------------------------------
base.trainable = True
for l in tail.layers:                                    # keep BatchNorm statistics fixed (stable with small data)
    if isinstance(l, layers.BatchNormalization):
        l.trainable = False
feat_in = keras.Input((10, 10, 1024))
z = layers.GlobalAveragePooling2D()(tail(feat_in))
z = layers.Dropout(0.4)(z)
z = layers.Dense(38, activation="softmax")(z)
ft = keras.Model(feat_in, z, name="finetune_conv5")
ft.compile(keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(2e-4, decay_steps=8 * (tr.sum() // 32 + 1))),
           "sparse_categorical_crossentropy", metrics=["accuracy"])
t0 = time.time()


class Feat(keras.utils.PyDataset):
    def __init__(self, idx, bs=32, shuffle=True):
        super().__init__(); self.idx, self.bs, self.shuffle = np.where(idx)[0], bs, shuffle; self.on_epoch_end()
    def on_epoch_end(self):
        if self.shuffle: np.random.shuffle(self.idx)
    def __len__(self): return int(np.ceil(len(self.idx) / self.bs))
    def __getitem__(self, i):
        j = np.sort(self.idx[i * self.bs:(i + 1) * self.bs])
        return C4[j].astype("float32"), y[j]


h = ft.fit(Feat(tr), validation_data=Feat(va, 64, False), epochs=8, verbose=2)
ft.save(os.path.join(ROOT, "models", "transfer_finetune_conv5.keras"))
fv, fe = C4[va].astype("float32"), C4[te].astype("float32")
save("transfer_finetune", ft, h, fv, fe, t0)
