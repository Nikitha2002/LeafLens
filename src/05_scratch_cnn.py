"""
05_scratch_cnn.py - Model 1: a convolutional neural network trained FROM SCRATCH (no pretrained knowledge).

Architecture (see figures/arch_scratch_cnn.png):
  96x96x3 photo -> rescale to 0-1 -> [random flip / rotate / zoom / brightness / contrast] (training only)
  -> 4 convolutional stages (32, 64, 128, 256 filters; 1, 2, 2 and 1 conv layers of 3x3 + BatchNorm + ReLU;
     2x2 max-pooling after the first three) -> global average pooling -> dropout 0.4 -> 38-way softmax
Training: Adam, batch 64, 18 epochs, cosine learning-rate decay 0.001 -> 0.00001, weights of the best-validation-accuracy epoch kept.
(Attempt 1 used a plateau-halving schedule with early stopping; it stopped at epoch 13 and restored epoch 7 -> test accuracy 68.9%.
 Its validation curve was very noisy, so attempt 2 uses a smooth cosine decay instead. Both are reported on the website.)
(BatchNorm momentum is 0.9 instead of the Keras default 0.99: with the default, the running statistics lagged behind the fast-moving
 weights and validation accuracy stayed near chance for the first epochs.)
(A first version with 128x128 inputs and two convs in every stage needed ~190 s per epoch on the 2-core CPU, so this lighter
 version was used instead.)
"""
import json, time
from common import *
import keras
from keras import layers

keras.utils.set_random_seed(SEED)
m, cl = load_manifest()
X = load_images(m, 96)
y = m.label.values
tr, va, te = [(m.split == s).values for s in ("train", "val", "test")]


def block(x, f, n=2, pool=True):
    for _ in range(n):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation("relu")(x)
    return layers.MaxPooling2D(2)(x) if pool else x


def build():
    inp = keras.Input((96, 96, 3))
    x = layers.Rescaling(1 / 255.0)(inp)
    x = layers.RandomFlip("horizontal_and_vertical")(x)
    x = layers.RandomRotation(0.15, fill_mode="reflect")(x)
    x = layers.RandomZoom(0.15, fill_mode="reflect")(x)
    x = layers.RandomBrightness(0.25, value_range=(0, 1))(x)
    x = layers.RandomContrast(0.25)(x)
    x = block(x, 32, n=1); x = block(x, 64); x = block(x, 128)
    x = layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Activation("relu", name="last_conv")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(38, activation="softmax")(x)
    return keras.Model(inp, out, name="scratch_cnn")


model = build()
model.summary(print_fn=lambda s: open(os.path.join(ROOT, "results", "scratch_cnn_summary.txt"), "a").write(s + "\n"))
EPOCHS = 18
lr = keras.optimizers.schedules.CosineDecay(1e-3, EPOCHS * int(np.ceil(tr.sum() / 64)), alpha=0.01)
model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cbs = [keras.callbacks.ModelCheckpoint(os.path.join(ROOT, "models", "scratch_best.weights.h5"), monitor="val_accuracy",
                                     save_best_only=True, save_weights_only=True, verbose=0)]
t = time.time()
h = model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=EPOCHS, batch_size=64, callbacks=cbs, verbose=2)
model.load_weights(os.path.join(ROOT, "models", "scratch_best.weights.h5"))
print("best epoch by validation accuracy:", int(np.argmax(h.history["val_accuracy"])) + 1)
print("train time (min):", round((time.time() - t) / 60, 1))
model.save(os.path.join(ROOT, "models", "scratch_cnn.keras"))
json.dump({k: [float(v) for v in vs] for k, vs in h.history.items()} | {"train_minutes": (time.time() - t) / 60,
          "params": int(model.count_params())}, open(os.path.join(ROOT, "results", "scratch_cnn_history.json"), "w"))
for name, msk in (("val", va), ("test", te)):
    p = model.predict(X[msk], batch_size=128, verbose=0)
    np.save(os.path.join(ROOT, "results", f"scratch_{name}_probs.npy"), p)
    print(name, "accuracy", round(float((p.argmax(1) == y[msk]).mean()), 4))
