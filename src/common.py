"""common.py - helpers shared by the training / evaluation scripts."""
import os, re
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np, pandas as pd
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW_IMG = os.path.join(ROOT, "data", "raw", "images")
CACHE = os.path.join(ROOT, "data", "cache")
os.makedirs(CACHE, exist_ok=True)
SEED = 42


def load_manifest():
    m = pd.read_csv(os.path.join(ROOT, "data", "clean", "manifest_clean.csv"))
    cl = pd.read_csv(os.path.join(ROOT, "data", "clean", "classes.csv"))
    return m, cl


def load_images(m, size):
    """uint8 array (N,size,size,3) in manifest order; cached on disk as .npy"""
    fn = os.path.join(CACHE, f"imgs_{size}.npy")
    if os.path.exists(fn):
        return np.load(fn)
    arr = np.zeros((len(m), size, size, 3), dtype=np.uint8)
    for i, r in enumerate(m.itertuples()):
        im = Image.open(os.path.join(RAW_IMG, r.class_name, r.file)).convert("RGB")
        arr[i] = np.asarray(im.resize((size, size), Image.BILINEAR))
    np.save(fn, arr)
    return arr


def load_pretrained_resnet50(model, h5_path):
    """Copy the original (Keras-1 era) ImageNet ResNet50 weights into a Keras-3 ResNet50 by LAYER NAME.
    (The file stores layers as res3a_branch2b / bn3a_branch2b, Keras 3 calls them conv3_block1_2_conv / conv3_block1_2_bn.)"""
    import h5py
    f = h5py.File(h5_path, "r")

    def grp(name):
        g = f[name]
        return {k.split("_", 1)[-1].rsplit("_1:0", 1)[0]: np.array(g[k]) for k in g}

    branch = {0: "branch1", 1: "branch2a", 2: "branch2b", 3: "branch2c"}
    n_set = 0
    for layer in model.layers:
        nm = layer.name
        src = None
        if nm == "conv1_conv":
            src = ("conv1", "conv")
        elif nm == "conv1_bn":
            src = ("bn_conv1", "bn")
        else:
            mt = re.match(r"^conv(\d)_block(\d+)_(\d)_(conv|bn)$", nm)
            if mt:
                stage, n, k, kind = mt.groups()
                letter = chr(96 + int(n))
                src = (("res" if kind == "conv" else "bn") + f"{stage}{letter}_{branch[int(k)]}", kind)
        if src is None:
            continue
        w = {k: v for k, v in grp(src[0]).items()}
        if src[1] == "conv":
            kern = [v for k, v in w.items() if k.endswith("W")][0]
            bias = [v for k, v in w.items() if k.endswith("b")][0]
            layer.set_weights([kern, bias])
        else:
            get = lambda suffix: [v for k, v in w.items() if k.endswith(suffix)][0]
            layer.set_weights([get("gamma"), get("beta"), get("running_mean"), get("running_std")])
        n_set += 1
    return n_set
