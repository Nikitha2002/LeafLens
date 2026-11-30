"""check_pretrained_weights.py - sanity check that the ImageNet weights were mapped correctly: 1-nearest-neighbour accuracy of the
features on 172 leaves, pretrained vs random weights (expected ~0.65 vs ~0.25; chance 0.026)."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import keras
from keras.applications import ResNet50
from keras.applications.resnet import preprocess_input
m, cl = load_manifest()
t=time.time(); X = load_images(m, 160); print("loaded 160px", X.shape, round(time.time()-t,1),"s")
base = ResNet50(weights=None, include_top=False, pooling="avg", input_shape=(160,160,3))
print("layers set:", load_pretrained_resnet50(base, ROOT+"/models/pretrained/resnet50_notop.h5"))
idx = np.arange(len(m))[::40]   # ~170 images across all classes
t=time.time(); F = base.predict(preprocess_input(X[idx].astype("float32")), batch_size=32, verbose=0); dt=time.time()-t
print("feat", F.shape, "sec/img", round(dt/len(idx),3), "-> full set min", round(dt/len(idx)*len(m)/60,1))
# sanity: nearest-neighbour class agreement using cosine similarity (leave-one-out) vs random-weight network
def nn_acc(F, y):
    Fn = F/np.linalg.norm(F,axis=1,keepdims=True); S = Fn@Fn.T; np.fill_diagonal(S,-1); return (y[S.argmax(1)]==y).mean()
y = m.label.values[idx]
print("pretrained 1-NN acc:", round(nn_acc(F,y),3))
rb = ResNet50(weights=None, include_top=False, pooling="avg", input_shape=(160,160,3))
Fr = rb.predict(preprocess_input(X[idx].astype("float32")), batch_size=32, verbose=0)
print("random-init 1-NN acc:", round(nn_acc(Fr,y),3), "chance:", round(1/38,3))
