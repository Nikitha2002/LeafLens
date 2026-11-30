#!/bin/bash
# Re-run the training and reporting workflow. Runtime depends on available hardware.
#   pip install tensorflow-cpu pandas scikit-learn pillow matplotlib scipy h5py
set -e
cd "$(dirname "$0")"
# data/raw/file_list.txt (list of the 54,305 repository photos) and data/raw/leafmaps/ come from a partial git clone of
# github.com/spMohanty/PlantVillage-Dataset (see 01_download.py); copies are in the website's data/ folder.
python3 01_download.py && python3 02_clean.py
mkdir -p ../models/pretrained ../results/logs
[ -f ../models/pretrained/resnet50_notop.h5 ] || python3 -c 'import urllib.request; urllib.request.urlretrieve("https://storage.googleapis.com/tensorflow/keras-applications/resnet/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5", "../models/pretrained/resnet50_notop.h5")' 
python3 03_eda.py
python3 04_baseline.py     > ../results/logs/baseline.log 2>&1
python3 06_transfer.py     > ../results/logs/transfer.log 2>&1
python3 05_scratch_cnn.py  > ../results/logs/scratch.log  2>&1
python3 07_arch_figs.py && python3 11_conv_demo.py
python3 08_evaluate.py
python3 09_robustness.py   > ../results/logs/robust.log   2>&1
python3 10_gradcam.py      > ../results/logs/gradcam.log  2>&1
python3 13_conclusion_figs.py
python3 12_build_site.py
