# LeafLens: Plant Disease Recognition from Leaf Photographs

**Neural Networks and Deep Learning — Final Project**  
University of Colorado Boulder

Team Members:

Nikitha Lalam

Abhinaya Allu

Anneesha Velluri

LeafLens studies whether a neural network can identify a crop and its visible leaf condition from a photograph. It uses the public [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset) and compares a color-feature logistic-regression baseline with a CNN trained from scratch, a frozen ResNet50 feature extractor, and a fine-tuned ResNet50.

## Research question and findings

Can a model trained on controlled leaf photographs identify 38 crop-and-condition categories, and how well do its predictions withstand common image-quality problems? The models achieved 66.7%, 77.9%, 90.1%, and 91.7% accuracy respectively on 1,036 held-out images. The stronger transfer-learning models performed better, while blur and other artificial image degradations reduced accuracy. These results concern controlled PlantVillage images and do not establish performance on independently collected field photographs.

## Website and supporting evidence

The finished project website is [`docs/index.html`](docs/index.html), with Introduction, Data and Preparation, Analysis, Results, and Conclusion sections. Its `assets/`, `data/`, `results/`, and `code/` directories contain figures, dataset manifests, experiment outputs, and the scripts referenced by the discussion.

## Repository contents

- `docs/`: static GitHub Pages website and downloadable supporting artifacts.
- `src/`: source scripts for download, preparation, exploratory analysis, training, evaluation, robustness analysis, visualizations, and site generation.
- `site_src/`: editable HTML section templates for the site generator.
- `requirements.txt`: software dependencies.

## Experiment workflow

The pipeline is organized in `src/run_all.sh`. It retrieves the public dataset files, constructs a class-balanced subset, removes duplicate images, groups photographs by leaf where mapping data are available, and produces training/validation/test partitions. It then trains and evaluates the baseline and neural networks and generates the figures and website. The download script retrieves the published leaf-map CSVs; where the map is unavailable it uses a documented proxy group, which does not guarantee physical-leaf independence.

To run the workflow, install the dependencies in `requirements.txt` and execute `bash src/run_all.sh` from the repository root. The workflow downloads the public dataset and produces the model outputs and visualizations.

## Dataset and attribution

PlantVillage dataset: [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset). See also Mohanty, Hughes & Salathé (2016), *Using Deep Learning for Image-Based Plant Disease Detection*, *Frontiers in Plant Science*, https://doi.org/10.3389/fpls.2016.01419. The website's Introduction provides additional background references.
