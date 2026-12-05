# TriMERA: Triplet Mean–Energy Preserving Rotational Activation

This repository contains the TriMERA activation, the training and evaluation implementation, and seed-level results for the reported image classification experiments.

## Matched EfficientNetV2S panel

The [matched 45-run panel](experiments/efficientnetv2s_matched_45/results/README.md) reports TriMERA, ReMU, and GELU on CIFAR-100, DermaMNIST-64, and OrganSMNIST-64 with five matched seeds and 100 epochs. It uses an updated protocol, including FP32 training with TF32 and retention of SiLU inside squeeze-excitation blocks, and is separate from the earlier reference experiments described below. The CIFAR-100-C pilot is not included.

The [filtered reproduction implementation](experiments/efficientnetv2s_matched_45/reproduction/README.md) is derived from the original result-generating engine. It has been checked against selected original-engine operations but has not been used to regenerate the recorded 100-epoch runs. Model weights and checkpoints are not included.

## Contents

- `trimera_benchmark/`: activation, model, data, training, and evaluation code.
- `configs/`: experimental protocol, architecture, preprocessing, and recorded environment.
- `results/`: test scores and matched seed-level comparisons.
- `tests/`: checks for the activation and experiment configuration.

The benchmark covers CIFAR-100, DermaMNIST-64, OrganSMNIST-64, and ImageNet-100 with ResNet18, MobileNetV2, and EfficientNetV2S. The seeds are 936137, 529212, 448132, 942529, and 110107. The primary measurements are macro-F1 and accuracy on the test split after 100 epochs. ImageNet-100 uses its upstream validation split as the test split. Training uses the complete training partition, random initialization, AdamW, and a cosine schedule; settings for each dataset and model appear in `results/training_protocol.csv` and `configs/protocol.json`.

The standard reference dataset contains 60 TriMERA runs and 60 runs each for GELU, ReLU, LeakyReLU, ELU, PReLU, PELU, Swish, and Mish. The paired file records the common seeds and effective evaluation precision. Evaluation uses AMP with a full FP32 retry when nonfinite values are encountered; some paired runs therefore have different effective precision. The source cohort and precision are recorded for each result.

## Activation

For each adjacent triplet of channels, exact GELU produces `y`; let `m = mean(y)`, `v = y - m`, `s = sum(v²)`, and `q = gamma * s / (1 + s)`. With `Jv = (v3 - v2, v1 - v3, v2 - v1) / sqrt(3)`, the output is

```text
y - (2*q² / (1 + q²))*v + (2*q / (1 + q²))*Jv
```

Each activation site learns one scalar `rho`, with `gamma = 0.5 * tanh(rho)` and `rho = 0` initially. The scale is fixed at `tau = 1`. Channels left over after forming triplets retain GELU. In exact arithmetic the rotation preserves the mean and energy of each **post-GELU triplet**; this is not a preservation claim about the raw input or the network's gradients.

`configs/protocol.json` records dataset identities, supported choices, and expected counts. Training parameters such as the epoch count, optimizer, and scheduler are fixed in `trimera_benchmark/train.py`; editing the JSON alone does not change those settings.

## Setup

Use the versions in `configs/recorded_environment.json`. Install matching PyTorch and torchvision distributions for the target platform, then:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Datasets and trained weights are not included. Dataset providers' access and license conditions apply. The code verifies recorded dataset identities before training. If a fingerprint differs, supply the corresponding recorded full manifest using `--reference-manifest path/to/dataset_manifest.json` to list differing fields; a mismatch remains a stopping condition. Fingerprints include metadata as well as label and split information.

## Run an experiment

```sh
python -m trimera_benchmark.train --dataset cifar100 --model ResNet18 --activation TriMERA --seed 936137 --dry-run
python -m trimera_benchmark.train --dataset cifar100 --model ResNet18 --activation TriMERA --seed 936137 --data-dir data --output-dir outputs --device cuda --download
```

Choose another supported activation, dataset, model, or seed using the command-line options. The dry run displays the configuration without loading data or starting training.

The benchmark code is a filtered adaptation of the experiment engine. Source attribution and the scope of the reproduction implementation are described in `SOURCE_PROVENANCE.md` and `NOTICE.md`. Recorded results originate from the original experiment runs; identical results across hardware or software environments are not guaranteed.
