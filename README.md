# TriMERA: Triplet Mean–Energy Preserving Rotational Activation

This repository contains the TriMERA activation, the training and evaluation implementation, and seed-level results for the reported image classification experiments.

## Contents

- `trimera_benchmark/`: activation, model, data, training, and evaluation code.
- `configs/`: experimental protocol, architecture, preprocessing, and recorded environment.
- `results/`: test scores and matched seed-level comparisons.
- `tests/`: checks for the activation and experiment configuration.

The benchmark covers CIFAR-100, DermaMNIST-64, OrganSMNIST-64, and ImageNet-100 with ResNet18, MobileNetV2, and EfficientNetV2S. The seeds are 936137, 529212, 448132, 942529, and 110107. The primary measurements are macro-F1 and accuracy on the test split after 100 epochs. ImageNet-100 uses its upstream validation split as the test split. Training uses the complete training partition, random initialization, AdamW, and a cosine schedule; settings for each dataset and model appear in `results/training_protocol.csv` and `configs/protocol.json`.

The standard reference dataset contains 60 TriMERA runs and 60 runs each for GELU, ReLU, LeakyReLU, ELU, PReLU, Swish, and Mish. The paired file records the common seeds and effective evaluation precision. Evaluation uses AMP with a full FP32 retry when nonfinite values are encountered; some paired runs therefore have different effective precision. The source cohort and precision are recorded for each result.

## Setup

Use the versions in `configs/recorded_environment.json`. Install matching PyTorch and torchvision distributions for the target platform, then:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Datasets and trained weights are not included. Dataset providers' access and license conditions apply. The code verifies recorded dataset identities before training.

## Run an experiment

```sh
python -m trimera_benchmark.train --dataset cifar100 --model ResNet18 --activation TriMERA --seed 936137 --dry-run
python -m trimera_benchmark.train --dataset cifar100 --model ResNet18 --activation TriMERA --seed 936137 --data-dir data --output-dir outputs --device cuda --download
```

Choose another supported activation, dataset, model, or seed using the command-line options. The dry run displays the configuration without loading data or starting training.

The benchmark code is a filtered adaptation of the experiment engine. Source attribution and the scope of the reproduction implementation are described in `SOURCE_PROVENANCE.md` and `NOTICE.md`. Recorded results originate from the original experiment runs; identical results across hardware or software environments are not guaranteed.
