# Matched EfficientNetV2S panel

This directory contains a filtered reproduction implementation for the matched 100-epoch EfficientNetV2S panel. The source is a derived implementation: its hash is different from the original result-generating training engine, whose recorded SHA-256 is `72acce131453c72981b7cdadff34703dc60a907833acfcdec9e838c2495c298c`. The filtered implementation has not been used to regenerate the published 100-epoch results. Recorded results originate from the original runs.

The comparison uses TriMERA, a single-axis ReMU adaptation, and GELU. Each activation is used at 72 non-SE sites. All 30 squeeze-excitation blocks retain their SiLU and sigmoid operations. The historical command-line label `full_backbone` means the 72 non-SE sites in this panel.

ReMU is adapted from the rotation in `mobius-activations` 0.4.0; its MIT notice is included in `licenses/`. It uses a learnable site-wise scalar initialized to 0.1, a z-axis rotation, and leaves incomplete channel triplets unchanged. This is the configuration evaluated in the panel.

Training uses the complete training partition, 100 epochs, final-epoch test evaluation, balanced cross-entropy for MedMNIST, AdamW with cosine decay, global gradient norm clipping at 1.0 with float64 accumulation, AMP disabled and TF32 enabled. The five seeds and dataset fingerprints are recorded in `configs/protocol.json`. Checkpoint resumption restores model, optimizer, scheduler and recorded random states, but does not serialize persistent data-loader worker state and is therefore not claimed to be bitwise identical.

Install matching PyTorch and torchvision versions for the target machine, then install `requirements.txt`. Datasets and model weights are not included.

```sh
python -m unittest discover -s tests -v
python -m trimera_benchmark.train --dataset dermamnist --model EfficientNetV2S --activation TriMERA --seed 936137 --dry-run
python -m trimera_benchmark.train --dataset dermamnist --model EfficientNetV2S --activation TriMERA --seed 936137 --data-dir data --output-dir outputs --device cuda --download
```

Selected activation values and gradients, initialized model tensors, data transforms, clipping and one CPU training step were checked against the original engine. These targeted tests do not establish numerical identity across software environments or over a full 100-epoch run.
