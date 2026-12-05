# Matched EfficientNetV2S benchmark results

The panel contains 45 completed, 100-epoch runs: CIFAR-100, DermaMNIST-64 and OrganSMNIST-64, each with five matched seeds for TriMERA, GELU and ReMU. The clean CIFAR-100 test set is included. The CIFAR-100-C corruption pilot is not included. ImageNet-100 results are not part of this completed panel.

The primary metric is macro-F1 on the test split after the final epoch. `summary.csv` reports mean and sample standard deviation over the five seeds; individual values and source hashes are in `index.json`. `protocol.json` describes the shared scientific settings. Every run contains final metrics, 100-epoch history, per-class test metrics, and a compact prediction archive.

For each run, `predictions.npz` contains integer arrays `y_true` and `y_pred` in the original order. `y_pred` is the argmax of the original probability array; original probabilities and logits are omitted to reduce size. All 45 macro-F1 values were independently recomputed from these arrays and matched the archived values. Probability-dependent metrics in `metrics.json` are reported as recorded and cannot be reconstructed from this compact prediction file.

Source artifact SHA-256 values and the SHA-256 values of the published files are in `index.json`. Histories and metrics were filtered to remove fields unrelated to this panel; the original protocol's operational scope and host details were omitted. The archived original and published hashes differ when a file was transformed. Model weights and checkpoints are not included.

The panel used FP32 with TF32 enabled and retains SiLU inside squeeze-excitation blocks. Interrupted runs can resume at an epoch boundary, but persistent data-loader worker random states and prefetch are not serialized; bitwise-identical continuation is not claimed. These settings differ from earlier reference experiments and should not be pooled without checking protocol compatibility.
