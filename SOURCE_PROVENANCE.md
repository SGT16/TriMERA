# Source provenance

The benchmark engine is a filtered adaptation of the training infrastructure used in the experiments. The original infrastructure descended from the LGTS-CIFAR-v2 major-revision benchmark. Method implementations outside this release are not redistributed here.

The Python files in this package derive from the filtered TriMERA benchmark release. Comment tokens have been removed; the resulting code has a distinct source identity. Its Python abstract syntax trees were checked against the filtered source and found identical. The original result-generating engine and this filtered release do not have the same source hash.

CPU parity checks were previously performed for the filtered release. The package tests exercise activation behavior, metrics, configuration and optimizer grouping. These checks do not constitute an end-to-end GPU reproduction of every reported experiment.
