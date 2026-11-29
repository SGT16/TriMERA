# Source provenance

The benchmark engine is a filtered adaptation of the training infrastructure used in the experiments. The original infrastructure descended from the LGTS-CIFAR-v2 major-revision benchmark. Method implementations outside this release are not redistributed here.

The Python files in this package derive from the filtered TriMERA benchmark release, with subsequent changes for PELU support and dataset-manifest diagnostics. Comment tokens have been removed. The original result-generating engine, the earlier filtered release, and the current package have distinct source identities.

The prior CPU comparison between the original engine and the earlier filtered release is recorded in [cpu_source_parity.json](validation/cpu_source_parity.json); [SOURCE_PROVENANCE.json](validation/SOURCE_PROVENANCE.json) identifies the original source hashes. Those prior checks do not cover later changes to this package. The package tests exercise activation behavior, metrics, configuration and optimizer grouping. These checks do not constitute an end-to-end GPU reproduction of every reported experiment. The original source and the parity script require access to the separate evidence package.

PELU is taken from the recorded reference engine. Its implementation and the post-optimizer parameter projection are included to match that experiment; the PELU result rows retain the source run hashes and effective evaluation precision.
