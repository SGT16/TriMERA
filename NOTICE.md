# Attribution and license status

The TriMERA activation and study-specific benchmark adaptations are extracted from the authors' research workspace. The evaluated engine descended from the authors' **LGTS-CIFAR-v2 major-revision benchmark**. Its name is retained here and in source-hash labels solely to identify the common training infrastructure; its method implementations are not redistributed in this package.

The release depends on PyTorch, torchvision, NumPy, scikit-learn, Pillow, MedMNIST, Hugging Face Datasets and Hugging Face Hub. Backbone implementations are imported from torchvision rather than vendored. Each dependency and dataset retains its own copyright, license, and access conditions. Images and pretrained weights are not bundled. The reported experiments use random initialization.

No new license or author identity has been assigned by this packaging process. There is no grant of additional reuse rights in this notice. Repository owners should supply their confirmed authorship, paper citation, and chosen distribution license before presenting the package as an openly licensed release.

The PELU implementation follows Trottier, Giguère, and Chaib-draa, “Parametric Exponential Linear Unit for Deep Convolutional Neural Networks,” ICMLA 2017, DOI: 10.1109/ICMLA.2017.00038. The benchmark uses the shared optimizer and training protocol rather than reproducing that paper's complete training procedure.
