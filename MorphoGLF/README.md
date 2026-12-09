# MorphoGLF

MorphoGLF segments plant patches from RGB aerial imagery with a small labelled support set. The tagged release includes the inference and training programs, two fitted models, the ten-species support draws, native-scale result tables, review orders and a georeferenced mapping example.

- [Installation, examples and result verification](06_Code_Release/README.md)
- [Fixed support draws and training configurations](06_Code_Release/protocols/)
- [Numerical inputs and evaluation tables](03_Supplementary/Data/)
- [PlantPatch-10 data and citation information](https://github.com/ethanalan60-dot/GLF-PA/releases/tag/dataset-v1.0)
- [Component licenses and credits](06_Code_Release/THIRD_PARTY_NOTICES.md)

The original MorphoGLF software is distributed under the repository’s [GNU GPL v3 license](../LICENSE). The experiment code uses the separately licensed DINOv3 encoder and AnyUp upsampler. Acquire the DINOv3 weights from the pinned upstream distribution.
