# 十物种航拍切片数据集

数据包按物种拆分，解压到本目录。每张切片有一份原图、一份审核记录 JSON、一张原尺寸目标掩膜和一张有效区掩膜。影像是 1,005 张 PNG 和 96 张 TIFF。目标掩膜以 255 标前景，0 表示该处没有记录目标。有效区以 255 标记可评价像素。漏标仍有可能，尤其应留意覆盖稀疏的斑块。

~~~sh
python tools/download.py dataset --species 狐尾藻
python tools/download.py dataset
~~~

第一行只下载一个物种，第二行下载全部十个物种。已下载且摘要通过的压缩包会复用。也可在 [GitHub Release](https://github.com/ethanalan60-dot/GLF-PA/releases/tag/dataset-v1.0) 手动下载 dataset-01.zip 至 dataset-10.zip。物种与文件名对应关系、切片数、字节数和 SHA-256 见 [assets.json](assets.json)。[manifest.csv](manifest.csv) 的每一行给出切片 ID、物种、地块、四份文件的相对路径和各自的 SHA-256。

按 K16 划分，全库中有 160 张支持图、714 张下游训练图、116 张评价图、111 张排除图。各预算的成员身份以 [逐图划分](../experiments/students/划分/split.json) 为准。多次参加参数比较的评价图属于开发数据。

引用本数据时请注明“GLF-PA 十物种航拍植物斑块数据集，ethanalan60-dot，dataset-v1.0”，并附仓库或版本链接。该自建数据集按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布。AqUavplant 与 UAV-SaSeg 的原始影像另由其作者发布。

## MorphoGLF and PlantPatch-10

The ten-species UAV plant patch segmentation dataset is named **PlantPatch-10**. It contains 1,101 manually reviewed tiles from 33 orthomosaics. [Dataset download and terms](https://github.com/ethanalan60-dot/GLF-PA/releases/tag/dataset-v1.0) · [MorphoGLF code and examples](../MorphoGLF/README.md)
