# 依赖与致谢

- 冻结视觉骨干为 Meta DINOv3 ViT-L/16 LVD-1689M，timm 转换版本和文件 SHA-256 记录在 models/dinov3_weights_manifest.json。推理下载固定版本。使用者应遵守 Meta 发布的许可。[DINOv3](https://github.com/facebookresearch/dinov3)
- 桌面画布与多边形编辑由 X-AnyLabeling 提供，项目在其主窗口接入批量推理、像素审核和导出。[X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)
- 主对比使用 DINOv2、torchvision、Ultralytics 发布的架构或预训练权重，分别遵循上游许可。[DINOv2](https://github.com/facebookresearch/dinov2) · [torchvision](https://github.com/pytorch/vision) · [Ultralytics](https://github.com/ultralytics/ultralytics)
- 跨地点实验使用 AqUavplant 和 UAV-SaSeg。数据包由原作者维护，发布版提供论文的划分、评价数据和预测结果。[AqUavplant](https://doi.org/10.6084/m9.figshare.27019894) · [UAV-SaSeg](https://doi.org/10.5281/zenodo.18697416)
- 地理位置图使用 Natural Earth 公共领域陆地边界。[Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/)
