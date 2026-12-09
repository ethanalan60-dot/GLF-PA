# GLF-PA · 航拍植物斑块预标注

GLF-PA 从少量人工审核的航拍切片学习一个物种的斑块外观，给新影像生成可继续编辑的二值掩膜。仓库提供十个物种的 **30 个预测头**、基于 X-AnyLabeling 的审核工具、**1,101 张切片**及配套标注，以及学位论文的训练、评价和制图代码。Built with DINOv3.

![狐尾藻航拍原图、K16 预测与人工审核轮廓](examples/preview.jpg)

从左至右为同一张狐尾藻切片的原图、K16 预测、人工审核轮廓。黄色线条表示斑块边界。原尺寸图像、有效区和审核掩膜位于 [examples](examples)。

## 在一张图上运行

从仓库根目录运行以下命令。推理环境使用 Python 3.10，参考版本为 PyTorch 2.5.1、torchvision 0.20.1、timm 1.0.22。GPU 用户先安装与本机驱动匹配的 PyTorch。

~~~sh
pip install -r requirements.txt
python tools/download.py backbone
python app/predict.py examples/001_UAV_20231125_117_117_r002048_c009216_1024x1024.png --valid examples/valid.png --species 狐尾藻 --budget 16 --output outputs/first-tile
~~~

预测头已随源码提供。首次下载的 DINOv3 ViT-L/16 骨干按模型清单校验 SHA-256，之后可以离线推理。每次指定一个物种，预算可选 4、8、16。K 表示训练该预测头时每个物种使用的完整支持图数。每批输出含原尺寸预测、有效区、可编辑的轮廓 JSON 和 batch.json。

### 打开桌面审核工具

桌面环境使用 Python 3.12 和 x-anylabeling-cvhub 4.2.1。下面的 PowerShell 命令假定当前激活的是上一步用过的推理环境。两个环境分别管理 PyQt 和 PyTorch。

~~~powershell
$env:GLF_ENGINE_PYTHON = (Get-Command python).Source
py -3.12 -m venv .desktop
.desktop/Scripts/python -m pip install "x-anylabeling-cvhub[cpu]==4.2.1"
.desktop/Scripts/python app/launch_native.py outputs/first-tile/batch.json
~~~

打开工具栏的“GLF-PA 自动标注”可以添加新图、选物种和预测头。审核窗口支持定位、画笔补擦、撤销和导出。批次中的原图可切换到 X-AnyLabeling 画布编辑多边形。[操作说明](使用说明.txt)

## 数据与实验

| 内容 | 入口 |
| --- | --- |
| 1,101 张真实切片、审核轮廓、目标掩膜及有效区 | [数据说明与下载](dataset/README.md) |
| GLF-PA、DINOv2、DINOv3、U-Net、DeepLabV3 和六种 YOLO 配置 | [实验运行说明](experiments/README.md) |
| 视野与监督消融、五种子配对比较、双参照评价、固定 21 张训练图对照 | [实验目录](experiments) |
| 区域风险排序、模拟修订、跨地点阴性误报 | [审核实验](experiments/review) · [跨地点评价](experiments/transfer) |
| 论文章节及附录的 51 个编号表格 | [表名索引](paper/tables/index.csv) |
| 方法架构图、逐物种图版、审核曲线 | [绘图代码](figures) · [分析底表](paper/analysis_tables) |

十物种等权平均在各物种先汇总有效像素后计算。复核三档预算时，应从同一个对照协议读取三档数值。历史单种子 DINOv3、对齐预测头的五种子 DINOv3、两方均调参的 DINOv3 对应不同问题。每次比较的物种、种子、选参方法和原始计数均列在实验目录中。

## 许可与来源

本项目代码按 [GNU GPL v3](LICENSE) 发布。自建数据的使用和署名见 [数据说明](dataset/README.md)。桌面主画布来自 [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)。DINOv3 骨干及涉及该模型的使用受 [DINOv3 License](models/weights/dinov3_vitl16_lvd1689m/LICENSE.md) 约束。公开外部数据与第三方模型保留各自的许可，来源及版本见 [依赖与致谢](CREDITS.md)。

## MorphoGLF and PlantPatch-10

The ten-species UAV plant patch segmentation dataset is named **PlantPatch-10**. It contains 1,101 manually reviewed tiles from 33 orthomosaics. [Dataset download and terms](https://github.com/ethanalan60-dot/GLF-PA/releases/tag/dataset-v1.0) · [MorphoGLF code and examples](MorphoGLF/README.md)
