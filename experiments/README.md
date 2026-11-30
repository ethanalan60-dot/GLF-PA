# 论文实验与复算

在仓库根目录执行。仅使用归档计数复算时安装 pandas、NumPy 和 SciPy 即可。训练、区域敏感性分析与绘图的依赖见本目录 requirements.txt。中文图在 Windows 上使用宋体和 Times New Roman，其他系统可安装相应字体或配置 Matplotlib 的中文字体。

## 从计数复算

~~~sh
python experiments/review/stats.py
python experiments/review/视野与阈值调参/aggregate.py
python experiments/review/引导滤波与分歧融合/aggregate.py
python experiments/review/视野分歧池化/aggregate.py
python experiments/review/双尺度视野/aggregate.py
~~~

第一条命令对十物种、三档 K、五个种子的 150 组逐图计数做配对分析，写出各档的均值差、区间和符号翻转检验。后四个脚本按原先后顺序读取上一轮选择，分别重算原始开发集和剔除空间交叠的子集。held_species 表示只用其余九个物种选参。重复种子衡量同一划分上的训练波动。

## 从影像重新训练

先运行 tools/download.py dataset 和 tools/download.py backbone。原实验按两张 CUDA 卡分片；对于下列带 GPU 位置参数的命令，分别以 0 和 1 运行。保留相同数据顺序、支持图 ID 和固定种子。

| 目的 | 脚本与先后顺序 |
| --- | --- |
| GLF-PA 教师 | teacher/run.py 0、teacher/run.py 1，从真实影像生成冻结特征，训练预测头并输出开发图掩膜。两种配方及逐物种的主配置见 teacher/plan.json。 |
| 主表普通基线 | baselines/compare.py MODEL GPU，MODEL 取 DINOv2、DINOv3、UNet-R34、DeepLabV3-R50。DINOv2 需设置 DINOV2_SOURCE 指向官方源码、DINOV2_WEIGHTS 指向 ViT-L/14 的兼容 safetensors。两个 ResNet 使用 torchvision 对应 ImageNet 权重。 |
| YOLO | 在对应训练环境安装 ultralytics==8.4.203，运行 tools/download.py yolo。使用 yolo/run.py GPU STAGE，STAGE 依次为 1、2。全部完成后运行 yolo/score.py。按物种与预算统计三档实例置信度。 |
| 教师消融 | 教师训练完成后运行 ablation/run.py。四个物种在 K16 比较覆盖比例监督与硬监督，每次保留整图、局部和融合三个原尺寸结果。 |
| 下游学生 | 先按 GPU 顺序执行 students/cache_new.py、students/generate_glf.py，再运行 students/training/paired.py GPU。每个配对共享初始化、训练图、数据顺序和增强，仅改变标签来源。 |
| 两种评分参照 | students/全余图双标注评分/infer_fixed.py 与 score_fixed.py 固定预测并更换评分参照。students/直接评价/direct.py 与 common_remainder.py 计算剩余图及跨预算共同 941 张的指标。students/collect_students.py 汇总学生结果。 |
| 固定 21 张训练图 | 完成学生训练和三档教师预标注后，依次运行 fixed_students/freeze.py、worker.py 0 B、worker.py 1 C、collect.py。使用同一组 12 张评价图。归档 12 次训练和 144 条逐图记录位于 fixed_students/results。 |
| 误差形态控制 | ablation/error_geometry.py 接受切片 ID、审核掩膜、教师掩膜、有效区、输出 NPZ。它在 320×320 监督网格上产生边界分散和连片两组误差，逐图匹配误标和漏标格数。归档结果在 ablation/error_results。 |
| 五种子重训 | 在教师输出就绪后运行 review/train.py GPU。各轮 evaluate.py GPU 生成逐图计数，再运行该轮 aggregate.py。已有计数可直接用于统计。 |

## 审核、制图与跨地点评价

~~~sh
python tools/download.py figures
python experiments/review/risk_analysis.py
python experiments/risk/figures.py
python figures/图件/论文核心图.py
python figures/既有源/影像图版.py
python figures/既有源/结果图.py
python figures/method_diagrams.py
~~~

制图输入包收录原始图像与同坐标掩膜、区域排序队列、折外特征、逐图计数和地面分辨率。risk_analysis.py 用支持图的折外特征拟合回归，在冻结队列上比较七组参数；模拟修订假设选区内的错误像素按给定比例得到改正。boundary.py 还需要 dataset 的审核掩膜以计算边界偏移。审核区域数量是投入代理，论文未测量真实标注员工时。

~~~sh
python tools/download.py transfer
python experiments/transfer/score.py PATH_TO_AQUAVPLANT_ZIP
~~~

transfer/ 包含同一批 118 张跨地点影像的源地直用和目标地 K16 重拟合结果。评分程序校验官方原始 ZIP 的摘要，读取原生多类掩膜，以类别 27 为凤眼莲，逐张核对 TP、FP、FN，再分解 114 张阴性图上的误报。仅四张查询图含目标。压缩包由 AqUavplant 作者发布。[官方数据](https://figshare.com/articles/dataset/27019894)

## 其他复现入口

- 风险选区的四种排序可用 `python experiments/risk/replay_orders.py` 从冻结分数、外观向量和共同探索位置逐区重建。运行 `python experiments/risk/replay_scores.py` 可逐项复算每个队列前缀的指标与首次达标位置。
- 生成三档预标注后，运行 `python experiments/ablation/train_error_geometry.py 狐尾藻` 可在同一 K16 划分训练边界分散、连片误差两类学生。
- `python experiments/transfer/refit.py PATH_TO_AQUAVPLANT_ZIP` 读取预先指定的 16 张目标地支持图，使用冻结 DINOv3 特征重新拟合凤眼莲预测头，再输出 118 张跨地点查询图的预测。若只需核对论文数值，直接运行 score.py 即可。
