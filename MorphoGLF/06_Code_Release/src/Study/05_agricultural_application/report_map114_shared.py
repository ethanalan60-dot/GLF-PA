"""Report only measured complete-raster area and only reference-footprint precision."""
from pathlib import Path
import pandas as pd,json
D=Path(__file__).resolve().parent/'orthomosaic114/unified14_shared'
w=pd.read_csv(D/'whole_scene.csv').set_index('method');r=pd.read_csv(D/'reference_summary.csv').set_index('method');t=pd.read_csv(D/'reference_tiles.csv');old=json.loads((D.parent/'area_summary.json').read_text('utf8'));pix=json.loads((D/'completion.json').read_text('utf8'))['native_pixel_m2']
names={'aligned':'五视图对齐投影','equal14':'14视图等权融合','fine':'九细窗直接预测','fine_direct_anyup':'细窗直接AnyUp','fine_boundary':'仅细窗边界修正','combined':'支持样本加权融合','shared_anchor':'统一粗尺度读出','shared_combined':'统一读出与支持样本加权融合（MLP分支）'}
s=['# 114号刺萼龙葵完整正射影像的14视图预测','','完整正射影像为23,753 × 32,082像素，使用原始坐标参考系EPSG:32650和GeoTIFF仿射变换。逐窗读取原始RGB与透明度，各输出采用完全相同的1024像素输入窗和768像素中心区。只有原片有效像素纳入分母；窗口重叠部分仅归入一个中心区。全部候选及同批对照均使用同一预测头、相同来源的16张支持影像和原生0.5阈值。原始输出保留全部连通斑块。14视图包含整图、4个640像素局部窗和9个384像素细窗。预测图幅与训练支持图幅之间最近空间间隔为3.15 km。','','| 方法 | 整幅预测覆盖面积（m²） | 整幅预测覆盖率（%） | 10张已标注切片IoU（%） | 单片面积MAE（m²） |','|---|---:|---:|---:|---:|']
for k,n in names.items():
 a=w.loc[k];b=r.loc[k];s.append(f'|{n}|{a.predicted_m2:.2f}|{a.cover_pct:.2f}|{b.IoU_pct:.2f}|{b.mean_absolute_tile_error_m2:.3f}|')
m='shared_combined';ref=old['reviewed_footprints']['GLF-PA'];a=w.loc[m];b=r.loc[m];pred=b.pred*pix
s+=['',f'该图幅原有效地表{a.valid_m2:,.2f} m²。10张存在人工参考的切片合计覆盖{ref["valid_m2"]:.2f} m²，其中人工判定目标植物面积{ref["reference_m2"]:.2f} m²，统一读出融合预测{pred:.2f} m²。其余区域提供模型预测分布；当前没有可独立核对整幅预测总量的完整人工底图。','',f'新算法相对同14视图等权融合，10张切片IoU相差{b.IoU_pct-r.loc["equal14","IoU_pct"]:+.2f}个百分点，单片绝对面积误差相差{b.mean_absolute_tile_error_m2-r.loc["equal14","mean_absolute_tile_error_m2"]:+.3f} m²。逐图预测和覆盖率保留在reference_tiles.csv。输出GeoTIFF均与原幅对齐；像素编码为0（背景）、1（植被）、255（无效区）。','']
(D/'整幅14视图结果.md').write_text('\n'.join(s),'utf8')
