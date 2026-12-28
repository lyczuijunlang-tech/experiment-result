# 图1–4结果图片

本目录提供按图1–4编号的PNG、PDF、SVG。图2另保留(a)–(c)三联组合图。曲线沿用已发布实验CSV，本次编号和标识调整不改变曲线数值。图1–3为测量$\omega\mathrm{CRB}$，图4为后验$\omega\mathrm{PCRB}$。

| 图 | 含义 | 数据 |
| --- | --- | --- |
| 图1 | 五种场景的交替优化收敛 | [fig1.csv](../结果/fig1.csv) |
| 图2(a) | 五种方法在 SUMO 时域的对比 | [fig2a.csv](../结果/fig2a.csv) |
| 图2(b) | 五种方法的距离扫描 | [fig2b.csv](../结果/fig2b.csv) |
| 图2(c) | 五种方法的径向闭合速度扫描 | [fig2c.csv](../结果/fig2c.csv) |
| 图3 | k1–k4 的单目标加权测量 CRB | [fig3.csv](../结果/fig3.csv) |
| 图4 | 调度历史反馈开关的加权后验下界$\omega\mathrm{PCRB}$ | [fig4_total_wpcrb.csv](../结果/fig4_total_wpcrb.csv) |

图4纵轴使用$\omega\mathrm{PCRB}$；wPCRB_ON和wPCRB_OFF分别对应开启、关闭调度历史协方差反馈。两组的评价均采用连续跟踪后验，不能将该图解释为单周期测量$\omega\mathrm{CRB}$。

## 五种方法的图例

仓库图 2(a)–(c) 及三联图对应论文图 3。下表将图例与原始 CSV 列名对应，重绘时沿用原始数据及曲线顺序。

| 图例 | CSV 列名 | 分配方法 |
| --- | --- | --- |
| Proposed | TTC-AO | 所提方案 |
| Equal Weight | RU-AO | 等权，优化时将各目标权重设为 1 |
| Worst-Target Priority | MinMax-AO | 最差目标优先，最小化各目标归一化后验 CRB 的最大值 |
| TTC-Proportional | TTC-PD | 按 TTC 风险权重分配 |
| Uniform Dwell | UD | 均匀驻留 |

## IEEE 论文图片排版

2026-12-08 按论文最终插入尺寸重新绘图，沿用本目录文件名及发布 CSV。未重新运行优化，也未修改任何数值、门限、评价指标、数据点或曲线平滑方式。

- 图 1、图 3 对应论文图 2、图 4，保留单栏尺寸 251.06 × 148 pt。其余独立图片保留 3.5 × 2.8 in 画布。
- 图 2 三联图对应论文图 3，宽 514.07 pt、高 137 pt。按正文通栏宽度插入，保留共享图例和纵轴标题，(a)、(b)、(c) 分别居中排在各子图的横轴标题下方。
- 论文图 2–4 的图例、坐标轴标题、刻度及三联图子图编号由 LaTeX 按 IEEEtran 图注的 8 pt 常规字重排版。英文使用 Nimbus Roman，数学符号与数字使用 newtxmath，上下标及指数为 6 pt。未用于论文的独立图片仍使用 9 pt 刻度和图例、10 pt 轴标题。
- 保留既有配色，结合线型和稀疏标记区分曲线；全部数据点仍用于连线，标记间隔不代表数据抽样。
- 提供嵌入字体的矢量 PDF、SVG 和 600 dpi PNG。论文用图的 SVG 以轮廓保存字形，避免浏览器替换字体。论文优先插入 PDF，不要再按原来大画布的缩放比例缩小。
- 图2(c)独立图的图例移到图外，避免遮住曲线；三联图统一绘图区尺寸并检查对齐。

重绘论文用图需安装 LaTeX（含 newtx、amsmath、amssymb、Times 与 Matplotlib 所需的 type1cm、cm-super 等字体包），并确保命令行可调用 latex 和 kpsewhich。仅重新生成图片的命令见[实验说明](../实验/README.md)。排版及源数据一致性记录见[图片格式检查](../结果/figure_format_checks.json)。

[各图门限及选取依据](../实验报告.md) · [新旧曲线逐项对比](../结果/threshold_curve_comparison.csv)
