# 第三方依赖与素材

依赖通过 `requirements.txt` 安装。下表列出项目直接依赖的来源和许可。发行包内捆绑组件的许可见各包附带的许可证文件。

| 依赖 | 用途 | 来源 | 许可证 |
| --- | --- | --- | --- |
| Taichi | 并行计算与 GGUI | [PyPI](https://pypi.org/project/taichi/1.7.4/) | Apache 2.0 |
| NumPy | 数组运算 | [PyPI](https://pypi.org/project/numpy/2.5.5/) | BSD 3-Clause |
| SciPy | 数值工具与 CPU 参考求解 | [PyPI](https://pypi.org/project/scipy/1.18.1/) | BSD 3-Clause |
| Matplotlib | 图表 | [PyPI](https://pypi.org/project/matplotlib/3.11.2/) | Matplotlib License（基于 PSF） |
| pytest | 测试 | [PyPI](https://pypi.org/project/pytest/9.2.0/) | MIT |
| scikit-image | Marching Cubes 参考结果，仅测试使用 | [PyPI](https://pypi.org/project/scikit-image/0.26.0/) | BSD 3-Clause |

## Top3d

- 作者：Kai Liu、Andrés Tovar。
- 来源：[Top3d 上游提交 b82aae6](https://github.com/kliu99/Top3d/tree/b82aae603d0907ea99fdad169725813b2897e48f)，参考论文 [An efficient 3D topology optimization code written in Matlab](https://doi.org/10.1007/s00158-014-1107-x)。
- 许可：MIT，随仓库保留 [上游许可](../matlab/LICENSE.top3d)。
- 用途：仅作 MATLAB 悬臂梁基准。保留原迭代算法和参数，增加密度与柔度历史输出，并用原有限元系统计算最终密度的柔度。

## Marching Cubes 查找表

- 三角形连接关系遵循 [Paul Bourke 的说明](https://paulbourke.org/geometry/polygonise/)，按 Cory Gene Bloyd 的角点与边编号。
- 直接来源：[PyTorch3D tables.h，提交 f99655c4](https://github.com/facebookresearch/pytorch3d/blob/f99655c4fc6c28bd13d141219581bf3e73df60a4/pytorch3d/csrc/marching_cubes/tables.h)。使用其中明确注明改编自 Bourke 的三角形表，将填充值改为 `-1`，并从有效边生成边位掩码。
- 许可：BSD，保留上游版权和 [许可全文](../forcegrow/geom/LICENSE.marching_cubes)。项目仅引用查找数据，GPU 算法使用 Taichi 实现。

应力配色使用上表 Matplotlib 提供的 viridis 颜色样本，以六次多项式拟合。

## 展示版算法对照

- 三级 V-cycle 采用三线性延拓、转置限制和对称平滑。粗层以平均弹性模量重离散。参考 [Amir 等的 MGCG](https://github.com/odedamir/topopt-mgcg-matlab) 和 [SPGrid Topology Optimization](https://github.com/yuanming-hu/spgrid_topo_opt)。
- 净空约束和密度分区对照 [TopOpt_in_PETSc](https://github.com/topopt/TopOpt_in_PETSc) 和 [PyTopo3D](https://github.com/jihoonkim888/PyTopo3D)。本项目使用 SDF 掩码，并在最终网格上二分标定体积。
- 主应力布种、方向连续性和退化特征值处理对照 [3D-TSV](https://github.com/PSLer/3D-TSV)。本项目采用双向中点积分与截断平方根管径映射。以上项目用于方法参考，新增代码独立实现。

## Blender

- Blender（GNU GPL）作为外部工具执行 Cycles 渲染。本次复验使用便携版 2.79b，软件及附带许可由 Blender 的发行包提供。[Blender 官方发行目录](https://download.blender.org/release/Blender2.79/)。
