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

Marching Cubes 查找表与外部素材引入时补记来源、版本和许可。
