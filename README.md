# ForceGrow

ForceGrow 是计算机图形学课程项目，用 GPU 有限元、拓扑优化和三维等值面提取展示结构如何响应设计约束。实时窗口支持刷选支撑、拖动荷载、查看等效应力、截图和导出模型。

## 快速运行

在装有 Python 3.12、支持 CUDA 的 NVIDIA GPU 和 Vulkan 驱动的 Windows 电脑上，从仓库根目录打开 PowerShell。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m forcegrow.ui.app
```

在视窗中用右键拖动相机，左键刷支撑，Shift 加左键擦除。勾选 Drag load 后可拖动荷载。中文路径出现着色器错误时，按用户指南临时映射盘符。

## 实验和成果

- [运行与复现指南](docs/user_guide.md)
- [任务与验收记录](docs/PROGRESS.md)
- [R2 桥梁配对实验](docs/figures/bridge_deck_comparison.png) · [R3 热启动补测](docs/figures/warmstart_r3.png) · [凳子导出对比](docs/figures/stool_upsample_comparison.png)
- [求解器性能](docs/figures/bench_scipy.png) · [滤波消融](docs/figures/ablation_filter.png) · [光顺消融](docs/figures/ablation_smoothing.png)
- [桥梁渲染](docs/figures/render_bridge.png) · [托架渲染](docs/figures/render_shelf_bracket.png) · [凳子渲染](docs/figures/render_stool.png)
- [远端私有仓库](https://github.com/mm2224776586-gif/ForceGrow)
