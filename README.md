# ForceGrow 力生 — 三维结构拓扑生长实时交互演示系统

ForceGrow 是计算机图形学课程项目，基于自研 Taichi GPU 无矩阵有限元（Matrix-Free Hex8 FEM + GMG/Jacobi-PCG）、SIMP 拓扑优化与三维等值面光顺管线，实时展示材料如何沿传力路径“生长”出承重骨架并响应空间净空约束与动态外力变化。

## 一键启动可视化演示台

在装有 Python 3.12、支持 CUDA 的 NVIDIA GPU 和 Vulkan 驱动的 Windows 电脑上，双击仓库根目录下的 **`启动演示系统.bat`**，或在 PowerShell 中直接运行（已内置中文路径着色器自动缓存修复，**无需手动映射盘符**）：

```powershell
.\.venv\Scripts\python.exe -m forcegrow.ui.app
```

### 演示台核心功能速览
- **⚡ 实时拓扑生长工作台（Tab 1）**：
  - **5 大预设案例即点即换**：跨河通航拱桥（主推）、限高上承式拱桥、无航道自由桥、三维悬臂梁标准算例、墙面书架托架。
  - **直观三维交互与辅助线框**：三维橙色线框标示**通航禁空区**，支持表面三维光圈悬停预演、**左键直接拖动外力位置**（或顶栏一键切换均布 / 左偏载 / 右偏载 / 跨中集中力）、**涂抹/擦除固定支座**。
  - **多模式科学可视化**：实时 Taubin 光顺曲面、带真实校准色标尺的三线性插值 **Von Mises 等效应力云图**（支持 Turbo / Viridis / Inferno 色标）、离散体素视图，以及右侧**实时柔度收敛折线图**。
- **📊 双方案演进对比回放室（Tab 2）**：
  - 自动发现本地离线实验结果（如上承式无航道 vs 标准航道、自由上拱 vs 限高上承等），支持一键并排同步播放演进动画、逐帧步进与叠加应力云图对比。

> 若需运行旧版极简英文调试窗口以供脚本基准测试，可附加 `--legacy-gui` 或 `--standard-res` 参数。

## 实验与视觉成果

- **操作新版 Studio**：双击 `启动演示系统.bat`，选择主推拱桥和「拉压主应力脉络」。编辑工况后，柔度卡显示相对编辑前的变化。[实窗画面](docs/figures/studio_principal_stress.png) · [拱桥与双曲塔海报](docs/figures/creative_showstoppers.png)
- **四合一精渲作品集海报**：[showcase_gallery.png](docs/figures/showcase_gallery.png)
- **双材质蒙特卡洛光追渲染单图**：[跨河系杆拱桥](docs/figures/render_bridge.png) · [分形树状建筑雨棚](docs/figures/render_canopy.png) · [多肋镂空书架托架](docs/figures/render_shelf_bracket.png) · [胡桃木仿生方凳](docs/figures/render_stool.png)
- **交互演示台实窗截图**：[光顺曲面工作台](docs/figures/studio_live_overview.png) · [等效应力云图](docs/figures/studio_stress_overview.png) · [偏载重构曲线](docs/figures/studio_asymmetric_overview.png) · [双方案演进对比](docs/figures/studio_replay_stress.png)
- [运行与复现指南](docs/user_guide.md) · [任务与验收记录](docs/PROGRESS.md)
- [R2 桥梁配对实验](docs/figures/bridge_deck_comparison.png) · [R3 热启动补测](docs/figures/warmstart_r3.png) · [凳子导出对比](docs/figures/stool_upsample_comparison.png)
- [求解器性能](docs/figures/bench_scipy.png) · [滤波消融](docs/figures/ablation_filter.png) · [光顺消融](docs/figures/ablation_smoothing.png)
- [远端私有仓库](https://github.com/mm2224776586-gif/ForceGrow)
