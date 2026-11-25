# ForceGrow 实现进度

任务编号和验收标准见 [项目实现规划](../ForceGrow_项目实现规划.md)。

## T0.1 建立仓库与虚拟环境 ✅ 2026-11-25

- 内容：在 `D:\计图\ForceGrow` 初始化 Git 仓库，创建 Python 虚拟环境，安装并固定六项直接依赖的版本，复制 `AGENTS.md`，建立忽略规则、进度记录和第三方依赖清单。
- 验收：Windows 上用虚拟环境的 Python 3.12.4 执行 `import taichi` 成功。Taichi 版本为 1.7.4（LLVM 15.0.1）。`pip check` 报告无依赖冲突。`git check-ignore` 确认虚拟环境、结果目录、缓存及 `.npz`、`.obj`、`.stl` 文件均被忽略。
- 性能：本任务未设性能指标。
- 问题/备注：无阻塞。CUDA 和 CPU 后端初始化属于 T0.2。

## T0.2 统一 Taichi 初始化 ✅ 2026-11-25

- 内容：实现 `forcegrow.config.init(arch, real)`，默认 CUDA 单精度，支持 CPU 单精度和双精度。导出实际使用的 `real` 类型及 `E0 = 1.0`、`NU = 0.3`、`EMIN = 1e-6`、`PENAL = 3`。导入模块时不初始化 Taichi。
- 验收：Taichi 1.7.4 实测默认初始化为 `Arch.cuda`，标量场类型为 f32，写入 `1 + 2^-30` 后读回 `1.0`。CPU 初始化为 `Arch.x64`，f64 标量场同值读回 `1.0000000009313226`。CPU 切回 f32 后，导出的类型也更新为 f32。
- 性能：本任务未设性能指标。
- 问题/备注：无阻塞。CUDA 初始化禁用后端回退。

## T0.3 最小 GGUI 演示 ✅ 2026-11-25

- 内容：实现 `scripts/ggui_demo.py`。窗口显示 12 个三角面的立方体和 12 个粒子，左右方向键可绕立方体旋转相机。[截图（960×640）](figures/ggui_demo.png)
- 验收：Windows 上的 Taichi 1.7.4 使用 CUDA 计算并通过 GGUI 渲染。实测 `scene.mesh` 的 `vertex_count`（无索引网格）和 `index_count`（有索引网格）均可用。两种方式分别将计数从 36 降到 12，画面各变化 8042 个像素。使用同一相机轨道函数从 35° 转到 60°，画面变化 15155 个像素。
- 性能：本任务未设 FPS 指标。
- 问题/备注：本机 Taichi 1.7.4 的 GGUI 通过中文路径打开着色器时失败。通过临时盘符从纯 ASCII 路径启动可正常绘制，关闭演示后可解除映射。

本机启动方式（选用空闲盘符 `R:`）：

```powershell
if (Test-Path 'R:\') { throw '请选择未占用的盘符。' }
subst R: 'D:\计图\ForceGrow'
if ($LASTEXITCODE -ne 0) { throw '盘符映射失败。' }
Push-Location 'R:\'
try {
    .\.venv\Scripts\python.exe -m scripts.ggui_demo
} finally {
    Pop-Location
    subst R: /D
}
```

只保存一帧时，在启动命令后加 `--screenshot docs/figures/ggui_demo.png`。

## T1.1 八节点六面体单元刚度 ✅ 2026-11-25

- 内容：在 `fem/hex8.py` 用 NumPy float64 实现 `iso_D`、`hex8_B` 和 `hex8_k0`，按约定的节点编号和 Voigt 顺序计算应变，以 2×2×2 高斯积分得到 24×24 单元刚度矩阵。
- 验收：`python -m pytest -q tests/test_hex8.py`，3 项通过。最大对称误差为 `1.388e-17`。恰有 6 个近零特征值，其中最大绝对值为 `1.791e-16`，另有 18 个正特征值。六个刚体模态的最大 `‖K u‖` 为 `9.612e-17`，低于 `1e-12`。非单位网格的仿射位移应变最大误差为 `8.882e-16`。
- 性能：本任务未设性能指标。
- 问题/备注：Taichi 1.7.4 导入时出现一条 Python locale 弃用警告。测试使用 NumPy，无运行时初始化。

## T1.2 网格和场分配 ✅ 2026-11-25

- 内容：实现 `Grid`，按约定分配单元场和节点场，上传标准刚度矩阵，提供扁平下标和局部节点偏移表。初始自由度均为自由。
- 验收：CUDA f32 上创建 96×32×16 网格通过。验证全部场的形状和精度、末端节点和单元索引、8 个局部节点的顺序以及 `k0` 的上传结果。
- 性能：字段数据合计 6,405,984 B（6.109 MiB）。同一验收进程用 `nvidia-smi` 测得 GPU 已用显存从 0 MiB 增至 159 MiB，后者包含 CUDA 上下文和 Taichi 运行时开销。
- 问题/备注：无阻塞。

## T1.3 无矩阵算子与对角预条件 ✅ 2026-11-25

- 内容：逐单元汇集位移并在 Taichi 中原子累加，实现 `matvec`、`build_diag` 和 `element_energy`。有限元使用物理密度 `rho_phys`。
- 验收：10×5×4 网格与独立组装的 SciPy 刚度对照，2 项通过。CPU f64 的 `Kx`、对角线、单元能量相对误差分别为 `2.711e-16`、`5.673e-17`、`5.965e-16`。CUDA f32 分别为 `8.542e-8`、`3.331e-8`、`8.912e-8`。
- 性能：96×32×16、CUDA f32、预热后每批 20 次取 3 批的中位数。单次 `matvec` 为 0.106 ms、`build_diag` 为 0.104 ms、`element_energy` 为 0.061 ms，含调度并在批次末同步。
- 问题/备注：首次编译时 Taichi 在内联函数中把 Grid 对象当成标量。改为显式传入模板字段后通过。

## T1.4 可续算 Jacobi-PCG ✅ 2026-11-25

- 内容：实现 `PCGState.start/iterate/solve`，支持位移热启动和分批续算。保留 f32 CUDA 场，点积用 f64 累加。达到收敛检查点后重算 `f-Ku` 验证收敛。
- 验收：`test_pcg` 2 项通过。CPU f64、`tol=1e-10`，分批续算共 110 步，位移相对 SciPy 直接法误差为 `1.498e-14`（阈值 `1e-6`），独立重算相对残差 `5.360e-13`。验证固定自由度、零荷载、已收敛热启动和迭代上限。
- 性能：CUDA f32 的 16×4×4 悬臂梁，预热后从零位移求解一次耗时 83.731 ms，140 步，相对残差 `9.311e-5`。
- 问题/备注：Taichi 导入时有一条 locale 弃用警告，求解通过。
