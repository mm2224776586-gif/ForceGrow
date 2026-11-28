# ForceGrow 运行与复现

## 环境

Windows PowerShell，Python 3.12，以及支持 CUDA 的 NVIDIA GPU。实时窗口需要可用的 Vulkan 和桌面会话。从私有仓库检出后，以下命令均从仓库根目录执行。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

确认 `python --version` 显示 3.12。当前锁定的 NumPy 和 SciPy 要求 Python 3.12 或更高。本步骤也可用 `py -3.12 -m venv .venv` 指定有效的 Python 3.12 安装。

若 Taichi 通过中文路径读取 GGUI 着色器失败，可从纯 ASCII 路径启动。用以下方式临时映射仓库目录，执行窗口命令后清理映射。

```powershell
if (Test-Path 'R:\') { throw '请选择空闲盘符。' }
subst R: (Get-Location).Path
if ($LASTEXITCODE -ne 0) { throw '盘符映射失败。' }
Push-Location 'R:\'
try {
    .\.venv\Scripts\python.exe -m forcegrow.ui.app
} finally {
    Pop-Location
    subst R: /d
}
```

## 交互演示

右键拖动旋转视角，Z/X 缩放，F 恢复默认视角。默认模式下左键刷支撑，Shift 加左键擦除支撑。勾选 Drag load 后，左键放置或拖动荷载，右侧可调方向和大小。左下角可修改材料预算、滤波半径和最小弹性模量。右下角可切换体素或应力视图、导出 OBJ、保存 PNG。

启动时传入 `--standard-res` 使用旧实验的 48×16×12 网格。默认 64×24×16 主要用于演示，定量结果由以下离线案例生成。

```powershell
.\.venv\Scripts\python.exe -m forcegrow.ui.app
.\.venv\Scripts\python.exe -m scripts.ggui_demo --screenshot results/smoke/ggui.png
.\.venv\Scripts\python.exe -m scripts.camera_demo --verify results/camera_validation
.\.venv\Scripts\python.exe -m scripts.cantilever_demo
```

## 实验

```powershell
.\.venv\Scripts\python.exe -m scripts.run_case cantilever --out results/smoke/cantilever
.\.venv\Scripts\python.exe -m scripts.run_case bridge_a --out results/review_r1/bridge_a
.\.venv\Scripts\python.exe -m scripts.run_case deck_a --out results/review_r2/deck_a
.\.venv\Scripts\python.exe -m scripts.run_case deck_b --out results/review_r2/deck_b
.\.venv\Scripts\python.exe -m scripts.compare_bridge_deck results/review_r1/bridge_a results/review_r2/deck_a results/review_r2/deck_b
.\.venv\Scripts\python.exe -m scripts.replay_compare results/review_r2/deck_a results/review_r2/deck_b
.\.venv\Scripts\python.exe -m scripts.warmstart_exp
.\.venv\Scripts\python.exe -m scripts.run_case shelf_bracket --out results/shelf_bracket
.\.venv\Scripts\python.exe -m scripts.run_case stool --upsample 2 --out results/review_r5
.\.venv\Scripts\python.exe -m scripts.compare_stool_mesh results/review_r5
```

`run_case` 默认每两步保存一次历史，另写出 `log.csv`、`final.npz`、`final.obj` 和 `case.json`。比较脚本使用上述案例目录。报告使用 R2 配对桥梁数据和 R3 补测热启动数据。

### 悬臂梁、性能与消融

运行 Top3d 对照需要可从 PowerShell 启动的 MATLAB。运行三档 CPU/GPU 对照前，可先追加 `--small-only --repeats 1 --out results/bench_scipy_smoke` 核对小网格。光顺对照需要上一步的 `deck_b` 结果。

```powershell
.\.venv\Scripts\python.exe -m cases.cantilever
matlab -batch "addpath('matlab'); run_top3d_cantilever"
.\.venv\Scripts\python.exe -m scripts.compare_top3d
.\.venv\Scripts\python.exe -m scripts.bench_solver
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m scripts.bench_scipy
.\.venv\Scripts\python.exe -m scripts.ablation_filter
.\.venv\Scripts\python.exe -m scripts.ablation_smoothing results/review_r2/deck_b
```

### Cycles 渲染

先生成待渲染的 `final.obj`，将 `$blender` 设为本机 Blender 可执行文件。旧版读取中文路径时可使用上面的 ASCII 盘符方案，Blender 工具目录也可能需要单独映射。

```powershell
$blender = (Get-Command blender).Source
$renderScript = Join-Path (Get-Location).Path 'render/blender_render.py'
& $blender -b --factory-startup --python-exit-code 1 --python $renderScript -- bridge results/review_r2/deck_b/final.obj results/render/bridge.png
& $blender -b --factory-startup --python-exit-code 1 --python $renderScript -- shelf_bracket results/shelf_bracket/final.obj results/render/shelf_bracket.png
& $blender -b --factory-startup --python-exit-code 1 --python $renderScript -- stool results/review_r5/final.obj results/render/stool.png
```

### 回放和录制

给回放追加 `--stress` 可显示当前历史里的应力数据。回放视频导出可使用 PATH 上的 FFmpeg，或在虚拟环境中按需安装 `imageio-ffmpeg` 并传入其可执行文件。

```powershell
.\.venv\Scripts\python.exe -m pip install imageio-ffmpeg
$ffmpeg = .\.venv\Scripts\python.exe -X utf8 -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'
.\.venv\Scripts\python.exe -m scripts.replay_compare results/review_r2/deck_a results/review_r2/deck_b --record results/review_r2/deck_ab_20s.mp4 --ffmpeg $ffmpeg
```

若 PowerShell 处理可执行文件的中文路径时出现乱码，可在前述 ASCII 映射盘符下运行这三条命令。

## 实窗验收脚本

运行下列命令时请保持测试窗口打开。拖荷载、支撑和设置脚本使用原实验的网格和相机。带历史文件参数的回放验收需要先生成上承式两组结果。

```powershell
.\.venv\Scripts\python.exe -m scripts.verify.check_native_cursor
.\.venv\Scripts\python.exe -m scripts.verify.verify_load_drag
.\.venv\Scripts\python.exe -m scripts.verify.verify_support_drag
.\.venv\Scripts\python.exe -m scripts.verify.verify_settings
.\.venv\Scripts\python.exe -m scripts.verify.verify_live_stress
.\.venv\Scripts\python.exe -m scripts.verify.verify_r4_stress
.\.venv\Scripts\python.exe -m scripts.verify.verify_replay_widgets results/review_r2/deck_a results/review_r2/deck_b
```

实验和验收产物默认写到本地 `results/`。版本库中的图和表保留在 `docs/figures/`。

## 异机复现记录

在另一台具备 CUDA 和 Vulkan 的 Windows 电脑上检出对应提交，按环境章节创建虚拟环境并运行全仓测试。随后运行 `ggui_demo --screenshot`、无头悬臂梁和 `forcegrow.ui.app`。核对截图、模型导出和实窗中的荷载拖动，并记录提交、Windows 版本、Python、GPU 型号和驱动、测试结果及遇到的问题。
