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
