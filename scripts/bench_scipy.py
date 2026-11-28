"""Compare an assembled SciPy direct solve with matrix-free CUDA PCG."""

import argparse
from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import taichi as ti

from forcegrow import config
from forcegrow.fem.grid import OFFSET
from forcegrow.fem.hex8 import hex8_k0
from forcegrow.fem.pcg import PCGState
from scripts.bench_solver import SIZES, cantilever_fields, cantilever_solver

_MIB = 1024**2


@dataclass(frozen=True)
class _Sample:
    grid: str
    repeat: int
    cpu_assembly_ms: float
    cpu_solve_ms: float
    cpu_total_ms: float
    gpu_pcg_ms: float
    pcg_iterations: int
    pcg_converged: bool
    pcg_residual: float
    cpu_residual: float
    gpu_scipy_residual: float
    displacement_error: float
    comparable: bool


def _sparse_bytes(matrix: sparse.csc_matrix) -> int:
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def _assemble(rho: np.ndarray, free: np.ndarray) -> tuple[sparse.csc_matrix, int]:
    # Vectorized triplet assembly follows the SciPy reference in test_operator.py.
    node_shape = free.shape[:3]
    cells = np.indices(rho.shape, dtype=np.int32).reshape(3, -1).T
    nodes = cells[:, None, :] + np.asarray(OFFSET, dtype=np.int32)
    node_ids = (nodes[..., 0] * node_shape[1] + nodes[..., 1]) * node_shape[2] + nodes[..., 2]
    dofs = (3 * node_ids[..., None] + np.arange(3, dtype=np.int32)).reshape(-1, 24)
    young = config.EMIN + rho.ravel().astype(np.float64) ** config.PENAL * (config.E0 - config.EMIN)
    entries = young[:, None, None] * hex8_k0()[None, :, :]
    rows = np.broadcast_to(dofs[:, :, None], entries.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], entries.shape).ravel()
    stiffness = sparse.coo_matrix((entries.ravel(), (rows, cols)), shape=(free.size, free.size)).tocsc()
    assembly_lower_bytes = entries.nbytes + rows.nbytes + cols.nbytes + _sparse_bytes(stiffness)
    is_free = free.ravel()
    return stiffness[:, is_free][is_free, :], assembly_lower_bytes


def _direct_solve(
    rho: np.ndarray, free: np.ndarray, rhs: np.ndarray,
) -> tuple[sparse.csc_matrix, np.ndarray, float, float, int, int]:
    start = perf_counter()
    stiffness, assembly_lower_bytes = _assemble(rho, free)
    assembled = perf_counter()
    factor = splu(stiffness, permc_spec="MMD_AT_PLUS_A")
    displacement = factor.solve(rhs)
    finished = perf_counter()
    # A CSC-equivalent estimate from SuperLU's reported factor nonzero count.
    index_bytes = stiffness.indices.itemsize
    factor_bytes = (
        factor.nnz * (stiffness.data.itemsize + index_bytes)
        + 2 * (stiffness.shape[0] + 1) * index_bytes
        + factor.perm_r.nbytes + factor.perm_c.nbytes
    )
    return (stiffness, displacement, 1000 * (assembled - start), 1000 * (finished - assembled),
            assembly_lower_bytes, factor_bytes)


def _cuda_solve(solver: PCGState) -> tuple[float, bool, int]:
    solver.grid.u.fill(0.0)
    ti.sync()
    start = perf_counter()
    converged, iterations = solver.solve()
    ti.sync()
    return 1000 * (perf_counter() - start), converged, iterations


def _benchmark(shape: tuple[int, int, int], repeats: int) -> tuple[list[_Sample], dict]:
    rho, free, load = cantilever_fields(shape)
    rhs = load[free].astype(np.float64)
    load_norm = np.linalg.norm(rhs)
    name = "x".join(map(str, shape))
    solver = cantilever_solver(rho, free, load)
    correction = solver.displacement_correction
    assert correction is not None
    print(f"{name}: warming SciPy and CUDA", flush=True)
    _direct_solve(rho, free, rhs)
    _cuda_solve(solver)

    samples = []
    for repeat in range(1, repeats + 1):
        stiffness, cpu_u, assembly_ms, solve_ms, assembly_bytes, factor_bytes = _direct_solve(rho, free, rhs)
        gpu_ms, converged, iterations = _cuda_solve(solver)
        gpu_u = solver.grid.u.to_numpy().astype(np.float64) + correction.to_numpy()
        cpu_residual = float(np.linalg.norm(stiffness @ cpu_u - rhs) / load_norm)
        gpu_residual = float(np.linalg.norm(stiffness @ gpu_u[free] - rhs) / load_norm)
        error = float(np.linalg.norm(gpu_u[free] - cpu_u) / np.linalg.norm(cpu_u))
        comparable = bool(
            converged and max(cpu_residual, gpu_residual, solver.relative_residual) <= solver.tol
            and np.isfinite([cpu_residual, gpu_residual, error]).all() and np.all(gpu_u[~free] == 0)
        )
        samples.append(_Sample(
            name, repeat, assembly_ms, solve_ms, assembly_ms + solve_ms, gpu_ms, iterations,
            converged, solver.relative_residual, cpu_residual, gpu_residual, error, comparable,
        ))
        print(f"  {repeat}/{repeats}: SciPy {assembly_ms + solve_ms:.1f} ms, CUDA {gpu_ms:.1f} ms, "
              f"{iterations} iterations, CUDA/SciPy-checked residuals "
              f"{solver.relative_residual:.3e}/{gpu_residual:.3e}, comparable={comparable}", flush=True)

    # Solver payload: rho_phys, nine nodal vectors (including correction), k0,
    # and paired f32 coefficients and 24 element forces for the true residual.
    cells, nodes = prod(shape), prod(solver.grid.node_shape)
    gpu_solver_bytes = 4 * (cells + 9 * 3 * nodes + 24**2 + 2 * 24**2 + 2 * 24 * cells)
    row = {
        "grid": name, "elements": cells, "free_dofs": rhs.size, "repeats": repeats,
        "scipy_nnz": stiffness.nnz, "cpu_csc_mib": _sparse_bytes(stiffness) / _MIB,
        "cpu_assembly_lower_mib": assembly_bytes / _MIB,
        "cpu_lu_csc_estimate_mib": factor_bytes / _MIB,
        "gpu_solver_payload_mib": gpu_solver_bytes / _MIB,
    }
    for name in ("cpu_assembly_ms", "cpu_solve_ms", "cpu_total_ms", "gpu_pcg_ms"):
        row[f"median_{name}"] = median(getattr(sample, name) for sample in samples)
    row.update(
        pcg_iterations_min=min(sample.pcg_iterations for sample in samples),
        pcg_iterations_max=max(sample.pcg_iterations for sample in samples),
        pcg_converged_runs=sum(sample.pcg_converged for sample in samples),
        max_pcg_residual=max(sample.pcg_residual for sample in samples),
        max_cpu_residual=max(sample.cpu_residual for sample in samples),
        max_gpu_scipy_residual=max(sample.gpu_scipy_residual for sample in samples),
        max_displacement_error=max(sample.displacement_error for sample in samples),
        comparable_runs=sum(sample.comparable for sample in samples),
    )
    comparable = [sample for sample in samples if sample.comparable]
    row["cpu_over_gpu_at_tol"] = (
        median(sample.cpu_total_ms for sample in comparable) / median(sample.gpu_pcg_ms for sample in comparable)
        if comparable else None
    )
    return samples, row


def _write_csv(path: Path, records: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _plot(rows: Sequence[dict], path: Path) -> None:
    plt.switch_backend("Agg")
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, (time_axis, memory_axis) = plt.subplots(1, 2, figsize=(11.6, 4.9), layout="constrained")
    fig.suptitle("悬臂梁有限元求解 · SciPy CPU 与 CUDA PCG", fontsize=16)
    x = np.arange(len(rows))
    labels = [row["grid"].replace("x", "×") for row in rows]
    series = (
        ("median_cpu_total_ms", "CPU 装配与直接求解", "#b8582c"),
        ("median_gpu_pcg_ms", "GPU 完整 PCG", "#166f7e"),
    )
    for offset, (key, label, color) in zip((-0.17, 0.17), series, strict=True):
        bars = time_axis.bar(x + offset, [row[key] for row in rows], 0.32, label=label, color=color)
        time_axis.bar_label(bars, labels=[f"{row[key]:.0f}" for row in rows], padding=3, fontsize=8)
        if key == "median_gpu_pcg_ms":
            for bar, row in zip(bars, rows, strict=True):
                if row["comparable_runs"] < row["repeats"]:
                    bar.set_hatch("///")
                    bar.set_edgecolor("white")
    time_axis.set(title="预热后耗时中位数", ylabel="耗时（ms，对数刻度）", yscale="log")
    time_axis.margins(y=0.20)
    if any(row["comparable_runs"] < row["repeats"] for row in rows):
        time_axis.set_xlabel("斜线表示含未通过共同残差校验的运行")

    memory_series = (
        ("cpu_csc_mib", "CPU 约束后 CSC", "#b8582c", "o"),
        ("cpu_assembly_lower_mib", "CPU 装配峰值下界", "#9b6e22", "s"),
        ("cpu_lu_csc_estimate_mib", "CPU LU 因子 CSC 估算", "#704e84", "^"),
        ("gpu_solver_payload_mib", "GPU 求解字段估算", "#166f7e", "D"),
    )
    for key, label, color, marker in memory_series:
        memory_axis.plot(x, [row[key] for row in rows], color=color, label=label, marker=marker)
    memory_axis.set(title="存储与装配开销", ylabel="大小（MiB，对数刻度）", yscale="log")
    for axis in (time_axis, memory_axis):
        axis.set_xticks(x, labels)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main() -> None:
    """Benchmark three grids and save per-run data, summary CSV and a plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/bench_scipy"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--small-only", action="store_true", help="Check the smallest grid first.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")
    config.init()
    samples, rows = [], []
    for shape in SIZES[:1] if args.small_only else SIZES:
        runs, row = _benchmark(shape, args.repeats)
        samples.extend(asdict(run) for run in runs)
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "bench_scipy_runs.csv", samples)
    _write_csv(args.out / "bench_scipy.csv", rows)
    _plot(rows, args.out / "bench_scipy.png")
    if any(row["comparable_runs"] != row["repeats"] for row in rows):
        raise SystemExit("One or more runs failed the shared residual check. See the saved CSVs.")


if __name__ == "__main__":
    main()
