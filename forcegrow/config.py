"""Taichi runtime configuration and default material parameters."""

from typing import Final, Literal

import taichi as ti

E0: Final = 1.0
NU: Final = 0.3
EMIN: Final = 1e-6
PENAL: Final = 3

real = ti.f32


def init(
    arch: Literal["cuda", "cpu"] = "cuda",
    real: Literal["f32", "f64"] = "f32",
) -> None:
    """Initialize Taichi before creating fields and read `config.real` afterward.

    Use CUDA with single precision for normal runs and CPU with double
    precision for numerical verification. Reinitializing clears Taichi fields.
    """
    backends = {"cuda": ti.cuda, "cpu": ti.cpu}
    precisions = {"f32": ti.f32, "f64": ti.f64}
    if arch not in backends:
        raise ValueError(f"Unsupported backend {arch!r}; expected 'cuda' or 'cpu'.")
    if real not in precisions:
        raise ValueError(f"Unsupported precision {real!r}; expected 'f32' or 'f64'.")
    if real == "f64" and arch != "cpu":
        raise ValueError("Double precision is available only on the CPU backend.")

    backend = backends[arch]
    dtype = precisions[real]
    # Preserve the operation order used by the compensated displacement sum.
    ti.init(arch=backend, default_fp=dtype, enable_fallback=False, fast_math=False)
    if ti.cfg.arch != backend:
        raise RuntimeError(f"Taichi initialized {ti.cfg.arch} instead of {arch}; check TI_ARCH.")

    # The public keyword shadows the module's floating-point type.
    globals()["real"] = dtype
