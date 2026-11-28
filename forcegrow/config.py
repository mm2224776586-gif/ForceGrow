"""Taichi runtime configuration and default material parameters."""

import os
from pathlib import Path
import shutil
import sys
from typing import Final, Literal

import taichi as ti
from taichi._lib import utils as _ti_utils

E0: Final = 1.0
NU: Final = 0.3
EMIN: Final = 1e-6
PENAL: Final = 3

real = ti.f32
_ascii_patched = False


def _ensure_ascii_taichi_assets() -> None:
    """Mirror Taichi's SPIR-V shaders to an ASCII path when installed under non-ASCII folders."""
    global _ascii_patched
    if _ascii_patched or sys.platform != "win32":
        return
    pkg = Path(ti.__file__).parent
    if str(pkg).isascii():
        _ascii_patched = True
        return
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "ForceGrow" / f"taichi_{ti.__version__}"
    try:
        for folder in ("shaders", "assets"):
            src, dst = pkg / folder, base / folder
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)
        _ti_utils.ti_python_core.set_python_package_dir(str(base))
        for mod_name in ("taichi.ui.window", getattr(ti.ui.Window, "__module__", "")):
            window_mod = sys.modules.get(mod_name)
            if window_mod is not None and mod_name != "__main__":
                window_mod.__file__ = str(base / "ui" / "window.py")
        _ascii_patched = True
    except OSError:
        pass


_ensure_ascii_taichi_assets()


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

    _ensure_ascii_taichi_assets()
    backend = backends[arch]
    dtype = precisions[real]
    # Preserve the operation order used by the compensated displacement sum.
    ti.init(arch=backend, default_fp=dtype, enable_fallback=False, fast_math=False)
    if ti.cfg.arch != backend:
        raise RuntimeError(f"Taichi initialized {ti.cfg.arch} instead of {arch}; check TI_ARCH.")

    # The public keyword shadows the module's floating-point type.
    globals()["real"] = dtype
