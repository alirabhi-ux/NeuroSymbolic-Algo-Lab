"""neuro_fastsort v10.0 - Z3-Proven 256-bit AVX2 + OpenMP Zero-Copy Engine."""
import os

_RUNTIME_DIR = r"C:\Users\PC\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
if _RUNTIME_DIR and os.path.isdir(_RUNTIME_DIR) and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(_RUNTIME_DIR)

from ._neuro_core import (
    argsort_float32,
    argsort_int32,
    nth_element_int32,
    sort_float32,
    sort_float64,
    sort_int32,
    sort_int64,
)

__version__ = "10.0.0"
__all__ = [
    "sort_int32",
    "sort_float32",
    "sort_int64",
    "sort_float64",
    "argsort_int32",
    "argsort_float32",
    "nth_element_int32",
]
