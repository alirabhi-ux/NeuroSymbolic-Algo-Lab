import os
import shutil
import subprocess
from pathlib import Path
from setuptools import setup, Extension, find_packages
from setuptools.command.build_ext import build_ext


class GCCAVX2BuildExt(build_ext):
    def build_extensions(self):
        gpp = shutil.which("g++")
        if not gpp:
            raise RuntimeError("g++ compiler not found in PATH! Ensure MinGW/GCC is installed.")

        root = Path(__file__).parent.resolve()
        src = root / "neuro_fastsort" / "csrc" / "neuro_fastsort_api.cpp"
        inc = root / "neuro_fastsort" / "include"
        ext_name = "_neuro_fastsort_core.dll" if os.name == "nt" else "_neuro_fastsort_core.so"

        targets = [root / "neuro_fastsort" / ext_name]
        if self.build_lib:
            build_pkg_dir = Path(self.build_lib).resolve() / "neuro_fastsort"
            build_pkg_dir.mkdir(parents=True, exist_ok=True)
            targets.append(build_pkg_dir / ext_name)

        for out_path in targets:
            cmd = [
                gpp,
                "-std=c++17",
                "-O3",
                "-mavx2",
                "-mfma",
                "-fopenmp",
                "-shared",
                "-fPIC",
                f"-I{inc}",
                str(src),
                "-o",
                str(out_path),
            ]
            if os.name == "nt":
                cmd.remove("-fPIC")
            print(f"[neuro_fastsort build] {' '.join(cmd)}")
            subprocess.run(cmd, check=True)


setup(
    name="neuro_fastsort",
    version="12.0.0",
    packages=find_packages(),
    package_data={"neuro_fastsort": ["include/*.h", "csrc/*.cpp", "*.dll", "*.so"]},
    include_package_data=True,
    ext_modules=[Extension("neuro_fastsort._neuro_fastsort_core", sources=[])],
    cmdclass={"build_ext": GCCAVX2BuildExt},
)
