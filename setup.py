"""Build against the same cmeel libraries used by the Python robot stack."""
import sys
import sysconfig
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


def cmeel_prefix():
    # sys.path includes PEP 517's isolated build environment; sys.prefix does not.
    # Prefer the wheel dependencies to an unrelated system/Homebrew HPP-FCL ABI.
    candidates = [Path(entry) / "cmeel.prefix" for entry in sys.path if entry]
    candidates.append(Path(sysconfig.get_paths()["purelib"]) / "cmeel.prefix")
    for root in candidates:
        if (root / "include/hpp/fcl/distance.h").is_file() and (
            root / "include/eigen3/Eigen/Core"
        ).is_file():
            return root.resolve()
    raise RuntimeError(
        "HPP-FCL and Eigen headers are missing from the build environment. "
        "Run ./scripts/setup_sim.sh, or install hpp-fcl==2.4.4 and "
        "cmeel-eigen==3.4.1 before using --no-build-isolation."
    )


PREFIX = cmeel_prefix()
# Installed wheels find cmeel alongside this top-level extension. The absolute
# path also supports editable installs, where the extension lives in src/.
if sys.platform == "darwin":
    LINK_OPTIONS = {"extra_link_args": [
        "-Wl,-rpath,@loader_path/cmeel.prefix/lib",
        f"-Wl,-rpath,{PREFIX / 'lib'}",
    ]}
else:
    LINK_OPTIONS = {"runtime_library_dirs": ["$ORIGIN/cmeel.prefix/lib", str(PREFIX / "lib")]}

setup(
    ext_modules=[
        Pybind11Extension(
            "_hexfellow_collision_kernel",
            ["src/hexfellow_deploy/robotics/control/collision_kernel.cpp"],
            cxx_std=17,
            include_dirs=[str(PREFIX / "include"), str(PREFIX / "include/eigen3")],
            library_dirs=[str(PREFIX / "lib")],
            libraries=["hpp-fcl"],
            extra_compile_args=["-O3"],
            **LINK_OPTIONS,
        )
    ],
    cmdclass={"build_ext": build_ext},
)
