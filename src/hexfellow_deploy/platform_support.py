"""Small platform decisions that must run before importing MuJoCo."""

from __future__ import annotations

from collections.abc import MutableMapping
import os
import sys


def configure_mujoco_gl(environment: MutableMapping[str, str] | None = None) -> str:
    """Default offscreen rendering to native CGL on macOS and EGL on Linux.

    Explicit supported backends are retained. A copied environment can be passed
    when launching a subprocess, without changing the current process's backend.
    This must run before MuJoCo's first import in the rendering process.
    """
    environment = os.environ if environment is None else environment
    default = "cgl" if sys.platform == "darwin" else "egl" if sys.platform == "linux" else "glfw"
    selected = environment.get("MUJOCO_GL", default).lower().strip()
    if sys.platform == "darwin":
        if selected in {"egl", "osmesa", "glx"}:
            raise ValueError(
                f"MUJOCO_GL={selected} is a Linux rendering backend. On macOS, "
                "unset MUJOCO_GL or set MUJOCO_GL=cgl before starting Hexfellow."
            )
        pyopengl = environment.get("PYOPENGL_PLATFORM", "").lower().strip()
        if pyopengl in {"egl", "osmesa", "glx"}:
            raise ValueError(
                f"PYOPENGL_PLATFORM={pyopengl} is not supported by this macOS "
                "renderer. Unset PYOPENGL_PLATFORM before starting Hexfellow."
            )
    environment.setdefault("MUJOCO_GL", default)
    return selected
