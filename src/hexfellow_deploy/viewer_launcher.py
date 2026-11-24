"""Start the passive viewer with the native macOS UI thread when needed."""
import os
from pathlib import Path
import sys


def require_viewer_environment():
    """A native macOS window does not need X11 or DISPLAY."""
    if sys.platform != 'darwin' and not os.environ.get('DISPLAY'):
        raise RuntimeError('--interactive-ik needs a desktop DISPLAY; run from a desktop terminal')


def prepare_viewer():
    """Re-enter the CLI under MuJoCo's launcher before creating any resources.

    MuJoCo 3.10's passive viewer uses its mjpython UI dispatcher on macOS.
    Workers are still ordinary spawned Python processes; only the foreground
    viewer uses this interpreter's UI dispatcher.
    """
    require_viewer_environment()
    if sys.platform != 'darwin':
        return
    from .platform_support import configure_mujoco_gl
    configure_mujoco_gl()
    import mujoco.viewer
    if getattr(mujoco.viewer, '_MJPYTHON', None) is not None:
        return
    launcher = Path(sys.prefix) / 'bin' / 'mjpython'
    if not launcher.is_file():
        raise RuntimeError('macOS interactive IK needs mjpython. Run ./scripts/setup_sim.sh first.')
    os.execv(str(launcher), [str(launcher), '-m', 'hexfellow_deploy.cli', *sys.argv[1:]])
