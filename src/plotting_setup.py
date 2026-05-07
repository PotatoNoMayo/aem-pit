"""Matplotlib setup shared by scripts that save PNG figures."""

import os
from pathlib import Path


def configure_matplotlib_cache():
    """Keep Matplotlib cache files inside the project directory."""
    project_root = Path(__file__).resolve().parents[1]
    mpl_config_dir = project_root / ".matplotlib"
    xdg_cache_dir = project_root / ".cache"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    xdg_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache_dir))


def use_non_gui_backend():
    """Use a non-GUI Matplotlib backend for file generation."""
    configure_matplotlib_cache()
    import matplotlib

    matplotlib.use("Agg")
