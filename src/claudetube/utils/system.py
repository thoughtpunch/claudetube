"""
System utilities for finding executables.
"""

import os
import shutil
import sys
from pathlib import Path


def find_tool(name: str) -> str:
    """Find executable, checking venv first.

    Args:
        name: Tool name (e.g., "yt-dlp", "ffmpeg")

    Returns:
        Path to executable
    """
    # Check venv bin directory first (Linux/macOS)
    venv = Path(sys.prefix) / "bin" / name
    if venv.exists():
        return str(venv)

    # On Windows, check Scripts directory (pip installs executables here)
    if os.name == "nt":
        for candidate in (f"{name}.exe", name):
            scripts = Path(sys.prefix) / "Scripts" / candidate
            if scripts.exists():
                return str(scripts)

        # Also check winget package locations for tools like ffmpeg/ffprobe
        winget_base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        if winget_base.is_dir():
            exe = f"{name}.exe"
            for entry in winget_base.iterdir():
                for root, _dirs, files in os.walk(str(entry)):
                    if exe in files:
                        return str(Path(root) / exe)

    # Fall back to system PATH
    return shutil.which(name) or name
