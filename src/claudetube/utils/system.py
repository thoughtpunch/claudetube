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
    windows = sys.platform == "win32"
    executable = f"{name}.exe" if windows else name
    scripts = Path(sys.prefix) / ("Scripts" if windows else "bin")
    candidate = scripts / executable
    if candidate.is_file():
        return str(candidate)

    found = shutil.which(name)
    if found:
        return found

    local = os.environ.get("LOCALAPPDATA")
    if windows and local:
        winget = Path(local) / "Microsoft" / "WinGet"
        alias = winget / "Links" / executable
        if alias.is_file():
            return str(alias)
        if name in {"ffmpeg", "ffprobe"}:
            for path in sorted(
                (winget / "Packages").glob(f"Gyan.FFmpeg*/*/bin/{executable}")
            ):
                if path.is_file():
                    return str(path)

    return name


def use_system_certificates() -> None:
    """Use the Windows certificate store in the running CLI or MCP application."""
    if sys.platform == "win32":
        import truststore

        truststore.inject_into_ssl()
