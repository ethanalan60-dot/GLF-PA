"""Windowed entry point; retain startup errors on computers without a console."""
import ctypes
import os
import sys
import traceback
from pathlib import Path


def main():
    directory = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GLF-PA" / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / f"desktop-{os.getpid()}.log"
    with log.open("w", encoding="utf8", buffering=1) as stream:
        sys.stderr = sys.stdout = stream
        try:
            from launch_native import main as launch
            launch()
        except Exception:
            traceback.print_exc()
            stream.flush()
            ctypes.windll.user32.MessageBoxW(0, f"程序未能启动。错误记录位于\n{log}", "GLF-PA", 0x10)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
