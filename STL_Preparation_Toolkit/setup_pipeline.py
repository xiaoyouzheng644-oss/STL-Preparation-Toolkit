#!/usr/bin/env python3
"""Install the toolkit into a local environment, independent of the shell directory."""
import argparse
from pathlib import Path
import subprocess
import sys
import venv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, help="Environment location; default: .venv beside this script")
    parser.add_argument("--skip-tests", action="store_true", help="Install and check imports only")
    args = parser.parse_args(argv)
    if not (3, 12) <= sys.version_info[:2] <= (3, 14) or sys.version_info[:3] == (3, 14, 1):
        parser.error("Use Python 3.12–3.14, excluding 3.14.1 (excluded by a pinned dependency).")
    root = Path(__file__).resolve().parent
    destination = args.venv.expanduser().resolve() if args.venv else root / ".venv"
    if destination.exists() and not (destination / "pyvenv.cfg").is_file():
        parser.error("The destination exists and is not a virtual environment; choose an empty location.")
    venv.EnvBuilder(with_pip=True).create(destination)
    python = destination / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    try:
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(root / "requirements-mesh.txt")], cwd=root, check=True)
        subprocess.run([str(python), str(root / "mesh_pipeline.py"), "--doctor"], cwd=root, check=True)
        if not args.skip_tests:
            subprocess.run([str(python), str(root / "verify_install.py")], cwd=root, check=True)
    except subprocess.CalledProcessError as error:
        print("Setup or verification failed. The cavity backend builds from bundled C++ source. "
              "Provide a C++ toolchain (Xcode Command Line Tools on macOS, MSVC Build Tools on Windows, "
              "or a C++ compiler on Linux), and check the error above. No existing mesh is changed.", file=sys.stderr)
        return error.returncode or 1
    print(f"Ready. Use this Python executable: {python}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
