#!/usr/bin/env python3
"""Run synthetic regression tests and a tiny end-to-end batch in a temporary folder."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest


def main():
    root = Path(__file__).resolve().parent
    tests = unittest.defaultTestLoader.discover(str(root / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    if not result.wasSuccessful():
        return 1
    with tempfile.TemporaryDirectory(prefix="stl-toolkit verification ") as folder:
        folder = Path(folder)
        subprocess.run([sys.executable, str(root / "examples/make_demo.py"), str(folder / "demo")], cwd=folder, check=True)
        subprocess.run([sys.executable, str(root / "mesh_pipeline.py"), "--config", str(folder / "demo/mesh_pipeline.yaml")], cwd=folder, check=True)
        report = json.loads(next((folder / "demo/processed").glob("run-*/report.json")).read_text(encoding="utf-8"))
        if report["summary"]["passed"] != 3 or report["status"] != "complete":
            raise RuntimeError("Synthetic end-to-end batch did not pass all three meshes")
    print("Installation verified: regression tests and all three synthetic meshes passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
