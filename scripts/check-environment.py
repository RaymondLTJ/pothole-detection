# Environment check for the local pothole detection app.
"""Run: python scripts/check-environment.py"""

from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _check_command(name: str, args: list[str]) -> str | None:
    exe = shutil.which(name)
    if not exe:
        return None
    try:
        result = subprocess.run(
            [exe, *args], capture_output=True, text=True, timeout=20, check=False
        )
        return (result.stdout or result.stderr).strip().splitlines()[0]
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"error: {exc}"


def _module_version(module: str) -> str | None:
    if importlib.util.find_spec(module) is None:
        return None
    try:
        imported = __import__(module)
        return str(getattr(imported, "__version__", "installed"))
    except Exception as exc:  # pragma: no cover
        return f"import error: {exc}"


def main() -> int:
    problems: list[str] = []
    warnings: list[str] = []

    print("Pothole Detection - environment check")
    print(f"Project root: {ROOT}")
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info[:2] != (3, 11):
        warnings.append(
            f"Python {sys.version_info.major}.{sys.version_info.minor} detected; project target is 3.11."
        )

    for name, args in (("node", ["--version"]), ("npm", ["--version"]), ("git", ["--version"])):
        print(f"{name}: {_check_command(name, args) or 'NOT FOUND'}")
        if not shutil.which(name):
            warnings.append(f"{name} not found on PATH.")

    venv_python = ROOT / "backend" / ".venv" / "Scripts" / "python.exe"
    print(f"Backend venv: {'found' if venv_python.exists() else 'MISSING'}")
    if not venv_python.exists():
        warnings.append("backend/.venv missing. Run: py -3.11 -m venv backend\\.venv")

    modules = [
        "fastapi",
        "uvicorn",
        "pydantic",
        "pydantic_settings",
        "numpy",
        "cv2",
        "PIL",
        "imageio_ffmpeg",
        "ultralytics",
        "torch",
        "pytest",
        "httpx",
    ]
    for module in modules:
        version = _module_version(module)
        print(f"{module}: {version or 'NOT INSTALLED'}")
        if version is None:
            warnings.append(f"Python module '{module}' is not installed in this interpreter.")

    model = ROOT / "models" / "best.pt"
    metadata = ROOT / "models" / "model_metadata.json"
    print(f"models/best.pt: {'found' if model.exists() else 'MISSING (inference unavailable)'}")
    print(f"models/model_metadata.json: {'found' if metadata.exists() else 'not found (optional)'}")
    if not model.exists():
        warnings.append("models/best.pt missing: app will start but inference returns 503.")

    if metadata.exists():
        try:
            json.loads(metadata.read_text(encoding="utf-8"))
            print("model_metadata.json: valid JSON")
        except json.JSONDecodeError as exc:
            problems.append(f"model_metadata.json is invalid JSON: {exc}")

    for relative in ("frontend/node_modules", "uploads", "outputs"):
        exists = (ROOT / relative).exists()
        print(f"{relative}: {'found' if exists else 'MISSING'}")
        if not exists:
            warnings.append(f"{relative} missing.")
    if not (ROOT / "frontend" / "node_modules").exists():
        warnings.append("Frontend dependencies missing. Run: npm --prefix frontend install")

    try:
        import torch  # type: ignore

        print(f"torch CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    except Exception:
        print("torch CUDA check: unavailable")

    print()
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    if problems:
        print("Problems:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("Environment check completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
