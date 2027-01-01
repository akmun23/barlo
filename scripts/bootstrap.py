#!/usr/bin/env python3
"""Cross-platform Barlo setup: simulator backend, barlo CLI and default model.

Run via `./setup.sh` (Linux/macOS/WSL), `./setup.ps1` or `./setup.cmd`
(Windows), or directly with Python 3.12+:

    python scripts/bootstrap.py

What it does:
  1. installs `uv` if missing;
  2. clones the pinned upstream AnteZero checkout into `.third_party/antezero`;
  3. creates `.venv-azm` and installs torch, numpy and PyYAML if missing;
  4. installs the `antezero_sim` wheel from the `sim-wheels` GitHub release if
     one matches this OS/arch, else builds it locally with Rust + maturin;
  5. installs the upstream `antezero_agent` package and `barlo` editable;
  6. downloads the default model (`barlo-green`) with `barlo download --yes`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_URL = "https://github.com/namecallfilter/antezero.git"
UPSTREAM_COMMIT = "4475dadcdebca50653143f1a6d8185f82c69ddc3"
WHEELS_RELEASE_URL = "https://api.github.com/repos/nickzltk/barlo/releases/tags/sim-wheels"
VENV = Path(os.environ.get("BARLO_VENV", ROOT / ".venv-azm"))
UPSTREAM_DIR = Path(os.environ.get("BARLO_UPSTREAM_DIR", ROOT / ".third_party" / "antezero"))
IS_WINDOWS = os.name == "nt"


def cache_dir() -> Path:
    env = os.environ.get("BARLO_CACHE")
    if env:
        return Path(env).expanduser()
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "barlo"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "barlo"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "barlo"


def venv_python() -> Path:
    if IS_WINDOWS:
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def venv_barlo() -> Path:
    if IS_WINDOWS:
        return VENV / "Scripts" / "barlo.exe"
    return VENV / "bin" / "barlo"


def run(cmd: list[str | Path], *, cwd: Path | None = None, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=full_env, check=check)


def run_capture(cmd: list[str | Path], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    cmd = [str(c) for c in cmd]
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.run(cmd, env=full_env, capture_output=True, text=True)


def can_import(py: Path, modules: list[str]) -> bool:
    code = "import " + ", ".join(modules)
    return run_capture([py, "-c", code]).returncode == 0


def _prepend_path(directory: Path) -> None:
    cur = os.environ.get("PATH", "")
    parts = cur.split(os.pathsep) if cur else []
    d = str(directory)
    if d not in parts:
        os.environ["PATH"] = d + os.pathsep + cur if cur else d


def ensure_uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    for cand in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin"):
        exe = cand / ("uv.exe" if IS_WINDOWS else "uv")
        if exe.is_file():
            _prepend_path(cand)
            return str(exe)
    print("uv not found; installing it...", flush=True)
    if IS_WINDOWS:
        run(["powershell", "-NoProfile", "-ExecutionPolicy", "ByPass", "-Command",
             "irm https://astral.sh/uv/install.ps1 | iex"])
    else:
        run(["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    for cand in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin"):
        exe = cand / ("uv.exe" if IS_WINDOWS else "uv")
        if exe.is_file():
            _prepend_path(cand)
            return str(exe)
    found = shutil.which("uv")
    if not found:
        raise SystemExit("uv installation failed; install uv manually from https://docs.astral.sh/uv/")
    return found


def rust_install_hint() -> str:
    if IS_WINDOWS:
        return (
            "Rust is required to build the simulator locally (no prebuilt wheel was available).\n"
            "Install it from https://rustup.rs (rustup-init.exe), which also needs the Visual Studio\n"
            "Build Tools with the 'Desktop development with C++' workload, then rerun setup."
        )
    if sys.platform == "darwin":
        return (
            "Rust is required to build the simulator locally (no prebuilt wheel was available).\n"
            "Install Xcode Command Line Tools (`xcode-select --install`) and Rust from https://rustup.rs, then rerun setup."
        )
    return (
        "Rust is required to build the simulator locally (no prebuilt wheel was available).\n"
        "Install a recent stable Rust toolchain from https://rustup.rs (and a C compiler), then rerun setup."
    )


def ensure_git_checkout() -> None:
    if not shutil.which("git"):
        raise SystemExit("git is required; install git and rerun setup.")
    if not (UPSTREAM_DIR / ".git").is_dir():
        UPSTREAM_DIR.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", UPSTREAM_URL, UPSTREAM_DIR])
    run(["git", "-C", UPSTREAM_DIR, "fetch", "origin", UPSTREAM_COMMIT, "--depth", "1"], check=False)
    res = run(["git", "-C", UPSTREAM_DIR, "checkout", UPSTREAM_COMMIT], check=False)
    if res.returncode != 0:
        raise SystemExit(f"failed to check out upstream commit {UPSTREAM_COMMIT} in {UPSTREAM_DIR}")


def _wheel_matches_platform(name: str) -> bool:
    machine = platform.machine().lower()
    if machine in ("amd64", "x86_64"):
        arch_names = ("x86_64", "amd64")
    elif machine in ("arm64", "aarch64"):
        arch_names = ("arm64", "aarch64")
    else:
        arch_names = (machine,)
    if sys.platform.startswith("linux"):
        return ("manylinux" in name or "linux" in name) and any(a in name for a in arch_names)
    if sys.platform == "darwin":
        return ("macosx" in name or "darwin" in name) and (
            any(a in name for a in arch_names) or "universal2" in name
        )
    if IS_WINDOWS:
        return ("win_amd64" in name and "x86_64" in arch_names) or ("win_arm64" in name and "arm64" in arch_names)
    return False


def _python_tag_compatible(name: str) -> bool:
    # e.g. cp312-cp312-... or cp310-abi3-...; our venv is Python 3.12.
    if "-abi3-" in name:
        for tag in ("cp38", "cp39", "cp310", "cp311", "cp312"):
            if tag in name:
                return True
        return True
    return "cp312" in name


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "barlo-bootstrap"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)
    return dest


def try_prebuilt_wheel(uv: str, py: Path) -> bool:
    if os.environ.get("BARLO_SOURCE_BUILD") == "1":
        return False
    try:
        req = urllib.request.Request(WHEELS_RELEASE_URL, headers={"User-Agent": "barlo-bootstrap"})
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
            release = json.load(resp)
    except Exception:
        return False
    assets = release.get("assets", [])
    candidates = []
    for asset in assets:
        name = asset.get("name", "")
        if not name.endswith(".whl") or "antezero_sim" not in name:
            continue
        if not name.startswith("antezero_sim-"):
            continue
        if _wheel_matches_platform(name) and _python_tag_compatible(name):
            candidates.append(asset)
    if not candidates:
        return False
    # Prefer wheels with the oldest glibc requirement on Linux (e.g.
    # manylinux_2_35 over manylinux_2_38), so the wheel works on more systems.
    def sort_key(asset: dict) -> tuple:
        m = re.search(r"manylinux_(\d+)_(\d+)_", asset.get("name", ""))
        return (tuple(map(int, m.groups())) if m else (0, 0), asset.get("name", ""))

    candidates.sort(key=sort_key)
    wheel_dir = cache_dir() / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    sums_asset = next((a for a in assets if a.get("name") == "SHA256SUMS.txt"), None)
    expected_hashes: dict[str, str] = {}
    if sums_asset:
        sums_file = wheel_dir / "SHA256SUMS.txt"
        try:
            if not sums_file.is_file():
                _download(sums_asset["browser_download_url"], sums_file)
            for line in sums_file.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2:
                    expected_hashes[parts[1].lstrip("*")] = parts[0]
        except Exception as exc:  # noqa: BLE001
            print(f"could not fetch SHA256SUMS.txt ({exc}); continuing without checksum", file=sys.stderr)
    for asset in candidates:
        dest = wheel_dir / asset["name"]
        try:
            if not dest.is_file():
                _download(asset["browser_download_url"], dest)
            expected = expected_hashes.get(dest.name)
            if expected:
                digest = hashlib.sha256(dest.read_bytes()).hexdigest()
                if digest != expected:
                    dest.unlink(missing_ok=True)
                    print(f"checksum mismatch for {dest.name}; skipping", file=sys.stderr)
                    continue
            run([uv, "pip", "install", "--python", py, "--reinstall", "--no-deps", dest], check=True)
            print(f"Installed prebuilt simulator wheel {asset['name']}", flush=True)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"prebuilt wheel {asset['name']} failed ({exc}); trying next", file=sys.stderr)
    print("no prebuilt wheel could be installed; falling back to source build", file=sys.stderr)
    return False


def build_simulator_from_source(uv: str, py: Path) -> None:
    if not (shutil.which("cargo") and shutil.which("rustc")):
        raise SystemExit(rust_install_hint())
    run([uv, "pip", "install", "--python", py, "maturin"])
    build_dir = cache_dir() / "wheels"
    build_dir.mkdir(parents=True, exist_ok=True)
    env = {}
    if not os.environ.get("CARGO_TARGET_DIR"):
        env["CARGO_TARGET_DIR"] = str(cache_dir() / "cargo-target")
    run(
        [py, "-m", "maturin", "build", "--release", "--out", build_dir, "-i", py],
        cwd=UPSTREAM_DIR / "sim" / "py",
        env=env,
    )
    wheels = sorted(build_dir.glob("antezero_sim-*.whl"), key=lambda p: p.stat().st_mtime)
    if not wheels:
        raise SystemExit("maturin did not produce an antezero_sim wheel")
    run([uv, "pip", "install", "--python", py, "--reinstall", "--no-deps", wheels[-1]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-model", action="store_true", help="skip downloading the default model")
    ap.add_argument("--dev", action="store_true", help="install development and qualification test dependencies")
    ap.add_argument("--source-build", action="store_true", help="build the simulator from source (skip prebuilt wheel)")
    args = ap.parse_args()

    uv = ensure_uv()
    ensure_git_checkout()

    py = venv_python()
    if not py.is_file():
        python_version = os.environ.get("BARLO_PYTHON", "3.12")
        run([uv, "venv", "--python", python_version, VENV])

    if not can_import(py, ["torch", "numpy", "yaml"]):
        run([uv, "pip", "install", "--python", py, "torch>=2.9", "numpy>=2.0", "pyyaml"])

    if not can_import(py, ["antezero_sim"]):
        if args.source_build or os.environ.get("BARLO_SOURCE_BUILD") == "1":
            build_simulator_from_source(uv, py)
        elif not try_prebuilt_wheel(uv, py):
            build_simulator_from_source(uv, py)

    if not can_import(py, ["antezero_agent"]):
        run([uv, "pip", "install", "--python", py, "pyyaml"])
        run([uv, "pip", "install", "--python", py, "--no-deps", "-e", UPSTREAM_DIR / "agent"])

    if args.dev:
        run([uv, "pip", "install", "--python", py, "-e", f"{ROOT}[dev]"])
    else:
        run([uv, "pip", "install", "--python", py, "--no-deps", "-e", ROOT])
    run([py, "-c", "import antezero_sim, antezero_agent, barlo; print('Barlo environment ready:', barlo.__version__)"])

    if not args.no_model:
        download = [venv_barlo(), "download", "barlo-green", "--yes"]
        if not venv_barlo().is_file():
            download = [py, "-m", "barlo.cli", "download", "barlo-green", "--yes"]
        run(download)

    print()
    print("Setup complete. Try:")
    if IS_WINDOWS:
        print("  .\\barlo.cmd play")
        print("  .\\barlo.cmd watch")
        print("  .\\barlo.cmd doctor")
    else:
        print("  ./barlo play")
        print("  ./barlo watch")
        print("  ./barlo doctor")


if __name__ == "__main__":
    main()
