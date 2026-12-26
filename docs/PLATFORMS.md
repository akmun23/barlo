# Platforms

| Platform | Status | Setup | Play/watch/eval |
|---|---|---|---|
| Linux x86_64 | Supported, tested | `./setup.sh` | `./barlo ...` |
| Linux arm64 | Supported via source build | `./setup.sh` | `./barlo ...` |
| Windows via WSL2 (Ubuntu) | Supported (Linux flow) | `./setup.sh` | `./barlo ...` |
| Windows native | Supported | `.\setup.ps1` or `setup.cmd` | `.\barlo.cmd ...` |
| macOS (Apple Silicon / Intel) | Supported | `./setup.sh` | `./barlo ...` |

## Setup

`setup.sh` / `setup.ps1` / `setup.cmd` call `scripts/bootstrap.py`, which:

1. installs `uv` if missing;
2. clones the pinned upstream AnteZero checkout into `.third_party/antezero`;
3. creates `.venv-azm` with Python 3.12 and installs `torch`, `numpy`, and
   `pyyaml` if missing;
4. installs the `antezero_sim` wheel, preferring a matching prebuilt wheel from
   the `sim-wheels` GitHub release (verified against `SHA256SUMS.txt`) and
   otherwise building from source with Rust + `maturin`;
5. installs `antezero_agent` and `barlo` editable;
6. downloads the default model (`barlo-green`).

Re-running setup is safe; existing environments and checkouts are reused.

## Requirements

- **All:** `git`, network access to GitHub/PyPI/Hugging Face, and `curl` on
  Linux/macOS (PowerShell on Windows) if `uv` is missing.
- **Linux:** Rust and a C compiler only if no prebuilt wheel matches.
- **macOS:** Xcode Command Line Tools and Rust only for a source build.
- **Windows native:** PowerShell; Rust and Visual Studio C++ Build Tools only
  for a source build.
- **CUDA (optional):** install a CUDA PyTorch build in `.venv-azm` for GPU
  evaluation. `barlo` uses CUDA when available, otherwise CPU.

## Notes

- Cache locations: `~/.cache/barlo` (or `$XDG_CACHE_HOME/barlo`) on Linux,
  `~/Library/Caches/barlo` on macOS, `%LOCALAPPDATA%\barlo` on Windows;
  override with `$BARLO_CACHE`.
- `barlo watch` writes `barlo_replay.html` and opens it in your browser.
- For live Balatro play, use Barlo Client (see [`LIVE-GAME.md`](LIVE-GAME.md)).
