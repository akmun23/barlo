# Platforms

| Platform | Status | Setup | Play/watch/eval |
|---|---|---|---|
| Linux x86_64 | Supported, tested | `./setup.sh` | `./barlo ...` |
| Linux arm64 | Supported via source build | `./setup.sh` | `./barlo ...` |
| Windows via WSL2 (Ubuntu) | Supported (Linux flow) | `./setup.sh` | `./barlo ...` |
| Windows native (PowerShell/cmd) | Supported | `.\setup.ps1` or `setup.cmd` | `.\barlo.cmd ...` |
| macOS (Apple Silicon / Intel) | Supported | `./setup.sh` | `./barlo ...` |

## How setup works

`setup.sh` / `setup.ps1` / `setup.cmd` all call `scripts/bootstrap.py`:

1. installs `uv` if missing (`curl` installer on Unix, PowerShell installer on Windows);
2. clones the pinned upstream AnteZero checkout into `.third_party/antezero`;
3. creates `.venv-azm` with Python 3.12 and installs `torch`, `numpy`, `pyyaml`
   if missing;
4. installs the `antezero_sim` simulator wheel:
   - first tries the matching prebuilt wheel from the `sim-wheels` GitHub
     release (Linux x86_64, macOS arm64/x86_64, Windows x86_64), verified
     against `SHA256SUMS.txt` when present;
   - otherwise builds it locally with Rust + `maturin` (requires a recent
     stable Rust toolchain and C compiler / platform linker);
5. installs `antezero_agent` and `barlo` (editable);
6. downloads the default model (`barlo-green`) with `barlo download --yes`.

Re-running setup is safe: existing venv/packages/checkout are reused.

## Requirements

- **All:** `git` (and network access to GitHub, PyPI, Hugging Face).
- **Linux:** a C compiler (`gcc`/`clang`) and Rust (`rustup.rs`) only if no
  prebuilt wheel matches (e.g. older glibc or arm64).
- **macOS:** Xcode Command Line Tools (`xcode-select --install`) and Rust only
  if building from source. Apple Silicon and Intel are both supported; `torch`
  installs the matching wheel. `--device auto` uses CPU on macOS (MPS is not
  used by default; pass `--device mps` if you want to experiment).
- **Windows native:** PowerShell (built in) and, only for a source build,
  Rust (`rustup.rs`) plus Visual Studio Build Tools with the C++ workload.
  `setup.cmd` wraps PowerShell with `-ExecutionPolicy Bypass`, so no execution
  policy changes are needed.
- **Windows WSL:** follow the Linux steps inside WSL; GPU works if the NVIDIA
  WSL driver is installed, otherwise CPU works.
- **CUDA GPU (optional):** install the CUDA build of PyTorch in `.venv-azm` if
  you want GPU evaluation; `barlo` picks CUDA when available, else CPU.

## Platform notes

- **Line endings:** `.gitattributes` forces LF for scripts/Python and CRLF for
  `.cmd`/`.ps1` so bash scripts work under WSL/macOS and Windows wrappers work
  in PowerShell/cmd.
- **Cache locations:** Linux `~/.cache/barlo` (or `$XDG_CACHE_HOME/barlo`),
  macOS `~/Library/Caches/barlo`, Windows `%LOCALAPPDATA%\barlo`; override with
  `$BARLO_CACHE`.
- **Terminal encoding:** on Windows the CLI switches stdout/stderr to UTF-8 so
  the card symbols (`♠♥♣♦`) render/save correctly.
- **Browser replay:** `barlo watch` writes `barlo_replay.html` and opens it via
  the platform browser (`webbrowser.open` on a `file://` URI).
- **Live Balatro game:** not implemented for Barlo's master-format weights yet
  (see `docs/LIVE-GAME.md`); the upstream mod path is Windows + Steam only.
