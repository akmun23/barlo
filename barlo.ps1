$ErrorActionPreference = "Stop"
$exe = Join-Path $PSScriptRoot ".venv-azm\Scripts\barlo.exe"
if (-not (Test-Path $exe)) {
  Write-Error "barlo is not set up yet. Run setup.ps1 (or setup.cmd) first."
  exit 1
}
& $exe @args
exit $LASTEXITCODE
