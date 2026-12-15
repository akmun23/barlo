# One-command Barlo setup (Windows PowerShell). See scripts/bootstrap.py.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host "uv not found; installing it to $env:USERPROFILE\.local\bin"
  Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
  $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

if (Get-Command python -ErrorAction SilentlyContinue) {
  & python scripts/bootstrap.py @args
} else {
  & uv run --no-project --python 3.12 python scripts/bootstrap.py @args
}
exit $LASTEXITCODE
