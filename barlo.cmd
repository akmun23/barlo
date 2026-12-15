@echo off
setlocal
set "ROOT=%~dp0"
if exist "%ROOT%.venv-azm\Scripts\barlo.exe" (
  "%ROOT%.venv-azm\Scripts\barlo.exe" %*
) else (
  echo barlo is not set up yet. Run setup.cmd or setup.ps1 first. 1>&2
  exit /b 1
)
exit /b %ERRORLEVEL%
