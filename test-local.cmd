@echo off
setlocal
pushd "%~dp0" || exit /b 1
".venv\Scripts\python.exe" tools\test_local.py %*
set "testExitCode=%errorlevel%"
popd
exit /b %testExitCode%
