@echo off
REM ---------------------------------------------------------------------------
REM  Builds Hydrogen2026.exe. Run this ON WINDOWS. On Linux, use
REM  packaging/windows.sh, which does the same under Wine.
REM
REM  You need Python 3.10 or newer from python.org. During install, tick
REM  "Add python.exe to PATH".
REM
REM  Then just double-click this file. The .exe appears in the dist folder.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

echo.
echo === Checking for Python ===
python --version 2>NUL
if errorlevel 1 (
    echo.
    echo Python was not found.
    echo Install Python 3.10+ from https://www.python.org/downloads/
    echo and be sure to tick "Add python.exe to PATH" during setup.
    echo.
    pause
    exit /b 1
)

echo.
echo === Installing dependencies ===
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto failed

echo.
echo === Building Hydrogen2026.exe ===
python -m PyInstaller --noconfirm hydrogen.spec
if errorlevel 1 goto failed

echo.
echo ===========================================================
echo  Done. Your program is:  dist\Hydrogen2026.exe
echo  That single file is all you need - copy it anywhere.
echo ===========================================================
echo.
pause
exit /b 0

:failed
echo.
echo Build failed. Scroll up for the error.
echo.
pause
exit /b 1
