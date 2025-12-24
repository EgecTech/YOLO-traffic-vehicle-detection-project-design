@echo off
echo ========================================
echo Traffic Vehicle Detection - Setup Check
echo ========================================
echo.

REM Try different Python commands
python setup_check.py 2>nul
if %errorlevel% equ 0 goto end

python3 setup_check.py 2>nul
if %errorlevel% equ 0 goto end

py setup_check.py 2>nul
if %errorlevel% equ 0 goto end

echo.
echo ERROR: Python not found!
echo.
echo Please install Python 3.8+ from:
echo   https://www.python.org/downloads/
echo.
echo After installation, make sure to:
echo   1. Check "Add Python to PATH" during installation
echo   2. Restart your terminal/command prompt
echo   3. Run this script again
echo.
pause

:end

