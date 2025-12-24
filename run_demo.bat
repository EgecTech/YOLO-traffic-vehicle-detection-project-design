@echo off
echo ========================================
echo Traffic Vehicle Detection - Demo
echo ========================================
echo.

if "%1"=="" (
    echo Usage: run_demo.bat ^<path_to_image^>
    echo.
    echo Example:
    echo   run_demo.bat my_image.jpg
    echo.
    pause
    exit /b
)

REM Try different Python commands
python demo.py %1 2>nul
if %errorlevel% equ 0 goto end

python3 demo.py %1 2>nul
if %errorlevel% equ 0 goto end

py demo.py %1 2>nul
if %errorlevel% equ 0 goto end

echo.
echo ERROR: Python not found!
echo Please install Python 3.8+ and add it to PATH
echo.
pause

:end

