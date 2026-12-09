@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo 3D Uretim Studyosu kurulumu baslatiliyor...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
if errorlevel 1 (
    echo.
    echo [HATA] Kurulum sirasinda bir sorun olustu. Yukaridaki hata mesajini inceleyin.
    pause
    exit /b 1
)
exit /b 0
