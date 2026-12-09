@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set STUDIO_PORT=7860

echo ============================================================
echo   3D URETIM VE GEOMETRI STUDIOSU PRO BASLATILIYOR...
echo ============================================================

if not exist "venv\Scripts\python.exe" (
    echo [BILGI] Sanal ortam bulunamadi, kurulum baslatiliyor...
    call "%~dp0Kurulum_Guncelle.bat"
    if errorlevel 1 exit /b 1
)

echo [BILGI] Eski arka plan sunucusu varsa temizleniyor...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 7860 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }" >nul 2>&1

echo [BILGI] Arayuz aciliyor: http://127.0.0.1:7860
"venv\Scripts\python.exe" -m app.web_server
if errorlevel 1 (
    echo [HATA] Uygulama beklenmedik sekilde kapandi.
    pause
    exit /b 1
)
exit /b 0
