@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

echo ============================================================
echo   3D URETIM STUDIOSU - BAGIMLILIK KURULUMU / GUNCELLEME
echo ============================================================

set "BASE_PY="
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
    set "BASE_PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "BASE_PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
) else (
    for /f "delims=" %%P in ('py -3.11 -c "import sys; print(sys.executable)" 2^>nul') do (
        if not defined BASE_PY set "BASE_PY=%%P"
    )
)
if not defined BASE_PY (
    for /f "delims=" %%P in ('py -3.12 -c "import sys; print(sys.executable)" 2^>nul') do (
        if not defined BASE_PY set "BASE_PY=%%P"
    )
)
if not defined BASE_PY (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if not defined BASE_PY echo "%%P" | findstr /I "WindowsApps" >nul || set "BASE_PY=%%P"
    )
)

if not defined BASE_PY (
    echo [HATA] Python 3.11+ bulunamadi. Lutfen Python yukleyin.
    pause
    exit /b 1
)

if not exist "venv\Scripts\python.exe" (
    echo [1/3] Sanal ortam olusturuluyor: venv
    "%BASE_PY%" -m venv venv
    if errorlevel 1 (
        echo [HATA] venv olusturulamadi.
        pause
        exit /b 1
    )
)

echo [2/4] pip guncelleniyor...
"venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/4] PyTorch kuruluyor (NVIDIA GPU algilanirsa CUDA cu124)...
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    "venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
) else (
    "venv\Scripts\python.exe" -m pip install torch torchvision
)

echo [4/4] Paketler kuruluyor (Hunyuan3D, gradio, trimesh, openai, google-genai)...
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [HATA] Paket kurulumu basarisiz oldu.
    pause
    exit /b 1
)

echo [TAMAM] Tum bagimliliklar basariyla kuruldu.
exit /b 0
