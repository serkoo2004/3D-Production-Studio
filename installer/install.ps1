param(
    [string]$InstallDir = "$env:LOCALAPPDATA\3D_Uretim_Studyosu",
    [switch]$SkipPip,
    [switch]$SkipModels,
    [switch]$SkipLaunch,
    [switch]$NoShortcuts
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PayloadZip = Join-Path $ScriptDir "payload.zip"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   3D URETIM VE GEOMETRI STUDYOSU - KURULUM SIHIRBAZI" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Kurulum Klasoru: $InstallDir"
Write-Host ""

if (-not (Test-Path $PayloadZip)) {
    throw "Kurulum paketi bulunamadi: $PayloadZip"
}

# ------------------------------------------------------------------
# [1/6] Extract payload.zip cleanly (preserve existing .env & user files)
# ------------------------------------------------------------------
Write-Host "[1/6] Uygulama dosyalari cikariliyor..." -ForegroundColor Yellow

$TempExtract = Join-Path $env:TEMP ("3d_studio_extract_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TempExtract -Force | Out-Null

try {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($PayloadZip, $TempExtract)

    if (-not (Test-Path $InstallDir)) {
        New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    }

    $HadEnv = Test-Path (Join-Path $InstallDir ".env")

    Get-ChildItem -Path $TempExtract -Force | ForEach-Object {
        $destPath = Join-Path $InstallDir $_.Name
        if ($_.Name -eq ".env" -and $HadEnv) {
            return
        }
        if ($_.PSIsContainer) {
            if (-not (Test-Path $destPath)) {
                New-Item -ItemType Directory -Path $destPath -Force | Out-Null
            }
            Copy-Item -Path (Join-Path $_.FullName "*") -Destination $destPath -Recurse -Force
        }
        else {
            Copy-Item -Path $_.FullName -Destination $destPath -Force
        }
    }
}
finally {
    if (Test-Path $TempExtract) {
        Remove-Item -Path $TempExtract -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "      Tamamlandi: $InstallDir" -ForegroundColor Green

# ------------------------------------------------------------------
# [2/6] Detect or Auto-Install Python (3.10 - 3.13)
# ------------------------------------------------------------------
Write-Host "[2/6] Python (3.10 - 3.13) kontrol ediliyor..." -ForegroundColor Yellow

function Test-ValidPython {
    param(
        [string]$ExePath,
        [string[]]$PrefixArgs = @()
    )
    if ([string]::IsNullOrWhiteSpace($ExePath)) { return $null }
    if ($ExePath -like "*WindowsApps*") { return $null }

    try {
        $probeOut = & $ExePath @PrefixArgs -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}|{sys.executable}')" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $probeOut) { return $null }
        $firstLine = ($probeOut | Select-Object -First 1).ToString().Trim()
        if ($firstLine -match "^(\d+)\.(\d+)\|(.+)$") {
            $maj = [int]$Matches[1]
            $min = [int]$Matches[2]
            $realExe = $Matches[3].Trim()
            if ($maj -eq 3 -and $min -ge 10 -and $min -le 13 -and (Test-Path $realExe)) {
                return @{
                    Version = "$maj.$min"
                    Executable = $realExe
                }
            }
        }
    }
    catch {
        return $null
    }
    return $null
}

function Find-PythonInterpreter {
    $candidates = @()

    $pyCmd = Get-Command "py" -ErrorAction SilentlyContinue
    if ($pyCmd) {
        foreach ($ver in @("-3.11", "-3.12", "-3.13", "-3.10")) {
            $res = Test-ValidPython -ExePath $pyCmd.Source -PrefixArgs @($ver)
            if ($res) { return $res }
        }
    }

    $knownPaths = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python310\python.exe"),
        (Join-Path $env:ProgramFiles "Python311\python.exe"),
        (Join-Path $env:ProgramFiles "Python312\python.exe"),
        (Join-Path $env:ProgramFiles "Python313\python.exe")
    )
    foreach ($p in $knownPaths) {
        if (Test-Path $p) {
            $res = Test-ValidPython -ExePath $p
            if ($res) { return $res }
        }
    }

    $pythonCmds = Get-Command "python" -All -ErrorAction SilentlyContinue
    foreach ($cmd in $pythonCmds) {
        $res = Test-ValidPython -ExePath $cmd.Source
        if ($res) { return $res }
    }

    return $null
}

$PythonInfo = Find-PythonInterpreter

if (-not $PythonInfo) {
    Write-Host "      Uygun Python bulunamadi. Python 3.11 otomatik kuruluyor..." -ForegroundColor Cyan

    $wingetCmd = Get-Command "winget" -ErrorAction SilentlyContinue
    if ($wingetCmd) {
        Write-Host "      winget ile Python 3.11 indiriliyor..."
        & $wingetCmd.Source install -e --id Python.Python.3.11 --scope user --silent --accept-package-agreements --accept-source-agreements | Out-Host
        $PythonInfo = Find-PythonInterpreter
    }

    if (-not $PythonInfo) {
        Write-Host "      Resmi Python 3.11.9 kurulumu indiriliyor (python.org)..."
        $PyInstaller = Join-Path $env:TEMP "python-3.11.9-amd64.exe"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" -OutFile $PyInstaller -UseBasicParsing
        $proc = Start-Process -FilePath $PyInstaller -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_test=0" -Wait -PassThru
        Remove-Item -Path $PyInstaller -Force -ErrorAction SilentlyContinue
        if ($proc.ExitCode -ne 0) {
            throw "Python 3.11 sessiz kurulumu basarisiz oldu (cikis kodu: $($proc.ExitCode))."
        }
        $PythonInfo = Find-PythonInterpreter
    }
}

if (-not $PythonInfo) {
    throw "Python 3.10 - 3.13 kurulamadi veya algilanamadi. Lutfen python.org uzerinden Python 3.11 kurup kurulumu tekrar calistirin."
}

$PythonExe = $PythonInfo.Executable
Write-Host "      Bulundu: Python $($PythonInfo.Version) ($PythonExe)" -ForegroundColor Green

# ------------------------------------------------------------------
# [3/6] Create venv and install packages
# ------------------------------------------------------------------
$VenvDir = Join-Path $InstallDir "venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPythonW = Join-Path $VenvDir "Scripts\pythonw.exe"
$ReqFile = Join-Path $InstallDir "requirements.txt"

if ($SkipPip) {
    Write-Host "[3/6] -SkipPip aktif: Sanal ortam ve paket kurulumu atlandi." -ForegroundColor DarkGray
}
else {
    Write-Host "[3/6] Sanal ortam (venv) ve kutuphaneler kuruluyor (ilk kurulum 2-4 dk surebilir)..." -ForegroundColor Yellow

    if (-not (Test-Path $VenvPython)) {
        & $PythonExe -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) {
            throw "Sanal ortam (venv) olusturulamadi."
        }
    }

    & $VenvPython -m pip install --upgrade pip 2>$null | Out-Null

    $HasNvidiaGpu = [bool](Get-Command "nvidia-smi" -ErrorAction SilentlyContinue)
    if ($HasNvidiaGpu) {
        Write-Host "      NVIDIA GPU algilandi: PyTorch CUDA (cu124) kuruluyor..." -ForegroundColor Cyan
        & $VenvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
        if ($LASTEXITCODE -ne 0) {
            & $VenvPython -m pip install --trusted-host download.pytorch.org --trusted-host download-r2.pytorch.org --trusted-host pypi.org --trusted-host files.pythonhosted.org torch torchvision --index-url https://download.pytorch.org/whl/cu124
        }
    }
    else {
        Write-Host "      NVIDIA GPU bulunamadi: PyTorch CPU surumu kuruluyor..." -ForegroundColor Yellow
        & $VenvPython -m pip install torch torchvision
    }

    & $VenvPython -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) {
        Write-Host "      Ilk pip denemesi basarisiz, guvenilir SSL kaynaklariyla yeniden deneniyor..." -ForegroundColor Yellow
        & $VenvPython -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org --trusted-host download.pytorch.org -r $ReqFile
        if ($LASTEXITCODE -ne 0) {
            throw "Paket kurulumu (pip install -r requirements.txt) basarisiz oldu."
        }
    }
    Write-Host "      Tum Python paketleri basariyla kuruldu." -ForegroundColor Green
}

# ------------------------------------------------------------------
# [4/6] Download & Verify Local AI 3D Models (Hunyuan3D-2.0 Pro 1.1B + rembg)
# ------------------------------------------------------------------
if ($SkipPip -or $SkipModels) {
    Write-Host "[4/6] Yerel AI model indirme adimi atlandi." -ForegroundColor DarkGray
}
else {
    Write-Host "[4/6] Yerel 3D AI modelleri indiriliyor ve dogrulaniyor (Hunyuan3D-2.0 Pro 1.1B + ShapeVAE + rembg, ~4.9 GB)..." -ForegroundColor Yellow
    Write-Host "      Bu islem yalnizca ilk kurulumda yapilir; internet hiziniza gore 3-10 dakika surebilir." -ForegroundColor Cyan
    Write-Host "      Ek motorlar (TripoSG 1.5B SDF ve Hunyuan3D-2MV) kurulum sonrasi 'Modeller & API' panelinden tek tikla indirilebilir." -ForegroundColor Cyan

    $VerifyPy = @"
import sys
sys.path.insert(0, r'$InstallDir')
import torch, fastapi, uvicorn, trimesh, manifold3d, lxml, rembg
import app.web_server, app.template_customizer, app.export_3mf
from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from triposg.pipelines.pipeline_triposg import TripoSGPipeline
from app.local_hunyuan3d import MODEL_PRO_2_0, download_hunyuan3d_weights
print(download_hunyuan3d_weights(model_key=MODEL_PRO_2_0))
"@
    $env:PYTHONUTF8 = "1"
    & $VenvPython -c $VerifyPy
    if ($LASTEXITCODE -ne 0) {
        throw "Yerel AI 3D modelleri indirilemedi veya dogrulanamadi. Internet baglantinizi kontrol edip kurulumu yeniden calistirin."
    }
    Write-Host "      Tum yerel 3D AI modelleri hazir ve dogrulandi." -ForegroundColor Green
}

# ------------------------------------------------------------------
# [5/6] Create Desktop & Start Menu shortcuts + Uninstaller
# ------------------------------------------------------------------
Write-Host "[5/6] Masaustu kisayolu ve kaldirma araci olusturuluyor..." -ForegroundColor Yellow

$DesktopDir = [Environment]::GetFolderPath("Desktop")
if ([string]::IsNullOrWhiteSpace($DesktopDir)) {
    $DesktopDir = Join-Path $env:USERPROFILE "Desktop"
}
$StartMenuDir = [Environment]::GetFolderPath("Programs")
if ([string]::IsNullOrWhiteSpace($StartMenuDir)) {
    $StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
}
$ShortcutName = "3D Üretim Stüdyosu.lnk"
$DesktopShortcut = Join-Path $DesktopDir $ShortcutName
$StartMenuShortcut = Join-Path $StartMenuDir $ShortcutName
$IconPath = Join-Path $InstallDir "assets\studio_icon.ico"
$LauncherScript = Join-Path $InstallDir "app\desktop_launcher.py"
$UninstallerPath = Join-Path $InstallDir "Kaldir_3D_Studyosu.bat"

$UninstallerLines = @(
    "@echo off",
    "chcp 65001 >nul",
    "echo 3D Uretim Studyosu kaldiriliyor...",
    "del /f /q `"$DesktopShortcut`" 2>nul",
    "del /f /q `"$StartMenuShortcut`" 2>nul",
    "cd /d `"%TEMP%`"",
    "rmdir /s /q `"$InstallDir`"",
    "echo Kaldirma islemi tamamlandi.",
    "pause"
)
[System.IO.File]::WriteAllLines($UninstallerPath, $UninstallerLines, [System.Text.UTF8Encoding]::new($false))

if (-not $NoShortcuts) {
    $TargetExe = if (Test-Path $VenvPythonW) { $VenvPythonW } else { $VenvPython }
    $WshShell = New-Object -ComObject WScript.Shell

    foreach ($lnkPath in @($DesktopShortcut, $StartMenuShortcut)) {
        $sc = $WshShell.CreateShortcut($lnkPath)
        $sc.TargetPath = $TargetExe
        $sc.Arguments = "`"$LauncherScript`""
        $sc.WorkingDirectory = $InstallDir
        if (Test-Path $IconPath) {
            $sc.IconLocation = "$IconPath,0"
        }
        $sc.Description = "3D Üretim ve Geometri Stüdyosu"
        $sc.Save()
    }
    Write-Host "      Masaustu ve Baslat Menusu kisayollari olusturuldu." -ForegroundColor Green
}
else {
    Write-Host "      -NoShortcuts aktif: Kisayollar atlandi." -ForegroundColor DarkGray
}

# ------------------------------------------------------------------
# [6/6] Completion & optional launch
# ------------------------------------------------------------------
Write-Host "[6/6] Kurulum basariyla tamamlandi!" -ForegroundColor Green
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Kurulum Konumu : $InstallDir"
Write-Host "  Masaustu Ikonu : 3D Üretim Stüdyosu"
Write-Host "  Kaldirici      : $UninstallerPath"
Write-Host "  Ozellikler V2  : Hunyuan3D-2.0 Pro, TripoSG 1.5B SDF, Coklu Aci,"
Write-Host "                   3D Kalip (.STL/.3MF) + Tasarim & Bambu .3MF"
Write-Host "  Ek modeller ve istege bagli OpenAI / Gemini API anahtarlari"
Write-Host "  uygulama icindeki 'Modeller & API' panelinden yonetilebilir."
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

if (-not $SkipLaunch) {
    $answer = Read-Host "Uygulamayı şimdi başlatmak ister misiniz? (E/H) [E]"
    if ([string]::IsNullOrWhiteSpace($answer) -or $answer.Trim().ToUpperInvariant().StartsWith("E")) {
        $LaunchExe = if (Test-Path $VenvPythonW) { $VenvPythonW } else { $VenvPython }
        Start-Process -FilePath $LaunchExe -ArgumentList "`"$LauncherScript`"" -WorkingDirectory $InstallDir
    }
}
