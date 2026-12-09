$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$InstallerDir = Join-Path $ProjectRoot "installer"
$StagingRoot = Join-Path $ProjectRoot "build_staging"
$PayloadStage = Join-Path $StagingRoot "payload"
$IExpressStage = Join-Path $StagingRoot "iexpress"
$ZipStage = Join-Path $StagingRoot "zip_pkg"
$DistDir = Join-Path $ProjectRoot "dist"

$ExeOut = Join-Path $DistDir "3D_Uretim_Studyosu_Kurulum.exe"
$ZipOut = Join-Path $DistDir "3D_Uretim_Studyosu_Kurulum_Paketi.zip"
$IExpressExe = "C:\Windows\System32\iexpress.exe"

Write-Host "=== 3D Uretim Studyosu Kurulum Paketi Derleniyor ===" -ForegroundColor Cyan

# Ensure UTF-8 BOM on PowerShell scripts so Windows PowerShell 5.1 parses Turkish characters cleanly
$utf8Bom = [System.Text.UTF8Encoding]::new($true)
$installPs1Src = Join-Path $InstallerDir "install.ps1"
$installPs1Text = [System.IO.File]::ReadAllText($installPs1Src, [System.Text.Encoding]::UTF8)
[System.IO.File]::WriteAllText($installPs1Src, $installPs1Text, $utf8Bom)

# Clean staging and dist
if (Test-Path $StagingRoot) { Remove-Item $StagingRoot -Recurse -Force }
if (Test-Path $DistDir) { Remove-Item $DistDir -Recurse -Force }
New-Item -ItemType Directory -Path $PayloadStage, $IExpressStage, $ZipStage, $DistDir -Force | Out-Null

# Copy clean app files to payload staging (no .env, venv, __pycache__, runtime outputs)
$TopFiles = @(
    ".gitignore",
    ".env.example",
    "requirements.txt",
    "Baslat_3D_Uygulama.bat",
    "Kurulum_Guncelle.bat"
)
foreach ($f in $TopFiles) {
    $src = Join-Path $ProjectRoot $f
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $PayloadStage $f) -Force
    }
}

# Copy app/ (including static/ and static/vendor/) excluding __pycache__ and *.pyc
$AppSrc = Join-Path $ProjectRoot "app"
$AppDest = Join-Path $PayloadStage "app"
New-Item -ItemType Directory -Path $AppDest -Force | Out-Null
Get-ChildItem -Path $AppSrc -Recurse -File | Where-Object {
    $_.FullName -notmatch "__pycache__" -and $_.Extension -notin @(".pyc", ".pyo")
} | ForEach-Object {
    $rel = $_.FullName.Substring($AppSrc.Length).TrimStart('\')
    $targetFile = Join-Path $AppDest $rel
    $targetDir = Split-Path -Parent $targetFile
    if (-not (Test-Path $targetDir)) {
        New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
    }
    Copy-Item -Path $_.FullName -Destination $targetFile -Force
}

# Copy assets/studio_icon.ico
$AssetsDest = Join-Path $PayloadStage "assets"
New-Item -ItemType Directory -Path $AssetsDest -Force | Out-Null
Copy-Item -Path (Join-Path $ProjectRoot "assets\studio_icon.ico") -Destination (Join-Path $AssetsDest "studio_icon.ico") -Force

# Copy docs/
$DocsDest = Join-Path $PayloadStage "docs"
New-Item -ItemType Directory -Path $DocsDest -Force | Out-Null
Copy-Item -Path (Join-Path $ProjectRoot "docs\*") -Destination $DocsDest -Recurse -Force

# Copy lightweight pure-Python Hunyuan3D shapegen engine (no C++ texgen/custom_rasterizer, no git needed)
$Hy3dSrc = Join-Path $ProjectRoot "engines\Hunyuan3D-2\hy3dgen"
$Hy3dDest = Join-Path $PayloadStage "engines\Hunyuan3D-2\hy3dgen"
if (Test-Path $Hy3dSrc) {
    New-Item -ItemType Directory -Path $Hy3dDest -Force | Out-Null
    foreach ($topPy in @("__init__.py", "rembg.py", "text2image.py")) {
        $p = Join-Path $Hy3dSrc $topPy
        if (Test-Path $p) {
            Copy-Item -Path $p -Destination (Join-Path $Hy3dDest $topPy) -Force
        }
    }
    $ShapeSrc = Join-Path $Hy3dSrc "shapegen"
    $ShapeDest = Join-Path $Hy3dDest "shapegen"
    if (Test-Path $ShapeSrc) {
        Get-ChildItem -Path $ShapeSrc -Recurse -File | Where-Object {
            $_.FullName -notmatch "__pycache__" -and $_.Extension -notin @(".pyc", ".pyo")
        } | ForEach-Object {
            $rel = $_.FullName.Substring($ShapeSrc.Length).TrimStart('\')
            $targetFile = Join-Path $ShapeDest $rel
            $targetDir = Split-Path -Parent $targetFile
            if (-not (Test-Path $targetDir)) {
                New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
            }
            Copy-Item -Path $_.FullName -Destination $targetFile -Force
        }
    }
}

# Copy pure-Python TripoSG engine (triposg/) excluding __pycache__ and *.pyc
$TripoSrc = Join-Path $ProjectRoot "engines\TripoSG\triposg"
$TripoDest = Join-Path $PayloadStage "engines\TripoSG\triposg"
if (Test-Path $TripoSrc) {
    Get-ChildItem -Path $TripoSrc -Recurse -File | Where-Object {
        $_.FullName -notmatch "__pycache__" -and $_.Extension -notin @(".pyc", ".pyo")
    } | ForEach-Object {
        $rel = $_.FullName.Substring($TripoSrc.Length).TrimStart('\')
        $targetFile = Join-Path $TripoDest $rel
        $targetDir = Split-Path -Parent $targetFile
        if (-not (Test-Path $targetDir)) {
            New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
        }
        Copy-Item -Path $_.FullName -Destination $targetFile -Force
    }
}

# Empty placeholder folders with .gitkeep only
foreach ($emptyDir in @("input_images", "output_models")) {
    $d = Join-Path $PayloadStage $emptyDir
    New-Item -ItemType Directory -Path $d -Force | Out-Null
    $gitkeep = Join-Path $ProjectRoot "$emptyDir\.gitkeep"
    if (Test-Path $gitkeep) {
        Copy-Item -Path $gitkeep -Destination (Join-Path $d ".gitkeep") -Force
    }
    else {
        Set-Content -Path (Join-Path $d ".gitkeep") -Value "" -Encoding UTF8
    }
}

# Compress payload into payload.zip
Add-Type -AssemblyName System.IO.Compression.FileSystem
$PayloadZip = Join-Path $IExpressStage "payload.zip"
[System.IO.Compression.ZipFile]::CreateFromDirectory($PayloadStage, $PayloadZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)

# Copy setup.cmd and install.ps1 into IExpress staging
Copy-Item -Path (Join-Path $InstallerDir "setup.cmd") -Destination (Join-Path $IExpressStage "setup.cmd") -Force
Copy-Item -Path $installPs1Src -Destination (Join-Path $IExpressStage "install.ps1") -Force

# Build ZIP shareable package
Copy-Item -Path (Join-Path $InstallerDir "setup.cmd") -Destination (Join-Path $ZipStage "KURULUM.bat") -Force
Copy-Item -Path $installPs1Src -Destination (Join-Path $ZipStage "install.ps1") -Force
Copy-Item -Path $PayloadZip -Destination (Join-Path $ZipStage "payload.zip") -Force

$ReadmeLines = @(
    "3D Uretim ve Geometri Studyosu V2 - Kurulum Talimati",
    "=====================================================",
    "1. Bu ZIP dosyasinin tum icerigini bir klasore cikarin.",
    "2. Cikan klasordeki 'KURULUM.bat' dosyasina cift tiklayin.",
    "3. Kurulum Python, GPU/CPU PyTorch, tum paketleri (FastAPI, Manifold3D, Trimesh, rembg)",
    "   ve varsayilan yerel Hunyuan3D-2.0 Pro (1.1B) modelini otomatik kurar.",
    "4. TripoSG 1.5B SDF ve Hunyuan3D-2MV Coklu Aci motorlarini uygulama icindeki 'Modeller & API'",
    "   panelinden tek tikla indirebilirsiniz.",
    "5. Kurulum bittiginde Masaustundeki '3D Üretim Stüdyosu' ikonundan hemen 3D kalip (.STL/.3MF)",
    "   + tasarim isleme ve dogrudan Bambu Studio uyumlu .3MF uretimi yapabilirsiniz."
)
[System.IO.File]::WriteAllLines((Join-Path $ZipStage "BENI_OKU.txt"), $ReadmeLines, $utf8Bom)

[System.IO.Compression.ZipFile]::CreateFromDirectory($ZipStage, $ZipOut, [System.IO.Compression.CompressionLevel]::Optimal, $false)
Write-Host "ZIP paketi olusturuldu: $ZipOut" -ForegroundColor Green

# Build IExpress .sed and compile .exe using a short temp path + /N /Q
if (-not (Test-Path $IExpressExe)) {
    throw "iexpress.exe bulunamadi: $IExpressExe"
}

$IxTempDir = Join-Path $env:TEMP ("ix3d_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $IxTempDir -Force | Out-Null
try {
    Copy-Item -Path (Join-Path $IExpressStage "setup.cmd") -Destination (Join-Path $IxTempDir "setup.cmd") -Force
    Copy-Item -Path (Join-Path $IExpressStage "install.ps1") -Destination (Join-Path $IxTempDir "install.ps1") -Force
    Copy-Item -Path $PayloadZip -Destination (Join-Path $IxTempDir "payload.zip") -Force

    $TempExeOut = Join-Path $IxTempDir "setup3d.exe"
    $SedPath = Join-Path $IxTempDir "installer.sed"
    $SedLines = @(
        "[Version]",
        "Class=IEXPRESS",
        "SEDVersion=3",
        "[Options]",
        "PackagePurpose=InstallApp",
        "ShowInstallProgramWindow=0",
        "HideExtractAnimation=0",
        "UseLongFileName=1",
        "InsideCompressed=0",
        "CAB_FixedSize=0",
        "CAB_ResvCodeSigning=0",
        "RebootMode=N",
        "InstallPrompt=%InstallPrompt%",
        "DisplayLicense=%DisplayLicense%",
        "FinishMessage=%FinishMessage%",
        "TargetName=%TargetName%",
        "FriendlyName=%FriendlyName%",
        "AppLaunched=%AppLaunched%",
        "PostInstallCmd=%PostInstallCmd%",
        "AdminQuietInstCmd=%AdminQuietInstCmd%",
        "UserQuietInstCmd=%UserQuietInstCmd%",
        "SourceFiles=SourceFiles",
        "[Strings]",
        "InstallPrompt=",
        "DisplayLicense=",
        "FinishMessage=",
        "TargetName=$TempExeOut",
        "FriendlyName=3D Uretim Studyosu Kurulumu",
        "AppLaunched=cmd.exe /c setup.cmd",
        "PostInstallCmd=<None>",
        "AdminQuietInstCmd=",
        "UserQuietInstCmd=",
        'FILE0="setup.cmd"',
        'FILE1="install.ps1"',
        'FILE2="payload.zip"',
        "[SourceFiles]",
        "SourceFiles0=$IxTempDir",
        "[SourceFiles0]",
        "%FILE0%=",
        "%FILE1%=",
        "%FILE2%=",
        ""
    )
    [System.IO.File]::WriteAllText($SedPath, ($SedLines -join "`r`n"), [System.Text.Encoding]::ASCII)

    $ixProc = Start-Process -FilePath $IExpressExe -ArgumentList "/N", $SedPath, "/Q" -PassThru
    $exited = $ixProc.WaitForExit(30000)
    if (-not $exited) {
        $ixProc.Kill()
        throw "IExpress .exe derlemesi 30 saniyede tamamlanmadi."
    }
    if ($ixProc.ExitCode -ne 0 -or -not (Test-Path $TempExeOut)) {
        throw "IExpress .exe derlemesi basarisiz oldu (cikis kodu: $($ixProc.ExitCode))."
    }
    Move-Item -Path $TempExeOut -Destination $ExeOut -Force
}
finally {
    if (Test-Path $IxTempDir) {
        Remove-Item -Path $IxTempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "EXE kurulum dosyasi olusturuldu: $ExeOut" -ForegroundColor Green

# Clean staging
Remove-Item -Path $StagingRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "=== Derleme tamamlandi! ===" -ForegroundColor Cyan
