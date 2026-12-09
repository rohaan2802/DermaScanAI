# Build DermaScanAI into dist\DermaScanAI\ (and optionally a zip).
# Used by .github/workflows/release.yml and runnable locally:
#
#   powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1 [-Zip]
#
# Needs: pip install -e ".[ml,gui]" pyinstaller, and model_cache\ populated
# (python scripts\fetch_encoder.py).

param([switch]$Zip)

$ErrorActionPreference = "Stop"
$root  = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root "build"
$dist  = Join-Path $root "dist"
$app   = Join-Path $dist "DermaScanAI"

# Keep PyInstaller's caches with the build: the system drive may be small.
New-Item -ItemType Directory -Force (Join-Path $build "pyi_cache"), (Join-Path $build "tmp") | Out-Null
$env:PYINSTALLER_CONFIG_DIR = Join-Path $build "pyi_cache"
$env:TMP  = Join-Path $build "tmp"
$env:TEMP = Join-Path $build "tmp"

$encoder = Join-Path $root "model_cache\hub\models--Anwarkh1--Skin_Cancer-Image_Classification"
if (-not (Test-Path $encoder)) { throw "Encoder weights missing. Run: python scripts\fetch_encoder.py" }
if (-not (Test-Path (Join-Path $root "models\scc_head.json"))) { throw "models\scc_head.json missing" }

Push-Location $root
try {
    python -m PyInstaller --noconfirm --clean --onedir --windowed `
        --name DermaScanAI `
        --paths src `
        --distpath $dist --workpath $build --specpath $build `
        --collect-data customtkinter `
        --collect-submodules transformers.models.vit `
        --collect-submodules transformers.models.auto `
        --hidden-import dermascan.app.gui `
        --exclude-module tensorflow --exclude-module keras --exclude-module tensorboard `
        --exclude-module matplotlib --exclude-module sklearn --exclude-module pandas `
        --exclude-module IPython --exclude-module torchvision --exclude-module torchaudio `
        --exclude-module PyQt5 --exclude-module PyQt6 `
        scripts\launch.py
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

    # paths.py looks for these next to the .exe when frozen.
    New-Item -ItemType Directory -Force (Join-Path $app "model_cache\hub") | Out-Null
    Copy-Item -Recurse -Force $encoder (Join-Path $app "model_cache\hub\")
    Copy-Item -Recurse -Force (Join-Path $root "models")  (Join-Path $app "models")
    Copy-Item -Recurse -Force (Join-Path $root "samples") (Join-Path $app "samples")
    Copy-Item -Force (Join-Path $root "docs\HOW_TO_RUN.txt") (Join-Path $app "HOW_TO_RUN.txt")
    Copy-Item -Force (Join-Path $root "docs\model-card.md")  (Join-Path $app "MODEL_CARD.md")
    Write-Host "Built: $app\DermaScanAI.exe"

    if ($Zip) {
        $version = (python -c "import sys; sys.path.insert(0, 'src'); import dermascan; print(dermascan.__version__)").Trim()
        $zipPath = Join-Path $dist "DermaScanAI-$version-windows.zip"
        if (Test-Path $zipPath) { Remove-Item $zipPath }
        Compress-Archive -Path $app -DestinationPath $zipPath -CompressionLevel Optimal
        Write-Host "Zipped: $zipPath"
    }
}
finally {
    Pop-Location
}
