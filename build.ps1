# Builds dist\Octane\Octane.exe (standalone folder app; no Python needed on the target PC).
Set-Location $PSScriptRoot
if (-not (Test-Path .venv\Scripts\python.exe)) {
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --windowed --name Octane `
    --icon assets\octane.ico --version-file version_info.txt `
    --add-data "Octane.html;." --add-data "assets;assets" --add-data "develop.wgsl;." `
    --add-data "ai-ui.html;." --add-data "app-ui.html;." --add-data "gpu-preview.html;." --add-data "pro-ui.html;." --add-data "profile-ui.html;." --add-data "mask-ui.html;." `
    --collect-all wgpu --collect-all rawpy --collect-all onnxruntime --collect-all pillow_heif --collect-all webview `
    --exclude-module tkinter --exclude-module matplotlib --exclude-module scipy --exclude-module numba --exclude-module llvmlite `
    app.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }
# PyInstaller leaves a copy of the exe in its work folder (build\Octane) without the _internal folder it needs, so it
# cannot start. Remove it so dist\Octane\Octane.exe is the only one.
if (Test-Path -LiteralPath "dist\Octane\Octane.exe") {
    Remove-Item -LiteralPath "build\Octane\Octane.exe" -Force -ErrorAction SilentlyContinue
}
Write-Host "Built: $PSScriptRoot\dist\Octane\Octane.exe"
