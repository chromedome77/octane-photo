# Builds installer\Output\OctanePhoto-<version>-Setup.exe from dist\Octane (run build.ps1 first, or pass -Rebuild).
# Needs Inno Setup 6 (ISCC.exe). The version comes from version_info.txt (ProductVersion).
param([switch]$Rebuild)
Set-Location $PSScriptRoot
if ($Rebuild -or -not (Test-Path dist\Octane\Octane.exe)) { & .\build.ps1; if (-not $?) { throw 'App build failed' } }
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw 'Inno Setup 6 not found. Install it (winget install JRSoftware.InnoSetup) and run this again.' }
$version = [regex]::Match((Get-Content version_info.txt -Raw), "StringStruct\('ProductVersion', '(\d+\.\d+\.\d+)").Groups[1].Value
if (-not $version) { throw 'Could not read ProductVersion from version_info.txt' }
& $iscc "/DAppVersion=$version" installer\Octane.iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed ($LASTEXITCODE)" }
Write-Host "Installer: $PSScriptRoot\installer\Output\OctanePhoto-$version-Setup.exe"
