param(
    [string]$Version = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

if ([string]::IsNullOrWhiteSpace($Version)) {
    $initContent = Get-Content (Join-Path $RepoRoot "ollama_gui\__init__.py") -Raw
    if ($initContent -match '__version__\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    } else {
        $Version = "1.0.0"
    }
}

$PythonExe = Join-Path $RepoRoot "venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment Python not found at $PythonExe"
}

Write-Host "Building Ollama GUI v$Version with PyInstaller..." -ForegroundColor Cyan
& $PythonExe -m PyInstaller --noconfirm --clean "packaging\ollama_gui.spec"
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

$IsccCandidates = @()
$cmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
if ($cmd) { $IsccCandidates += $cmd.Source }
$IsccCandidates += @(
    "G:\Apps\Inno Setup 6\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
)

$IsccPath = $IsccCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $IsccPath) {
    throw "Inno Setup 6 compiler (ISCC.exe) not found."
}

Write-Host "Compiling Windows installer with $IsccPath..." -ForegroundColor Cyan
& $IsccPath "/DMyAppVersion=$Version" "packaging\ollama_gui.iss"
if ($LASTEXITCODE -ne 0) {
    throw "Inno Setup compilation failed with exit code $LASTEXITCODE"
}

$InstallerPath = Join-Path $RepoRoot "dist\installer\OllamaGUI-Setup-$Version.exe"
if (-not (Test-Path $InstallerPath)) {
    throw "Expected installer not found at $InstallerPath"
}

$SizeMB = [math]::Round((Get-Item $InstallerPath).Length / 1MB, 2)
Write-Host "Installer built successfully: $InstallerPath ($SizeMB MB)" -ForegroundColor Green
