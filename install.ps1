# claudetube installer (Windows)
# Installs Python package into a stable venv + registers MCP server

$ErrorActionPreference = "Stop"

$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$InstallDir = Join-Path $HOME ".claudetube"
$VenvDir = Join-Path $InstallDir "venv"

Write-Host "Installing claudetube..." -ForegroundColor Cyan
Write-Host ""

# --- Check required system dependencies ---
$Missing = $false

$PythonExe = Join-Path $VenvDir "Scripts/python.exe"
$PythonArgs = @()
$CheckVersion = "import sys; sys.exit(not (3,12) <= sys.version_info[:2] <= (3,14))"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($Version in @("-3.14", "-3.13", "-3.12")) {
            & py $Version -c $CheckVersion 2>$null
            if ($LASTEXITCODE -eq 0) {
                $PythonExe = "py"
                $PythonArgs = @($Version)
                break
            }
        }
    }
}
if (Get-Command $PythonExe -ErrorAction SilentlyContinue) {
    & $PythonExe @PythonArgs -c $CheckVersion
    $Missing = $LASTEXITCODE -ne 0
} else {
    $Missing = $true
}
if ($Missing) {
    Write-Host "Install Python 3.12–3.14 and move any incompatible venv aside." -ForegroundColor Red
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: ffmpeg is not installed (required for frame extraction)." -ForegroundColor Red
    Write-Host "  Install with: winget install Gyan.FFmpeg"
    Write-Host "  Or: choco install ffmpeg"
    $Missing = $true
}

if ($Missing) {
    Write-Host ""
    Write-Host "Please install the missing dependencies above and re-run this script." -ForegroundColor Yellow
    exit 1
}

Write-Host ""

# 1. Create stable venv at ~/.claudetube/venv/
if (-not (Test-Path $VenvDir)) {
    Write-Host "Creating Python venv at $VenvDir..."
    & $PythonExe @PythonArgs -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$PipExe = Join-Path $VenvDir "Scripts/pip.exe"
$McpExe = Join-Path $VenvDir "Scripts/claudetube-mcp.exe"

# 2. Install package with MCP support into the venv
Write-Host "Installing Python package (with MCP support)..."
& $PipExe install --upgrade pip -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $PipExe install "$RepoDir[mcp]" -q

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "=== Installation complete ===" -ForegroundColor Green
Write-Host ""
Write-Host "Installed to: $InstallDir"
Write-Host "Python venv:  $VenvDir"
Write-Host ""
Write-Host "=== Register MCP Server ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "Add claudetube to Claude Code:"
Write-Host ""
Write-Host "  claude mcp add claudetube $McpExe"
Write-Host ""
Write-Host "Then restart Claude Code. All 40+ tools will be available."
Write-Host ""
Write-Host "Example usage (just talk to Claude):"
Write-Host "  'Summarize this video: https://youtube.com/watch?v=...'"
Write-Host "  'What happens at minute 5 in video abc123?'"
Write-Host ""
