$ErrorActionPreference = "Stop"

# Load project environment
. "$PSScriptRoot\env.ps1"

Set-Location $RootDir

# Versions
$UvVersion = "0.13.8"
$PythonVersion = (Get-Content ".python-version" -Raw).Trim()

# Create directories
New-Item -ItemType Directory -Force `
    -Path $UvDir, $PythonDir, $CacheDir | Out-Null

# Execute uv and check exit code
function Invoke-Uv {
    & $Uv @args

    if ($LASTEXITCODE -ne 0) {
        throw "uv command failed with exit code $LASTEXITCODE"
    }
}

# Check installed uv version
$InstalledUvVersion = $null

if (Test-Path $Uv -PathType Leaf) {
    $VersionOutput = & $Uv --version

    if ($LASTEXITCODE -eq 0) {
        $InstalledUvVersion = ($VersionOutput -split "\s+")[1]
    }
}

# Install uv if missing or version differs
if ($InstalledUvVersion -ne $UvVersion) {
    Write-Host "Installing uv $UvVersion..."

    $InstallerUrl = "https://astral.sh/uv/$UvVersion/install.ps1"

    & powershell.exe -NoProfile -NonInteractive `
        -ExecutionPolicy Bypass `
        -Command "Invoke-RestMethod '$InstallerUrl' | Invoke-Expression"

    if ($LASTEXITCODE -ne 0) {
        throw "uv installation failed."
    }
}
else {
    Write-Host "uv $UvVersion already installed."
}

# Verify uv version
$InstalledUvVersion = ((Invoke-Uv --version) -split "\s+")[1]

if ($InstalledUvVersion -ne $UvVersion) {
    throw "Incorrect uv version installed."
}

# Install managed Python
Write-Host "Ensuring Python $PythonVersion is installed..."

Invoke-Uv python install $PythonVersion

# Locate the managed Python interpreter
$Python = Invoke-Uv python find --system --managed-python $PythonVersion

# Synchronize project dependencies
Write-Host "Synchronizing project dependencies..."

Invoke-Uv sync --locked --python $Python

# Locate virtual environment Python
$EnvPython = Join-Path $env:UV_PROJECT_ENVIRONMENT "Scripts\python.exe"

# Verify installation
Write-Host ""
Write-Host "Installed versions:"

Invoke-Uv --version

& $Python --version

if ($LASTEXITCODE -ne 0) {
    throw "Managed Python verification failed."
}

& $EnvPython --version

if ($LASTEXITCODE -ne 0) {
    throw "Virtual environment verification failed."
}

Write-Host ""
Write-Host "uv location:     $Uv"
Write-Host "Python location: $Python"
Write-Host "Environment:     $env:UV_PROJECT_ENVIRONMENT"

Write-Host ""
Write-Host "Bootstrap completed successfully."