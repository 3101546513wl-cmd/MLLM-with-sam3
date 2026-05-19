param(
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 8000,
    [string]$Workspace = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Workspace)) {
    $Workspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")).Path
}
$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Workspace "envs\sam3\python.exe"
$Server = Join-Path $Repo "tools\lab_web_server.py"
$Output = Join-Path $Repo "output"
$KeyNames = @(
    "ARK_API_KEY",
    "QWEN_API_KEY",
    "SAM3_AGENT_API_KEY",
    "DASHSCOPE_API_KEY",
    "OPENAI_API_KEY"
)

function Read-HiddenToProcessEnv {
    param(
        [string]$Prompt,
        [string[]]$Names
    )
    $hasValue = $false
    foreach ($name in $Names) {
        if (-not [string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($name, "Process"))) {
            $hasValue = $true
            break
        }
    }
    if ($hasValue) {
        return $false
    }
    $secure = Read-Host $Prompt -AsSecureString
    if ($secure.Length -eq 0) {
        throw "$Prompt is empty."
    }
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
        foreach ($name in $Names) {
            [Environment]::SetEnvironmentVariable($name, $plain, "Process")
        }
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        Remove-Variable plain -ErrorAction SilentlyContinue
    }
    return $true
}

Set-Location $Repo

Write-Host "============================================================"
Write-Host "SAM3 Lab Web Server"
Write-Host "============================================================"
Write-Host "Repo    : $Repo"
Write-Host "Python  : $Python"
Write-Host "Output  : $Output"
Write-Host ""

$hasKey = $false
foreach ($name in $KeyNames) {
    $value = [Environment]::GetEnvironmentVariable($name, "Process")
    if (-not [string]::IsNullOrWhiteSpace($value)) {
        $hasKey = $true
        break
    }
}

$configuredHere = $false
if (-not $hasKey) {
    Write-Host "No server API key environment variable was found."
    Write-Host "Enter the API key once here. It will be stored only in this server process."
    $secure = Read-Host "Server API key (hidden)" -AsSecureString
    if ($secure.Length -eq 0) {
        throw "API key is empty. Server will not start."
    }
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
        foreach ($name in $KeyNames) {
            [Environment]::SetEnvironmentVariable($name, $plain, "Process")
        }
        $configuredHere = $true
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        Remove-Variable plain -ErrorAction SilentlyContinue
    }
}
else {
    Write-Host "Server API key is already configured in this process environment."
}

$configuredPasswordHere = Read-HiddenToProcessEnv -Prompt "Website password (hidden, at least 8 chars)" -Names @("SAM3_WEB_PASSWORD")

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:SAM3_OUTPUT_ROOT = $Output

Write-Host ""
Write-Host "Local URL: http://127.0.0.1:$Port"
Write-Host "LAN URL  : http://YOUR_COMPUTER_IP:$Port"
Write-Host ""
Write-Host "Keep this window open while other computers use the web page."
Write-Host "The web page will not accept or transmit API keys."
Write-Host "Press Ctrl+C to stop the server."
Write-Host "============================================================"
Write-Host ""

try {
    & $Python -u $Server --host $BindHost --port $Port
}
finally {
    if ($configuredHere) {
        foreach ($name in $KeyNames) {
            Remove-Item "Env:\$name" -ErrorAction SilentlyContinue
        }
    }
    if ($configuredPasswordHere) {
        Remove-Item "Env:\SAM3_WEB_PASSWORD" -ErrorAction SilentlyContinue
    }
}
