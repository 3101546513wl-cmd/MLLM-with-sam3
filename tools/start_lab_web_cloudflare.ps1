param(
    [int]$Port = 8000,
    [string]$CloudflaredPath = "",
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
$WebLogDir = Join-Path $Output "web_jobs\_server_logs"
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

function Resolve-Cloudflared {
    param([string]$ConfiguredPath)
    if (-not [string]::IsNullOrWhiteSpace($ConfiguredPath)) {
        if (-not (Test-Path -LiteralPath $ConfiguredPath)) {
            throw "cloudflared not found: $ConfiguredPath"
        }
        return (Resolve-Path -LiteralPath $ConfiguredPath).Path
    }
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $candidates = @(
        (Join-Path $Workspace "cloudflared.exe"),
        (Join-Path $Workspace "cloudflared-windows-amd64.exe"),
        (Join-Path $Repo "cloudflared.exe"),
        (Join-Path $Repo "cloudflared-windows-amd64.exe"),
        (Join-Path $env:USERPROFILE "Downloads\cloudflared.exe"),
        (Join-Path $env:USERPROFILE "Downloads\cloudflared-windows-amd64.exe"),
        (Join-Path $env:USERPROFILE "Desktop\cloudflared.exe"),
        (Join-Path $env:USERPROFILE "Desktop\cloudflared-windows-amd64.exe")
    )
    foreach ($path in $candidates) {
        if (Test-Path -LiteralPath $path) {
            return (Resolve-Path -LiteralPath $path).Path
        }
    }
    throw "cloudflared was not found. Put cloudflared.exe in $Workspace or add it to PATH."
}

Set-Location $Repo
New-Item -ItemType Directory -Force -Path $WebLogDir | Out-Null

Write-Host "============================================================"
Write-Host "SAM3 Cloudflare Quick Tunnel Launcher"
Write-Host "============================================================"
Write-Host "Repo    : $Repo"
Write-Host "Python  : $Python"
Write-Host "Output  : $Output"
Write-Host "Local   : http://127.0.0.1:$Port"
Write-Host ""

$configuredApiHere = Read-HiddenToProcessEnv -Prompt "Server API key (hidden)" -Names $KeyNames
$configuredPasswordHere = Read-HiddenToProcessEnv -Prompt "Website password (hidden)" -Names @("SAM3_WEB_PASSWORD")

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:SAM3_OUTPUT_ROOT = $Output
$env:NO_COLOR = "1"
$env:TERM = "dumb"

$cloudflared = Resolve-Cloudflared -ConfiguredPath $CloudflaredPath
$stdoutLog = Join-Path $WebLogDir "sam3_web_stdout.log"
$stderrLog = Join-Path $WebLogDir "sam3_web_stderr.log"

Write-Host ""
Write-Host "Starting local SAM3 web server on 127.0.0.1 only..."
$webArgs = @("-u", $Server, "--host", "127.0.0.1", "--port", "$Port")
$webProc = Start-Process -FilePath $Python -ArgumentList $webArgs -WorkingDirectory $Repo -PassThru -WindowStyle Hidden -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog

try {
    $ok = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        if ($webProc.HasExited) {
            throw "SAM3 web server exited early. Check logs: $stdoutLog and $stderrLog"
        }
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 3
            if ($health.status -eq "ok") {
                $ok = $true
                break
            }
        }
        catch {
        }
    }
    if (-not $ok) {
        throw "SAM3 web server did not become ready. Check logs: $stdoutLog and $stderrLog"
    }

    Write-Host ""
    Write-Host "Local server is ready."
    Write-Host "Starting Cloudflare Quick Tunnel..."
    Write-Host "Copy the https://*.trycloudflare.com link shown below."
    Write-Host "Keep this window open. Press Ctrl+C to stop both tunnel and local server."
    Write-Host "============================================================"
    Write-Host ""

    & $cloudflared tunnel --url "http://127.0.0.1:$Port"
}
finally {
    if ($webProc -and -not $webProc.HasExited) {
        Stop-Process -Id $webProc.Id -Force
    }
    if ($configuredApiHere) {
        foreach ($name in $KeyNames) {
            Remove-Item "Env:\$name" -ErrorAction SilentlyContinue
        }
    }
    if ($configuredPasswordHere) {
        Remove-Item "Env:\SAM3_WEB_PASSWORD" -ErrorAction SilentlyContinue
    }
}
