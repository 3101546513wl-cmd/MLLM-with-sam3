param(
    [Parameter(Position = 0)]
    [string]$SourceDir
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
$WorkspaceRoot = Split-Path -Parent $RepoRoot
$Python = Join-Path $WorkspaceRoot "envs\sam3\python.exe"
$Pipeline = Join-Path $RepoRoot "tools\run_batch_video_pipeline.py"
$Manual = Join-Path $RepoRoot "SAM3自定义实验完整使用流程.md"
$OutputRoot = Join-Path $RepoRoot "output"
$CancelExitCode = 10

function Write-Header {
    Clear-Host
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " SAM3 自定义视频/图片分割实验启动器" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " 源码目录 : $RepoRoot" -ForegroundColor DarkGray
    Write-Host " Python   : $Python" -ForegroundColor DarkGray
    Write-Host " 输出目录 : $OutputRoot" -ForegroundColor DarkGray
    Write-Host ""
}

function Pause-Menu {
    Write-Host ""
    [void](Read-Host "按 Enter 返回菜单")
}

function Normalize-InputPath([string]$PathText) {
    if ([string]::IsNullOrWhiteSpace($PathText)) {
        return ""
    }
    $clean = $PathText.Trim()
    $clean = $clean.Trim([char]34)
    $clean = $clean.Trim([char]39)
    return $clean
}

function Test-BackInput([string]$Text) {
    if ($null -eq $Text) {
        return $false
    }
    return $Text.Trim().ToLowerInvariant() -in @("0", "b", "back", "q", "quit", "cancel")
}

function Read-ExistingFolder([string]$PromptText) {
    while ($true) {
        $raw = Read-Host "$PromptText，输入 0 返回上一级"
        $path = Normalize-InputPath $raw
        if (Test-BackInput $path) {
            return $null
        }
        if ($path -and (Test-Path -LiteralPath $path -PathType Container)) {
            return (Resolve-Path -LiteralPath $path).Path
        }
        Write-Host "目录不存在，请重新输入。可以直接从资源管理器拖入文件夹；输入 0 返回上一级。" -ForegroundColor Yellow
    }
}

function Read-YesNo([string]$PromptText, [bool]$DefaultYes = $true) {
    if ($DefaultYes) {
        $suffix = "[Y/n]"
    } else {
        $suffix = "[y/N]"
    }
    $answer = Read-Host "$PromptText $suffix，输入 0 返回上一级"
    if (Test-BackInput $answer) {
        return $null
    }
    if ([string]::IsNullOrWhiteSpace($answer)) {
        return $DefaultYes
    }
    return $answer.Trim().ToLowerInvariant().StartsWith("y")
}

function Read-TextValue([string]$PromptText, [string]$DefaultValue) {
    $answer = Read-Host "$PromptText [$DefaultValue]，输入 0 返回上一级"
    if (Test-BackInput $answer) {
        return $null
    }
    if ([string]::IsNullOrWhiteSpace($answer)) {
        return $DefaultValue
    }
    return $answer.Trim()
}

function Read-IntValue([string]$PromptText, [int]$DefaultValue) {
    while ($true) {
        $answer = Read-Host "$PromptText [$DefaultValue]，输入 0 返回上一级"
        if (Test-BackInput $answer) {
            return $null
        }
        if ([string]::IsNullOrWhiteSpace($answer)) {
            return $DefaultValue
        }
        $value = 0
        if ([int]::TryParse($answer.Trim(), [ref]$value) -and $value -gt 0) {
            return $value
        }
        Write-Host "请输入正整数，或输入 0 返回上一级。" -ForegroundColor Yellow
    }
}

function Test-StageNeedsParams([string]$StartStage, [bool]$Resume) {
    if ($Resume) {
        return $true
    }
    return $StartStage -in @("prepare", "dryrun", "stage1", "stage2", "scan", "propagate")
}

function Test-StageMayRunPrepare([string]$StartStage, [bool]$Resume) {
    if ($Resume) {
        return $true
    }
    return $StartStage -eq "prepare"
}

function Test-DirectoryHasDirectExt([string]$Dir, [string[]]$Exts) {
    foreach ($item in Get-ChildItem -LiteralPath $Dir -File -ErrorAction SilentlyContinue) {
        if ($Exts -contains $item.Extension.ToLowerInvariant()) {
            return $true
        }
    }
    return $false
}

function Test-DirectoryHasImageInput([string]$Dir) {
    $imageExts = @(".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if (Test-DirectoryHasDirectExt $Dir $imageExts) {
        return $true
    }
    foreach ($child in Get-ChildItem -LiteralPath $Dir -Directory -ErrorAction SilentlyContinue) {
        if (Test-DirectoryHasDirectExt $child.FullName $imageExts) {
            return $true
        }
    }
    return $false
}

function Get-InputSourceType([string]$Dir) {
    $videoExts = @(".mp4", ".avi", ".mov", ".mkv")
    if (Test-DirectoryHasDirectExt $Dir $videoExts) {
        return "video"
    }
    if (Test-DirectoryHasImageInput $Dir) {
        return "image"
    }
    return "video"
}

function Read-ChoiceValue([string]$PromptText, [string[]]$Allowed, [string]$DefaultValue) {
    while ($true) {
        $answer = Read-Host "$PromptText [$DefaultValue]，输入 0 返回上一级"
        if (Test-BackInput $answer) {
            return $null
        }
        if ([string]::IsNullOrWhiteSpace($answer)) {
            return $DefaultValue
        }
        $clean = $answer.Trim()
        if ($Allowed -contains $clean) {
            return $clean
        }
        Write-Host "输入无效，可选：$($Allowed -join ', ')；输入 0 返回上一级。" -ForegroundColor Yellow
    }
}

function Read-PrepareParams([string]$InputDir, [string]$StartStage, [bool]$Resume) {
    if (-not (Test-StageMayRunPrepare $StartStage $Resume)) {
        return @{}
    }

    $params = [ordered]@{}
    $sourceType = Get-InputSourceType $InputDir
    Write-Host "检测到素材类型：$sourceType" -ForegroundColor Cyan

    if ($sourceType -eq "image") {
        Write-Host "图片组织方式：1=sequence 子文件夹序列，2=flat-one 全部图片作为一组，3=flat-each 图片相互独立"
        $layoutChoice = Read-ChoiceValue "请选择图片组织方式 1/2/3" @("1", "2", "3") "2"
        if ($null -eq $layoutChoice) { return $null }
        if ($layoutChoice -eq "1") { $params.ImageLayout = "sequence" }
        elseif ($layoutChoice -eq "2") { $params.ImageLayout = "flat-one" }
        else { $params.ImageLayout = "flat-each" }

        if ($params.ImageLayout -eq "flat-each") {
            Write-Host "flat-each API 模式：1=shared 省 API，2=per-image 每张图独立调用"
            $apiModeChoice = Read-ChoiceValue "请选择 flat-each API 模式 1/2" @("1", "2") "1"
            if ($null -eq $apiModeChoice) { return $null }
            if ($apiModeChoice -eq "1") { $params.FlatEachApiMode = "shared" }
            else { $params.FlatEachApiMode = "per-image" }
        }
    }
    else {
        $cap = Read-TextValue "最长视频最大抽帧数，输入 none 表示不限制" "120"
        if ($null -eq $cap) { return $null }
        if ($cap.Trim().ToLowerInvariant() -in @("none", "no", "n", "unlimited")) {
            $params.NoFrameCap = $true
        }
        else {
            $capValue = 0
            if (-not [int]::TryParse($cap, [ref]$capValue) -or $capValue -le 0) {
                Write-Host "最大抽帧数无效，已使用默认 120。" -ForegroundColor Yellow
                $capValue = 120
            }
            $params.MaxFrames = $capValue
            $minFrames = Read-IntValue "短视频最小抽帧数" 12
            if ($null -eq $minFrames) { return $null }
            $params.MinFrames = $minFrames
        }
    }

    Write-Host "Prompt 生成方式：1=模型自动选目标，2=手动输入目标"
    $promptChoice = Read-ChoiceValue "请选择 Prompt 生成方式 1/2" @("1", "2") "2"
    if ($null -eq $promptChoice) { return $null }
    if ($promptChoice -eq "1") {
        $params.PromptMode = "auto"
        $targetCount = Read-IntValue "模型自动选择目标个数" 1
        if ($null -eq $targetCount) { return $null }
        $params.AutoTargetCount = $targetCount
        $representative = Read-TextValue "代表素材序号/video_id/source filename/random" "1"
        if ($null -eq $representative) { return $null }
        $params.AutoRepresentative = $representative
    }
    else {
        $params.PromptMode = "manual"
        while ($true) {
            $manual = Read-Host "请输入要分割的目标，可用分号分隔多个目标；输入 0 返回上一级"
            if (Test-BackInput $manual) { return $null }
            if (-not [string]::IsNullOrWhiteSpace($manual)) {
                $params.ManualPrompts = $manual
                break
            }
            Write-Host "目标不能为空。" -ForegroundColor Yellow
        }
    }

    return $params
}

function Read-StageParams([string]$StartStage, [bool]$Resume) {
    if (-not (Test-StageNeedsParams $StartStage $Resume)) {
        return @{}
    }

    $defaults = [ordered]@{
        BaseUrl = "https://coding.dashscope.aliyuncs.com/v1"
        Model = "qwen3.5-plus"
        Stage1Parallel = 1
        Stage1MaxSelectedFrames = 12
        Stage1ImageMaxSide = 960
        Stage1ImageQuality = 80
        Stage1ImageDetail = "auto"
        Stage2Parallel = 1
        Stage2Devices = "cuda:0"
        PropagateDevice = "cuda:0"
    }

    $useDefault = Read-YesNo "是否使用中等质量默认 stage 参数？" $true
    if ($null -eq $useDefault) {
        return $null
    }
    if ($useDefault) {
        return $defaults
    }

    $params = [ordered]@{}
    $params.BaseUrl = Read-TextValue "Base URL" $defaults.BaseUrl
    if ($null -eq $params.BaseUrl) { return $null }
    $params.Model = Read-TextValue "模型" $defaults.Model
    if ($null -eq $params.Model) { return $null }
    $params.Stage1Parallel = Read-IntValue "Stage 1 并发数" $defaults.Stage1Parallel
    if ($null -eq $params.Stage1Parallel) { return $null }
    $params.Stage1MaxSelectedFrames = Read-IntValue "Stage 1 每个视频最多送入模型的抽样帧数" $defaults.Stage1MaxSelectedFrames
    if ($null -eq $params.Stage1MaxSelectedFrames) { return $null }
    $params.Stage1ImageMaxSide = Read-IntValue "Stage 1 图片最长边" $defaults.Stage1ImageMaxSide
    if ($null -eq $params.Stage1ImageMaxSide) { return $null }
    $params.Stage1ImageQuality = Read-IntValue "Stage 1 JPEG 图片质量" $defaults.Stage1ImageQuality
    if ($null -eq $params.Stage1ImageQuality) { return $null }
    $params.Stage1ImageDetail = Read-TextValue "Stage 1 图片细节等级 low/high/auto" $defaults.Stage1ImageDetail
    if ($null -eq $params.Stage1ImageDetail) { return $null }
    $params.Stage2Parallel = Read-IntValue "Stage 2 SAM3-agent 并发数" $defaults.Stage2Parallel
    if ($null -eq $params.Stage2Parallel) { return $null }
    $params.Stage2Devices = Read-TextValue "Stage 2 使用设备" $defaults.Stage2Devices
    if ($null -eq $params.Stage2Devices) { return $null }
    $params.PropagateDevice = Read-TextValue "Mask propagation 使用设备" $defaults.PropagateDevice
    if ($null -eq $params.PropagateDevice) { return $null }
    return $params
}

function Get-ExistingApiKeyEnvName {
    foreach ($name in @("ARK_API_KEY", "OPENAI_API_KEY", "DASHSCOPE_API_KEY", "QWEN_API_KEY", "SAM3_AGENT_API_KEY")) {
        $value = [Environment]::GetEnvironmentVariable($name, "Process")
        if (-not [string]::IsNullOrWhiteSpace($value)) {
            return $name
        }
    }
    return $null
}

function Set-PipelineApiKey([string]$KeyText) {
    [Environment]::SetEnvironmentVariable("ARK_API_KEY", $KeyText, "Process")
    [Environment]::SetEnvironmentVariable("QWEN_API_KEY", $KeyText, "Process")
    [Environment]::SetEnvironmentVariable("SAM3_AGENT_API_KEY", $KeyText, "Process")
    [Environment]::SetEnvironmentVariable("DASHSCOPE_API_KEY", $KeyText, "Process")
    [Environment]::SetEnvironmentVariable("SAM3_ACCEPT_EXISTING_API_KEY", "1", "Process")
    $env:ARK_API_KEY = $KeyText
    $env:QWEN_API_KEY = $KeyText
    $env:SAM3_AGENT_API_KEY = $KeyText
    $env:DASHSCOPE_API_KEY = $KeyText
    $env:SAM3_ACCEPT_EXISTING_API_KEY = "1"
}

function Test-StageNeedsApiKey([string]$StartStage, [bool]$Resume) {
    if ($Resume) {
        return $true
    }
    return $StartStage -in @("prepare", "dryrun", "stage1", "stage2")
}

function Ensure-ApiKeyForPipeline([string]$StartStage, [bool]$Resume) {
    if (-not (Test-StageNeedsApiKey $StartStage $Resume)) {
        return $true
    }

    $existingName = Get-ExistingApiKeyEnvName
    if ($existingName) {
        $useExisting = Read-YesNo "检测到当前窗口已有 $existingName，是否直接使用？" $true
        if ($null -eq $useExisting) {
            return $false
        }
        if ($useExisting) {
            $existingValue = [Environment]::GetEnvironmentVariable($existingName, "Process")
            Set-PipelineApiKey $existingValue
            Write-Host "已使用当前窗口中的 API key。" -ForegroundColor Green
            return $true
        }
    }

    while ($true) {
        Write-Host "请输入 Qwen/OpenAI-compatible API key。为避免 Windows 控制台隐藏输入卡住，此处会显示输入内容；不会写入文件。输入 0 返回上一级。" -ForegroundColor Cyan
        $key = Read-Host "API key"
        if (Test-BackInput $key) {
            return $false
        }
        if ([string]::IsNullOrWhiteSpace($key)) {
            Write-Host "API key 为空，请重新输入；输入 0 返回上一级。" -ForegroundColor Yellow
            continue
        }
        Set-PipelineApiKey $key
        Write-Host "API key 已接收，继续执行。" -ForegroundColor Green
        return $true
    }
}

function Ensure-CoreFiles {
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        throw "找不到 Python 环境：$Python"
    }
    if (-not (Test-Path -LiteralPath $Pipeline -PathType Leaf)) {
        throw "找不到一条龙脚本：$Pipeline"
    }
}

function Invoke-Pipeline {
    param(
        [Parameter(Mandatory = $true)]
        [string]$InputDir,
        [string]$StartStage = "prepare",
        [switch]$Resume,
        [switch]$Overwrite
    )

    Ensure-CoreFiles
    Push-Location $RepoRoot
    try {
        $prepareParams = Read-PrepareParams $InputDir $StartStage $Resume.IsPresent
        if ($null -eq $prepareParams) {
            return $CancelExitCode
        }

        $stageParams = Read-StageParams $StartStage $Resume.IsPresent
        if ($null -eq $stageParams) {
            return $CancelExitCode
        }

        if (-not (Ensure-ApiKeyForPipeline $StartStage $Resume.IsPresent)) {
            return $CancelExitCode
        }

        $cmdArgs = @("-u", $Pipeline, $InputDir)
        if ($Resume) {
            $cmdArgs += "--resume"
        } else {
            $cmdArgs += @("--start-stage", $StartStage)
        }
        if ($Overwrite) {
            $cmdArgs += "--overwrite"
        }
        $cmdArgs += @("--accept-existing-api-key", "--auto-continue-after-dryrun")
        if ($stageParams.Count -gt 0) {
            $cmdArgs += @(
                "--base-url", $stageParams.BaseUrl,
                "--model", $stageParams.Model,
                "--stage1-parallel", [string]$stageParams.Stage1Parallel,
                "--stage1-max-selected-frames", [string]$stageParams.Stage1MaxSelectedFrames,
                "--stage1-image-max-side", [string]$stageParams.Stage1ImageMaxSide,
                "--stage1-image-quality", [string]$stageParams.Stage1ImageQuality,
                "--stage1-image-detail", $stageParams.Stage1ImageDetail,
                "--stage2-parallel", [string]$stageParams.Stage2Parallel,
                "--stage2-devices", $stageParams.Stage2Devices,
                "--propagate-device", $stageParams.PropagateDevice
            )
        }
        if ($prepareParams.Count -gt 0) {
            if ($prepareParams.ImageLayout) {
                $cmdArgs += @("--image-layout", $prepareParams.ImageLayout)
            }
            if ($prepareParams.FlatEachApiMode) {
                $cmdArgs += @("--flat-each-api-mode", $prepareParams.FlatEachApiMode)
            }
            if ($prepareParams.NoFrameCap) {
                $cmdArgs += "--prepare-no-frame-cap"
            }
            elseif ($prepareParams.MaxFrames) {
                $cmdArgs += @("--prepare-max-frames", [string]$prepareParams.MaxFrames)
                if ($prepareParams.MinFrames) {
                    $cmdArgs += @("--prepare-min-frames", [string]$prepareParams.MinFrames)
                }
            }
            if ($prepareParams.PromptMode) {
                $cmdArgs += @("--prompt-mode", $prepareParams.PromptMode)
            }
            if ($prepareParams.ManualPrompts) {
                $cmdArgs += @("--manual-prompts", $prepareParams.ManualPrompts)
            }
            if ($prepareParams.AutoTargetCount) {
                $cmdArgs += @("--auto-target-count", [string]$prepareParams.AutoTargetCount)
            }
            if ($prepareParams.AutoRepresentative) {
                $cmdArgs += @("--auto-representative", $prepareParams.AutoRepresentative)
            }
        }

        Write-Host ""
        Write-Host "即将运行：" -ForegroundColor Cyan
        Write-Host "  $Python $($cmdArgs -join ' ')" -ForegroundColor DarkGray
        Write-Host "正在启动 Python 子流程；首次环境检查通常需要 5-20 秒，请等待输出..." -ForegroundColor Yellow
        $launcherLogRoot = Join-Path $OutputRoot "_launcher_logs"
        New-Item -ItemType Directory -Force -Path $launcherLogRoot | Out-Null
        $logStamp = Get-Date -Format "yyyyMMdd_HHmmss"
        $logPath = Join-Path $launcherLogRoot "pipeline_$logStamp.log"
        Write-Host "子流程日志：$logPath" -ForegroundColor DarkGray
        Write-Host ""

        $previousErrorActionPreference = $ErrorActionPreference
        try {
            # Windows PowerShell may convert native stderr lines into ErrorRecord objects when
            # $ErrorActionPreference is Stop. Keep the child process stream intact so Python
            # tracebacks are not truncated at the first "Traceback..." line.
            $ErrorActionPreference = "Continue"
            & $Python @cmdArgs 2>&1 | ForEach-Object {
                $ansiPattern = [string]([char]27) + "\[[0-9;]*[A-Za-z]"
                if ($_ -is [System.Management.Automation.ErrorRecord]) {
                    $line = $_.ToString() -replace $ansiPattern, ""
                }
                else {
                    $line = $_.ToString() -replace $ansiPattern, ""
                }
                Add-Content -LiteralPath $logPath -Value $line -Encoding UTF8
                Write-Host $line
            }
            $code = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $previousErrorActionPreference
        }
        if ($null -eq $code) {
            $code = 1
        }
        Write-Host ""
        if ($code -eq 0) {
            Write-Host "运行完成。" -ForegroundColor Green
        }
        elseif ($code -eq $CancelExitCode) {
            Write-Host "已取消当前流程，返回菜单。" -ForegroundColor Yellow
        }
        else {
            Write-Host "运行失败，退出码：$code" -ForegroundColor Red
        }
        return $code
    } finally {
        Pop-Location
    }
}

function Invoke-EnvCheck {
    Ensure-CoreFiles
    Push-Location $RepoRoot
    try {
        $code = @"
import sys
print("python:", sys.executable)
for name in ["_socket", "_ctypes", "torch", "cv2", "openai", "pycocotools", "matplotlib", "iopath", "ftfy", "regex", "einops", "decord", "psutil", "sam3"]:
    __import__(name)
    print("import", name, "ok")
import torch
print("cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
"@
        & $Python -c $code
        return $LASTEXITCODE
    } finally {
        Pop-Location
    }
}

function Open-PathIfExists([string]$PathText) {
    if (Test-Path -LiteralPath $PathText) {
        Start-Process -FilePath $PathText
    }
    else {
        Write-Host "路径不存在：$PathText" -ForegroundColor Yellow
    }
}

function Show-Menu {
    while ($true) {
        Write-Header
        Write-Host " 1. 新建实验：从原始视频/图片开始跑完整流程" -ForegroundColor Cyan
        Write-Host " 2. 继续实验：从第一个未完成阶段继续"
        Write-Host " 3. 指定阶段重跑：prepare/dryrun/stage1/stage2/scan/propagate/combine"
        Write-Host " 4. 只重新生成彩色 combine 输出"
        Write-Host " 5. 环境检查"
        Write-Host " 6. 打开 output 输出目录"
        Write-Host " 7. 打开完整使用流程文档"
        Write-Host " 0. 退出"
        Write-Host ""
        Write-Host "提示：需要返回上一级时输入 0，也可输入 back/q。" -ForegroundColor DarkGray
        Write-Host ""
        $choice = Read-Host "请选择 [0-7]"
        if ($null -eq $choice) {
            return
        }
        $choiceText = $choice.Trim()
        if ([string]::IsNullOrWhiteSpace($choiceText)) {
            continue
        }

        try {
            switch ($choiceText) {
                "1" {
                    $inputDir = Read-ExistingFolder "请输入原始视频/图片文件夹路径"
                    if ($null -eq $inputDir) { continue }
                    $overwrite = Read-YesNo "是否允许覆盖已有同名批次输出？" $true
                    if ($null -eq $overwrite) { continue }
                    $code = Invoke-Pipeline -InputDir $inputDir -StartStage "prepare" -Overwrite:$overwrite
                    if ($code -eq $CancelExitCode) { continue }
                    Pause-Menu
                }
                "2" {
                    $inputDir = Read-ExistingFolder "请输入原始视频/图片文件夹路径"
                    if ($null -eq $inputDir) { continue }
                    $code = Invoke-Pipeline -InputDir $inputDir -Resume
                    if ($code -eq $CancelExitCode) { continue }
                    Pause-Menu
                }
                "3" {
                    $inputDir = Read-ExistingFolder "请输入原始视频/图片文件夹路径"
                    if ($null -eq $inputDir) { continue }
                    Write-Host "可选阶段：prepare, dryrun, stage1, stage2, scan, propagate, combine"
                    $stage = Read-Host "请输入 start-stage，输入 0 返回上一级"
                    if (Test-BackInput $stage) { continue }
                    if ($stage -notin @("prepare", "dryrun", "stage1", "stage2", "scan", "propagate", "combine")) {
                        Write-Host "阶段名无效。" -ForegroundColor Yellow
                    }
                    else {
                        $overwrite = Read-YesNo "是否覆盖该阶段已有输出？" $true
                        if ($null -eq $overwrite) { continue }
                        $code = Invoke-Pipeline -InputDir $inputDir -StartStage $stage -Overwrite:$overwrite
                        if ($code -eq $CancelExitCode) { continue }
                    }
                    Pause-Menu
                }
                "4" {
                    $inputDir = Read-ExistingFolder "请输入原始视频/图片文件夹路径"
                    if ($null -eq $inputDir) { continue }
                    $code = Invoke-Pipeline -InputDir $inputDir -StartStage "combine" -Overwrite
                    if ($code -eq $CancelExitCode) { continue }
                    Pause-Menu
                }
                "5" {
                    $null = Invoke-EnvCheck
                    Pause-Menu
                }
                "6" {
                    Open-PathIfExists $OutputRoot
                    Pause-Menu
                }
                "7" {
                    Open-PathIfExists $Manual
                    Pause-Menu
                }
                "0" {
                    return
                }
                default {
                    Write-Host "无效选择。" -ForegroundColor Yellow
                    Pause-Menu
                }
            }
        } catch {
            Write-Host ""
            Write-Host "发生错误：$($_.Exception.Message)" -ForegroundColor Red
            Pause-Menu
        }
    }
}

if ($SourceDir) {
    Write-Header
    $inputDir = Normalize-InputPath $SourceDir
    if (-not (Test-Path -LiteralPath $inputDir -PathType Container)) {
        throw "拖入的路径不是有效文件夹：$inputDir"
    }
    $overwrite = Read-YesNo "检测到拖入文件夹。是否直接按新实验运行并覆盖同名输出？" $true
    if ($null -eq $overwrite) {
        Write-Host "已取消。" -ForegroundColor Yellow
    }
    else {
        $null = Invoke-Pipeline -InputDir (Resolve-Path -LiteralPath $inputDir).Path -StartStage "prepare" -Overwrite:$overwrite
    }
    Write-Host ""
    Read-Host "按 Enter 关闭窗口"
} else {
    Show-Menu
}



