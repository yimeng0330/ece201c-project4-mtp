[CmdletBinding()]
param(
    [Parameter(Mandatory)] [ValidateScript({ $_ -gt 0 })] [int] $Batch,
    [Parameter(Mandatory)] [ValidateScript({ $_ -gt 0 })] [int] $PromptTokens,
    [ValidateSet('AR', 'MTP', 'Pair')] [string] $Mode = 'Pair',
    [ValidateScript({ $_ -ge 0 })] [int] $Depth = 3,
    [ValidateRange(0, 1)] [double] $Acceptance = 0.8,
    [ValidateScript({ $_ -ge 0 })] [double] $ArSeconds = 0,
    [switch] $PeakMemory,
    [string] $Repo = $PSScriptRoot
)

$ErrorActionPreference = 'Stop'
$invariant = [Globalization.CultureInfo]::InvariantCulture
$repoPath = (Resolve-Path -LiteralPath $Repo).Path
$outputTokens = 128
$sequenceLength = $PromptTokens + $outputTokens
$pythonPath = if ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT) {
    '.venv/Scripts/python.exe'
} else {
    '.venv/bin/python'
}
$python = Join-Path $repoPath $pythonPath
$hardware = Join-Path $repoPath 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml'
$template = Join-Path $repoPath 'mimo_ar_b32_s2048_o128.yaml'
$studyRoot = Join-Path $repoPath 'case-study-results-v2'
$caseName = "b${Batch}_s${PromptTokens}_o${outputTokens}"
$caseDir = Join-Path $studyRoot $caseName
$caseYaml = Join-Path $caseDir "mimo_ar_$caseName.yaml"

$config = Get-Content -Raw -LiteralPath $template
if ($config -match '(?m)^\s*verify_query_tokens\s*:\s*(?!1(?:\s|$))\d+') {
    throw 'Use the AR model YAML as the template. The optional verify_query_tokens setting must be 1.'
}
$config = $config -replace '(?m)^(  global_batch_size:)\s*\d+', "`$1 $Batch"
$config = $config -replace '(?m)^(  seq_len:)\s*\d+', "`$1 $sequenceLength"
$config = $config -replace '(?m)^(  decode_len:)\s*\d+', "`$1 $outputTokens"
New-Item -Path $caseDir -ItemType Directory -Force | Out-Null
[IO.File]::WriteAllText($caseYaml, $config, [Text.UTF8Encoding]::new($false))

function Invoke-Simulation {
    param([string] $RunDir, [string] $EntryPoint, [string[]] $ExtraArgs)

    New-Item -Path $RunDir -ItemType Directory -Force | Out-Null
    $log = Join-Path $RunDir 'terminal.log'
    $runner = Join-Path $repoPath $EntryPoint
    Write-Host "Running $caseName / $(Split-Path -Leaf $RunDir)"
    Push-Location -LiteralPath $RunDir
    try {
        # The simulator uses fixed relative report names. Isolate each run.
        $ErrorActionPreference = 'Continue'
        & $python -B -X utf8 $runner --hardware_config $hardware --model_config $caseYaml @ExtraArgs > $log 2>&1
        if ($LASTEXITCODE -ne 0) { throw "Simulation failed. Open $log" }
    }
    finally { Pop-Location }
    Write-Host "Log: $log"
}

function Read-DecodeTime {
    param([string] $Log, [string] $Pattern)

    $match = Select-String -LiteralPath $Log -Pattern $Pattern | Select-Object -Last 1
    if (!$match) { throw "Decode time was missing from $Log" }
    return [double]::Parse($match.Matches[0].Groups[1].Value, $invariant)
}

function Show-StudyResult {
    param([string] $Method, [double] $Seconds, [string] $MemoryReport)

    $latency = $Seconds * 1000 / $outputTokens
    $throughput = $Batch * $outputTokens / $Seconds
    Write-Host ('{0}: {1:F4} s decode, {2:F3} ms/token, {3:F0} tokens/s (entire batch)' -f $Method, $Seconds, $latency, $throughput)
    if ($MemoryReport) {
        if (!(Test-Path -LiteralPath $MemoryReport -PathType Leaf)) {
            throw "Expected memory report at $MemoryReport"
        }
        Get-Content -LiteralPath $MemoryReport | Write-Host
    }
}

if ($Mode -in 'AR', 'Pair') {
    $arDir = Join-Path $caseDir 'ar'
    Invoke-Simulation -RunDir $arDir -EntryPoint 'run_perf.py' -ExtraArgs @()
    $ArSeconds = Read-DecodeTime (Join-Path $arDir 'terminal.log') 'total interpolated decode time:\s*([0-9.]+)s'
    Show-StudyResult -Method 'AR' -Seconds $ArSeconds -MemoryReport (Join-Path $arDir 'output/LLM/memory-summary/memory_capacity_comparison.txt')
}

if ($Mode -in 'MTP', 'Pair') {
    $p = $Acceptance.ToString('0.###', $invariant)
    $mtpName = "mtp_d${Depth}_p$p"
    if ($PeakMemory) { $mtpName += '_mem' }
    $mtpDir = Join-Path $caseDir $mtpName
    $options = @('--num_guesses', "$Depth", '--acceptance_probability', $p, '--full-decode')
    if ($ArSeconds -gt 0) { $options += @('--ar-decode-seconds', $ArSeconds.ToString($invariant)) }
    if ($PeakMemory) { $options += '--peak-memory' }
    Invoke-Simulation -RunDir $mtpDir -EntryPoint 'mtp_round.py' -ExtraArgs $options
    $mtpLog = Join-Path $mtpDir 'terminal.log'
    $mtpSeconds = Read-DecodeTime $mtpLog 'Expected MTP decode time:\s*([0-9.]+)\s*s'
    $memoryReport = ''
    if ($PeakMemory) { $memoryReport = Join-Path $mtpDir 'memory-summary/memory_capacity_comparison.txt' }
    Show-StudyResult -Method "MTP D=$Depth p=$p" -Seconds $mtpSeconds -MemoryReport $memoryReport
    Select-String -LiteralPath $mtpLog -Pattern 'Decode speedup over AR:' | ForEach-Object { Write-Host $_.Line }
}
