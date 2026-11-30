[CmdletBinding()]
param(
    [string]$GamePath = (Join-Path ${env:ProgramFiles(x86)} 'Steam/steamapps/common/Half-Life/hl.exe'),
    [string]$OutputDirectory,
    [switch]$Build,
    [switch]$AimPolicy
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) {
    $OutputDirectory = if ($AimPolicy) { Join-Path $project 'work/cs16/aim-policy-backbuffer' }
        else { Join-Path $project 'work/cs16/cnn-backbuffer-probe' }
}
$output = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
$benchmark = Join-Path $output 'backbuffer-bench32.exe'
$model = if ($AimPolicy) { 'aim-policy-720.onnx' } else { 'aim-cnn-720.onnx' }
$requiredFiles = @('backbuffer-bench32.exe', 'backbuffer32.dll', 'duel-vision.exe', $model,
    'onnxruntime.dll', 'onnxruntime_providers_shared.dll', 'DirectML.dll')
$missing = $requiredFiles | Where-Object { -not (Test-Path -LiteralPath (Join-Path $output $_) -PathType Leaf) }
if ($Build -or $missing) {
    & (Join-Path $PSScriptRoot 'Build-CnnBackbufferProbe.ps1') -OutputDirectory $output -AimPolicy:$AimPolicy
}
$game = (Resolve-Path -LiteralPath $GamePath).ProviderPath
if (Get-Process -Name hl -ErrorAction SilentlyContinue) {
    throw 'Close the existing CS client before starting the dedicated benchmark client.'
}

$port = 27033
$listener = Get-NetUDPEndpoint -LocalPort $port -ErrorAction SilentlyContinue
if (-not $listener) {
    $serverScript = Join-Path $project 'сервер/Start-Counterstrafe.ps1'
    & $serverScript -AimTraining
    $deadline = [DateTime]::UtcNow.AddSeconds(8)
    do {
        Start-Sleep -Milliseconds 100
        $listener = Get-NetUDPEndpoint -LocalPort $port -ErrorAction SilentlyContinue
    } until ($listener -or [DateTime]::UtcNow -ge $deadline)
}
if (-not $listener -or @($listener | Where-Object {
    (Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue).ProcessName -eq 'hlds'
}).Count -eq 0) {
    throw 'The local CS server is unavailable on UDP 27033.'
}

# GoldSrc loads libcef at startup. Its temporary files need a writable path
# even when the launcher uses a low-integrity token. Only this process tree
# inherits the replacement TEMP/TMP values.
$scratch = (New-Item -ItemType Directory -Path (Join-Path $output 'temp') -Force).FullName
$startup = [Diagnostics.ProcessStartInfo]::new()
$startup.FileName = $benchmark
$startup.WorkingDirectory = $output
$startup.UseShellExecute = $false
$startup.ArgumentList.Add($game)
$startup.ArgumentList.Add($(if ($AimPolicy) { '--aim' } else { '--cnn' }))
$startup.Environment['TEMP'] = $scratch
$startup.Environment['TMP'] = $scratch

$started = [DateTime]::UtcNow
$run = [Diagnostics.Process]::Start($startup)
try {
    $run.WaitForExit()
    if ($run.ExitCode -ne 0) { throw "CS backbuffer run exited with code $($run.ExitCode)." }
} finally {
    $run.Dispose()
}
$reportName = if ($AimPolicy) { 'backbuffer_aim_report.json' } else { 'backbuffer_cnn_report.json' }
$reportPath = Join-Path $output $reportName
$reportFile = Get-Item -LiteralPath $reportPath
if ($reportFile.LastWriteTimeUtc -lt $started) { throw 'The benchmark did not write a new report.' }
$report = Get-Content -Raw -LiteralPath $reportPath | ConvertFrom-Json
if ($AimPolicy) {
    if ($report.mode -ne 'cs_opengl_backbuffer_to_directml_aim_policy' -or $report.attempts.Count -ne 8) {
        throw 'The report does not contain eight completed aim attempts.'
    }
    $report
    return
}
if ($report.mode -ne 'cs_opengl_backbuffer_to_directml_cnn' -or $report.cnn_frames -le 0) {
    throw 'The benchmark report does not contain completed CNN inference.'
}
$report | Select-Object -Property * -ExcludeProperty features_last
