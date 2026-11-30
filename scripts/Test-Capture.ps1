[CmdletBinding()]
param([Parameter(Mandatory)][string]$GamePath, [ValidateRange(1,100000)][int]$Frames=100, [switch]$VerifyPixels, [string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $root 'work/v2/capture' }
$game = (Resolve-Path -LiteralPath $GamePath).ProviderPath
if (Get-Process -Name hl -ErrorAction SilentlyContinue) { throw 'Close the existing game client.' }
$output = (Resolve-Path -LiteralPath $OutputDirectory).ProviderPath
foreach ($name in 'backbuffer32.dll', 'backbuffer-bench32.exe', 'capture-receiver.exe', 'hip-smoke.exe') {
    if (-not (Test-Path -LiteralPath (Join-Path $output $name) -PathType Leaf)) {
        throw "Missing $name. Run Build-Capture.ps1 first."
    }
}

$server = $null
$originalTemp = $env:TEMP
$originalTmp = $env:TMP
try {
    # Steam's game startup needs a writable temp directory in the invoking session.
    $env:TEMP = (New-Item -ItemType Directory -Force -Path (Join-Path $root 'work/v2/tmp')).FullName
    $env:TMP = $env:TEMP
    if (-not (Get-NetUDPEndpoint -LocalPort 27033 -ErrorAction SilentlyContinue)) {
        $server = & (Join-Path $root 'environment/server/Start-Counterstrafe.ps1') -AimTraining
        $deadline = [DateTime]::UtcNow.AddSeconds(15)
        while (-not (Get-NetUDPEndpoint -LocalAddress 127.0.0.1 -LocalPort 27033 -OwningProcess $server.Id -ErrorAction SilentlyContinue)) {
            if ($server.HasExited -or [DateTime]::UtcNow -ge $deadline) {
                throw 'Aim-hall server not ready. See work/cs16/counterstrafe-27033/stdout.txt and stderr.txt.'
            }
            Start-Sleep -Milliseconds 100
        }
    }
    $arguments = @((Join-Path $output 'backbuffer-bench32.exe'), $game, "$Frames")
    if ($VerifyPixels) { $arguments += '--verify-pixels' }
    & (Join-Path $output 'hip-smoke.exe') @arguments
    if ($LASTEXITCODE -ne 0) { throw 'Capture smoke failed.' }
} finally {
    $env:TEMP = $originalTemp
    $env:TMP = $originalTmp
    if ($server) {
        if (-not $server.HasExited) { Stop-Process -InputObject $server -Force }
        $server.WaitForExit()
        $server.Dispose()
    }
}
