[CmdletBinding()]
param([Parameter(Mandatory)][string]$GamePath, [ValidateRange(1,100000)][int]$Frames=100, [switch]$VerifyPixels, [string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $root 'work/v2/capture' }
$game = (Resolve-Path -LiteralPath $GamePath).ProviderPath
if (Get-Process -Name hl -ErrorAction SilentlyContinue) { throw 'Close the existing game client.' }
if (-not (Get-NetUDPEndpoint -LocalPort 27033 -ErrorAction SilentlyContinue)) {
    & (Join-Path $root 'environment/server/Start-Counterstrafe.ps1') -AimTraining
    $deadline = [DateTime]::UtcNow.AddSeconds(15)
    while (-not (Get-NetUDPEndpoint -LocalPort 27033 -ErrorAction SilentlyContinue) -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 100 }
}
if (-not (Get-NetUDPEndpoint -LocalPort 27033 -ErrorAction SilentlyContinue)) { throw 'Aim-hall server not ready.' }
$arguments = @((Join-Path $OutputDirectory 'backbuffer-bench32.exe'),$game,"$Frames")
if ($VerifyPixels) { $arguments += '--verify-pixels' }
& (Join-Path $OutputDirectory 'hip-smoke.exe') @arguments
if ($LASTEXITCODE -ne 0) { throw 'Capture smoke failed.' }
