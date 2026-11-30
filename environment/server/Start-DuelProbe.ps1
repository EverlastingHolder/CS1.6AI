$ErrorActionPreference = 'Stop'

$projectPath = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$runtimePath = Join-Path $projectPath 'work/cs16'
$serverPath = Join-Path $runtimePath 'server'
$gamePath = Join-Path $serverPath 'cstrike'
$amxxPath = Join-Path $gamePath 'addons/amxmodx'
$compilerPath = Join-Path $amxxPath 'scripting'

if (Get-NetUDPEndpoint -LocalPort 27015 -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalAddress -eq '127.0.0.1' }) {
    throw 'UDP port 27015 is already in use. Stop the existing CS 1.6 server before starting the probe.'
}

# The legacy compiler resolves its inputs more reliably from the project root.
$probeDirectory = 'environment/server'
$compiledProbe = 'work/duel_probe.amxx'
Push-Location -LiteralPath $projectPath
try {
    & (Join-Path $compilerPath 'amxxpc.exe') "$probeDirectory/duel_probe.sma" `
        '-iwork/cs16/server/cstrike/addons/amxmodx/scripting/include' "-o$compiledProbe" | Out-Host
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $compiledProbe -PathType Leaf)) {
        throw 'Could not compile duel_probe.sma.'
    }
    Copy-Item -LiteralPath $compiledProbe -Destination (Join-Path $amxxPath 'plugins')
} finally {
    Pop-Location
}

Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'duel_probe.cfg') -Destination $gamePath
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'duel_positions.cfg') -Destination $gamePath
Set-Content -LiteralPath (Join-Path $amxxPath 'configs/plugins-duel-probe.ini') -Value 'duel_probe.amxx' -Encoding ascii

$serverArgs = @(
    '-console', '-game', 'cstrike', '-nomaster', '-condebug', '-port', '27015',
    '+ip', '127.0.0.1', '+sv_lan', '1', '+maxplayers', '8',
    '+servercfgfile', 'duel_probe.cfg', '+map', 'de_dust2'
)
Start-Process -FilePath (Join-Path $serverPath 'hlds.exe') -WorkingDirectory $serverPath `
    -ArgumentList $serverArgs -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $runtimePath 'duel-stdout.txt') `
    -RedirectStandardError (Join-Path $runtimePath 'duel-stderr.txt')
