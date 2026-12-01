[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)][int]$GamePort = 27035,
    [ValidateRange(5, 120)][int]$TimeoutSeconds = 30
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$serverRoot = Join-Path $root 'work/cs16/server'
$gameRoot = Join-Path $serverRoot 'cstrike'
$amxxRoot = Join-Path $gameRoot 'addons/amxmodx'
$compiler = Join-Path $amxxRoot 'scripting/amxxpc.exe'
$serverExe = Join-Path $serverRoot 'hlds.exe'
$mapSource = Join-Path $root 'environment/server/карты/cs_counterstrafe.bsp'
$instanceName = "training-composition-$GamePort"
$instanceRoot = Join-Path $root "work/cs16/$instanceName"
$configName = "training_composition_$GamePort.cfg"
$configRootName = "configs_training_composition_$GamePort"
$configRoot = Join-Path $gameRoot $configRootName
$pluginName = "$instanceName-probe.amxx"
$pluginPath = Join-Path $amxxRoot "plugins/$pluginName"
$probeOutput = Join-Path $root "work/v2/m14_review/$pluginName"
$stdout = Join-Path $instanceRoot 'stdout.txt'
$stderr = Join-Path $instanceRoot 'stderr.txt'
$server = $null

foreach ($required in $compiler, $serverExe, $mapSource) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required file missing: $required"
    }
}

$udpProbe = [Net.Sockets.UdpClient]::new([Net.Sockets.AddressFamily]::InterNetwork)
try {
    $udpProbe.Client.ExclusiveAddressUse = $true
    $udpProbe.Client.Bind([Net.IPEndPoint]::new([Net.IPAddress]::Loopback, $GamePort))
} catch {
    throw "UDP port $GamePort is unavailable on 127.0.0.1: $($_.Exception.Message)"
} finally {
    $udpProbe.Dispose()
}

$null = New-Item -ItemType Directory -Force -Path $instanceRoot, $configRoot, (Split-Path -Parent $probeOutput)
Push-Location -LiteralPath $root
try {
    & $compiler 'environment/server/training_composition_probe.sma' `
        '-iwork/cs16/server/cstrike/addons/amxmodx/scripting/include' `
        '-ienvironment/server' "-o$probeOutput" | Out-Host
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $probeOutput -PathType Leaf)) {
        throw 'Could not compile training_composition_probe.sma.'
    }
} finally {
    Pop-Location
}

Copy-Item -LiteralPath $probeOutput -Destination $pluginPath -Force
Set-Content -LiteralPath (Join-Path $configRoot 'core.ini') -Encoding ascii -Value @(
    "amxx_configsdir $configRootName"
    "amxx_plugins $configRootName/plugins.ini"
)
Set-Content -LiteralPath (Join-Path $configRoot 'plugins.ini') -Encoding ascii -Value $pluginName
Set-Content -LiteralPath (Join-Path $configRoot 'amxx.cfg') -Encoding ascii -Value '// Settings are in the server config.'
Set-Content -LiteralPath (Join-Path $gameRoot $configName) -Encoding ascii -Value @(
    'hostname "CS 1.6 Training Composition Probe"'
    'mp_freezetime 0'
    'mp_autokick 0'
    'mp_autoteambalance 0'
    'mp_limitteams 0'
    'mp_round_infinite 1'
    'mp_roundrespawn_time -1'
    'bot_quota 0'
    'mp_auto_join_team 1'
    'humans_join_team ct'
    'mp_timelimit 0'
)
$installedMap = Join-Path $gameRoot 'maps/cs_counterstrafe.bsp'
if (-not (Test-Path -LiteralPath $installedMap -PathType Leaf) -or
    (Get-FileHash -LiteralPath $installedMap).Hash -ne (Get-FileHash -LiteralPath $mapSource).Hash) {
    Copy-Item -LiteralPath $mapSource -Destination $installedMap -Force
}

$serverArgs = @(
    '-console', '-game', 'cstrike', '-nomaster', '-port', "$GamePort"
    '+ip', '127.0.0.1', '+sv_lan', '1', '+maxplayers', '2'
    '+localinfo', 'amxx_cfg', "$configRootName/core.ini"
    '+servercfgfile', $configName
    '+map', 'cs_counterstrafe'
)
$server = Start-Process -FilePath $serverExe -WorkingDirectory $serverRoot `
    -ArgumentList $serverArgs -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr

try {
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        $server.Refresh()
        if ($server.HasExited) { throw "Composition probe server exited: $($server.ExitCode). See $stdout and $stderr." }
        if (Test-Path -LiteralPath $stdout) {
            $log = Get-Content -LiteralPath $stdout -Raw
            if ($log -match '\[AMXX\] Plugin says: ([^\r\n]+)') {
                throw "Composition probe failed: $($Matches[1]). See $stdout."
            }
            if ($log -match '\[training_composition_probe\] PASS \((\d+) assertions\)') {
                Write-Output "Training composition probe PASS ($($Matches[1]) assertions)"
                return
            }
        }
        Start-Sleep -Milliseconds 100
    }
    throw "Composition probe did not report PASS within $TimeoutSeconds seconds. See $stdout and $stderr."
} finally {
    if ($server) {
        $server.Refresh()
        if (-not $server.HasExited) { Stop-Process -InputObject $server -Force }
        $server.WaitForExit()
        $server.Dispose()
    }
}
