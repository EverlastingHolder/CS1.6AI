param(
    [ValidateRange(1, 65535)]
    [int]$GamePort = 27017,
    [ValidateRange(1, 65535)]
    [int]$BridgePort = 27016,
    [string]$LogDirectory = 'work/cs16',
    [ValidatePattern('^[A-Za-z0-9_-]+$')]
    [string]$Map = 'de_dust2',
    [string]$PositionsFile,
    [string]$SavedTargetsFile,
    [switch]$MapSpawns,
    [switch]$AimOnly,
    [switch]$AimShooting,
    [switch]$AimMovement,
    [switch]$ReadyWeapons,
    [switch]$VisionAgent,
    [switch]$VisionMovingDrill,
    [ValidateRange(1, 30)]
    [int]$VisionRoundSeconds,
    [ValidateRange(1, 30)]
    [int]$DuelRoundSeconds,
    [switch]$HumanOpponent,
    [ValidateSet('Easy', 'Expert')]
    [string]$OpponentDifficulty,
    [switch]$MovingTarget,
    [switch]$AimOpponentFire,
    [switch]$RecordTargets,
    [switch]$SavedTargets,
    [switch]$OpponentCeasefire,
    [switch]$AgentCeasefire,
    [switch]$TraceSight,
    [switch]$TraceShotClock,
    [switch]$TraceWeaponReady,
    [switch]$Quiet,
    [ValidateRange(0, 1000)]
    [int]$FramePauseMicroseconds,
    [ValidateRange(1, [int]::MaxValue)]
    [int]$TimeScale = 1
)

$ErrorActionPreference = 'Stop'

if ($TraceShotClock -and (-not $TraceSight -or -not $PSBoundParameters.ContainsKey('FramePauseMicroseconds'))) {
    throw '-TraceShotClock requires -TraceSight and the frame launcher (-FramePauseMicroseconds).'
}
if ($TraceWeaponReady -and (-not $TraceShotClock -or -not $AimShooting)) {
    throw '-TraceWeaponReady requires -TraceShotClock and -AimShooting.'
}

$projectPath = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$runtimePath = Join-Path $projectPath 'work/cs16'
$serverPath = Join-Path $runtimePath 'server'
$gamePath = Join-Path $serverPath 'cstrike'
$amxxPath = Join-Path $gamePath 'addons/amxmodx'
$compilerPath = Join-Path $amxxPath 'scripting'
$instancePath = Join-Path $runtimePath "instances/game-$GamePort"
$pluginName = "duel_bridge_$GamePort.amxx"
$configName = "duel_bridge_$GamePort.cfg"
$positionsName = "duel_positions_$GamePort.cfg"
$amxxConfigName = "configs-duel-bridge-$GamePort"

if ($AimOnly -and $MapSpawns) {
    throw 'AimOnly requires fixed positions. Remove -MapSpawns.'
}
if ($MovingTarget -and -not $AimOnly) {
    throw '-MovingTarget requires -AimOnly.'
}
if ($AimShooting -and -not $AimOnly) {
    throw '-AimShooting requires -AimOnly.'
}
if ($AimMovement -and (-not $AimOnly -or -not $AimShooting)) {
    throw '-AimMovement requires -AimOnly and -AimShooting.'
}
if ($ReadyWeapons -and (-not $AimMovement -or -not $AimShooting)) {
    throw '-ReadyWeapons requires -AimMovement and -AimShooting.'
}
if ($VisionAgent -and (-not $AimMovement -or -not $ReadyWeapons)) {
    throw '-VisionAgent requires -AimMovement and -ReadyWeapons.'
}
if ($VisionAgent -and $Map -ne 'aim_ak-colt') {
    throw '-VisionAgent is available only on aim_ak-colt.'
}
if ($VisionAgent -and ($HumanOpponent -or $RecordTargets)) {
    throw '-VisionAgent cannot be combined with -HumanOpponent or -RecordTargets.'
}
if (($VisionMovingDrill -or $PSBoundParameters.ContainsKey('VisionRoundSeconds')) -and -not $VisionAgent) {
    throw '-VisionMovingDrill and -VisionRoundSeconds require -VisionAgent.'
}
if ($VisionAgent) {
    $MovingTarget = $true
    if (-not $OpponentCeasefire) {
        $AimOpponentFire = $true
    }
}
if ($HumanOpponent -and (-not $AimMovement -or -not $MovingTarget -or -not $AimOpponentFire)) {
    throw '-HumanOpponent requires -AimMovement, -MovingTarget and -AimOpponentFire.'
}
if ($HumanOpponent -and $AgentCeasefire) {
    throw '-HumanOpponent cannot be combined with -AgentCeasefire.'
}
if ($HumanOpponent -and $RecordTargets) {
    throw '-HumanOpponent cannot be combined with -RecordTargets.'
}
if ($AimOpponentFire -and (-not $AimShooting -or -not $MovingTarget)) {
    throw '-AimOpponentFire requires -AimShooting and -MovingTarget.'
}
if ($AimOpponentFire -and $OpponentCeasefire -and -not $VisionAgent) {
    throw '-AimOpponentFire cannot be combined with -OpponentCeasefire.'
}
if (($RecordTargets -or $SavedTargets) -and $Map -ne 'aim_ak-colt') {
    throw '-RecordTargets and -SavedTargets are available only on aim_ak-colt.'
}
if ($RecordTargets -and $SavedTargets) {
    throw '-RecordTargets and -SavedTargets cannot be combined.'
}
if ($SavedTargets -and -not $AimOnly) {
    throw '-SavedTargets requires -AimOnly.'
}
if ($PSBoundParameters.ContainsKey('SavedTargetsFile') -and -not $SavedTargets) {
    throw '-SavedTargetsFile requires -SavedTargets.'
}
if ($RecordTargets -and ($AimOnly -or $MapSpawns)) {
    throw '-RecordTargets cannot be combined with -AimOnly or -MapSpawns.'
}
if (-not $PSBoundParameters.ContainsKey('OpponentDifficulty')) {
    $OpponentDifficulty = if ($VisionAgent -or ($AimMovement -and $AimOpponentFire -and -not $HumanOpponent)) { 'Expert' } else { 'Easy' }
}
$opponentName = 'Allen'
$botDifficulty = 0
if ($OpponentDifficulty -eq 'Expert') {
    $opponentName = 'Gunner'
    $botDifficulty = 3
}
if ($PSBoundParameters.ContainsKey('PositionsFile')) {
    $positionsSource = $PositionsFile
} elseif ($SavedTargets) {
    $positionsSource = Join-Path $PSScriptRoot 'duel_positions_aim_ak-colt_center.cfg'
} elseif ($Map -eq 'aim_ak-colt' -and $AimMovement) {
    $positionsSource = Join-Path $PSScriptRoot 'duel_positions_aim_ak-colt_movement.cfg'
} elseif ($Map -eq 'aim_ak-colt' -and $AimOnly) {
    $positionsSource = Join-Path $PSScriptRoot 'duel_positions_aim_ak-colt_stationary.cfg'
} elseif ($Map -eq 'aim_ak-colt') {
    $positionsSource = Join-Path $PSScriptRoot 'duel_positions_aim_ak-colt.cfg'
} elseif ($Map -eq 'de_dust2') {
    $positionsSource = Join-Path $PSScriptRoot 'duel_positions.cfg'
} else {
    throw "Map '$Map' requires an explicit -PositionsFile."
}
try {
    $positionsSource = (Resolve-Path -LiteralPath $positionsSource -ErrorAction Stop).Path
} catch {
    throw "Positions file was not found: '$positionsSource'."
}
if (-not (Test-Path -LiteralPath $positionsSource -PathType Leaf)) {
    throw "Positions file is not a file: '$positionsSource'."
}
$savedTargetsSource = $null
if ($PSBoundParameters.ContainsKey('SavedTargetsFile')) {
    try {
        $savedTargetsSource = (Resolve-Path -LiteralPath $SavedTargetsFile -ErrorAction Stop).Path
    } catch {
        throw "Saved targets file was not found: '$SavedTargetsFile'."
    }
    if (-not (Test-Path -LiteralPath $savedTargetsSource -PathType Leaf)) {
        throw "Saved targets path is not a file: '$savedTargetsSource'."
    }
}

$logPath = $LogDirectory
if (-not [IO.Path]::IsPathRooted($logPath)) {
    $logPath = Join-Path $projectPath $logPath
}
$logPath = [IO.Path]::GetFullPath($logPath)

if (-not (Test-Path -LiteralPath $runtimePath -PathType Container) -or
    -not (Test-Path -LiteralPath $serverPath -PathType Container)) {
    throw "The local server runtime was not found under '$runtimePath'."
}
$mapPath = Join-Path $gamePath "maps/$Map.bsp"
if (-not (Test-Path -LiteralPath $mapPath -PathType Leaf)) {
    throw "Map '$Map' does not exist at the exact local BSP path '$mapPath'."
}

# HLDS binds UDP to 127.0.0.1. BridgePort is checked by the Python TCP
# listener itself, so starting that listener before this script is supported.
$udpProbe = [Net.Sockets.UdpClient]::new([Net.Sockets.AddressFamily]::InterNetwork)
try {
    $udpProbe.Client.ExclusiveAddressUse = $true
    $udpProbe.Client.Bind([Net.IPEndPoint]::new([Net.IPAddress]::Loopback, $GamePort))
} catch {
    throw "UDP game port $GamePort is unavailable on 127.0.0.1: $($_.Exception.Message)"
} finally {
    $udpProbe.Dispose()
}

$null = New-Item -ItemType Directory -Force -Path $instancePath, $logPath
$bridgeInstance = Join-Path $logPath "game-$GamePort"
$isDefaultLogLocation = $GamePort -eq 27017 -and $LogDirectory -eq 'work/cs16'
if ($isDefaultLogLocation) {
    $bridgeInstance = $logPath
}
$null = New-Item -ItemType Directory -Force -Path $bridgeInstance

$serverExe = Join-Path $serverPath 'hlds.exe'
$useFrameLauncher = $PSBoundParameters.ContainsKey('FramePauseMicroseconds')
if ($useFrameLauncher) {
    $csc = Join-Path $env:WINDIR 'Microsoft.NET/Framework/v4.0.30319/csc.exe'
    if (-not (Test-Path -LiteralPath $csc -PathType Leaf)) {
        throw 'The 32-bit .NET Framework C# compiler is required for the frame launcher.'
    }
    # Keep launcher binaries separate: later starts must not replace an EXE
    # that an earlier HLDS process is still using.
    $serverExe = Join-Path $instancePath 'duel-frame-launcher.exe'
    if ($Quiet) {
        & $csc '/nologo' '/platform:x86' '/optimize+' '/target:exe' "/out:$serverExe" `
            (Join-Path $PSScriptRoot 'FrameLauncher.cs') 2>&1 | Out-Null
    } else {
        & $csc '/nologo' '/platform:x86' '/optimize+' '/target:exe' "/out:$serverExe" `
            (Join-Path $PSScriptRoot 'FrameLauncher.cs') | Out-Host
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $serverExe -PathType Leaf)) {
        throw 'Could not compile FrameLauncher.cs.'
    }
}

# The legacy compiler uses paths relative to the project root. Compilation is
# per game port, while the plugin installed in the shared AMXX directory has a
# unique name for each simultaneously running instance.
$sourceDirectory = 'environment/server'
$compiledBridge = Join-Path $instancePath $pluginName
Push-Location -LiteralPath $projectPath
try {
    if ($Quiet) {
        & (Join-Path $compilerPath 'amxxpc.exe') "$sourceDirectory/duel_bridge.sma" `
            '-iwork/cs16/server/cstrike/addons/amxmodx/scripting/include' "-o$compiledBridge" 2>&1 | Out-Null
    } else {
        & (Join-Path $compilerPath 'amxxpc.exe') "$sourceDirectory/duel_bridge.sma" `
            '-iwork/cs16/server/cstrike/addons/amxmodx/scripting/include' "-o$compiledBridge" | Out-Host
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $compiledBridge -PathType Leaf)) {
        throw 'Could not compile duel_bridge.sma.'
    }
    Copy-Item -LiteralPath $compiledBridge -Destination (Join-Path $amxxPath "plugins/$pluginName") -Force
} finally {
    Pop-Location
}

Copy-Item -LiteralPath $positionsSource -Destination (Join-Path $gamePath $positionsName) -Force
$savedTargetsName = "duel_saved_targets_$GamePort.txt"
if ($savedTargetsSource) {
    Copy-Item -LiteralPath $savedTargetsSource -Destination (Join-Path $gamePath $savedTargetsName) -Force
}
$bridgeConfig = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'duel_bridge.cfg')
if ($RecordTargets) {
    $bridgeConfig = @($bridgeConfig | Where-Object {
        $_ -notmatch '(?i)^\s*(?:exec\s+duel_positions\.cfg|bot_add_t\s+Allen)\s*$'
    })
    $bridgeConfig = $bridgeConfig -replace '(?m)^hostname\s+.*$', "hostname `"CS 1.6 Target Recorder $GamePort`""
    $bridgeConfig = $bridgeConfig -replace '(?m)^mp_freezetime\s+.*$', 'mp_freezetime 0'
    $bridgeConfig += 'mp_roundrespawn_time -1'
} else {
    $bridgeConfig = $bridgeConfig -replace '(?m)^exec\s+duel_positions\.cfg\s*$', "exec $positionsName"
}
if ($HumanOpponent) {
    $bridgeConfig = @($bridgeConfig | Where-Object { $_ -notmatch '(?i)^\s*bot_add_t\s+Allen\s*$' })
}
if (-not $HumanOpponent -and -not $RecordTargets) {
    $bridgeConfig = $bridgeConfig -replace '^bot_difficulty\s+\d+$', "bot_difficulty $botDifficulty"
    $bridgeConfig = $bridgeConfig -replace '^bot_add_t\s+Allen$', "bot_add_t $opponentName"
}
if ($TraceSight) {
    $bridgeConfig += 'duel_bridge_trace_sight 1'
}
if ($TraceWeaponReady) {
    $bridgeConfig += 'duel_bridge_trace_weapon_ready 1'
}
Set-Content -LiteralPath (Join-Path $gamePath $configName) -Value $bridgeConfig -Encoding ascii

$configPath = Join-Path $gamePath "addons/amxmodx/$amxxConfigName"
$amxxLogPath = Join-Path $gamePath "addons/amxmodx/logs-duel-bridge-$GamePort"
$null = New-Item -ItemType Directory -Force -Path $configPath
$null = New-Item -ItemType Directory -Force -Path $amxxLogPath
Set-Content -LiteralPath (Join-Path $configPath 'plugins.ini') -Value $pluginName -Encoding ascii
Set-Content -LiteralPath (Join-Path $configPath 'amxx.cfg') -Value '// Bridge settings are in the per-instance server config.' -Encoding ascii
Set-Content -LiteralPath (Join-Path $configPath 'core.ini') -Encoding ascii -Value @(
    "amxx_configsdir addons/amxmodx/$amxxConfigName",
    "amxx_logs addons/amxmodx/logs-duel-bridge-$GamePort",
    "amxx_plugins addons/amxmodx/$amxxConfigName/plugins.ini"
)

$serverArgs = @(
    '-console', '-game', 'cstrike', '-nomaster', '-port', "$GamePort",
    '+ip', '127.0.0.1', '+sv_lan', '1', '+maxplayers', '8'
)
if (-not $RecordTargets) {
    $serverArgs += @('+mp_freezetime', '2')
}
$serverArgs += @(
    '+localinfo', 'amxx_cfg', "addons/amxmodx/$amxxConfigName/core.ini",
    '+localinfo', 'duel_bridge_port', "$BridgePort",
    '+servercfgfile', $configName
)
if ($PSBoundParameters.ContainsKey('TimeScale')) {
    $serverArgs += @('+sys_timescale', "$TimeScale")
}
if ($OpponentCeasefire -and -not $VisionAgent) {
    $serverArgs += @('+localinfo', 'duel_bridge_opponent_ceasefire', '1')
}
if ($AgentCeasefire -and -not $VisionAgent) {
    $serverArgs += @('+localinfo', 'duel_bridge_agent_ceasefire', '1')
}
if ($MapSpawns) {
    $serverArgs += @('+localinfo', 'duel_bridge_map_spawns', '1')
}
if ($AimOnly) {
    $serverArgs += @('+localinfo', 'duel_bridge_aim_only', '1')
}
if ($MovingTarget) {
    $serverArgs += @('+localinfo', 'duel_moving_target', '1')
}
if ($AimShooting) {
    $serverArgs += @('+localinfo', 'duel_bridge_aim_shooting', '1')
}
if ($AimMovement) {
    $serverArgs += @('+localinfo', 'duel_bridge_aim_movement', '1')
}
if ($ReadyWeapons -or $PSBoundParameters.ContainsKey('DuelRoundSeconds')) {
    $readyWeaponsValue = if ($ReadyWeapons) { '1' } else { '0' }
    if ($VisionAgent) {
        $agentCeasefireFlag = if ($AgentCeasefire) { '1' } else { '0' }
        $opponentCeasefireFlag = if ($OpponentCeasefire) { '1' } else { '0' }
        $movingDrillFlag = if ($VisionMovingDrill) { '1' } else { '0' }
        $visionRoundSecondsValue = if ($PSBoundParameters.ContainsKey('VisionRoundSeconds')) { $VisionRoundSeconds } else { 30 }
        if ($PSBoundParameters.ContainsKey('DuelRoundSeconds')) { $visionRoundSecondsValue = $DuelRoundSeconds }
        $readyWeaponsValue = "vision_${agentCeasefireFlag}${opponentCeasefireFlag}${movingDrillFlag}${visionRoundSecondsValue}"
    } elseif ($PSBoundParameters.ContainsKey('DuelRoundSeconds')) {
        $readyWeaponsValue = "round_${readyWeaponsValue}$DuelRoundSeconds"
    }
    $serverArgs += @('+localinfo', 'duel_bridge_ready_weapons', $readyWeaponsValue)
}
if ($HumanOpponent) {
    $serverArgs += @('+localinfo', 'duel_bridge_human_opponent', '1')
} elseif (-not $RecordTargets) {
    $serverArgs += @('+localinfo', 'duel_bridge_opponent_profile', $opponentName)
}
if ($AimOpponentFire) {
    $serverArgs += @('+localinfo', 'duel_bridge_aim_opponent_fire', '1')
}
if ($RecordTargets) {
    $serverArgs += @('+localinfo', 'duel_record_targets', '1')
}
if ($SavedTargets) {
    $serverArgs += @('+localinfo', 'duel_saved_targets', '1')
}
if ($savedTargetsSource) {
    $serverArgs += @('+localinfo', 'duel_saved_targets_file', $savedTargetsName)
}
$serverArgs += @('+map', $Map)

$previousPause = [Environment]::GetEnvironmentVariable('CS16_FRAME_PAUSE_US')
$previousShotClock = [Environment]::GetEnvironmentVariable('CS16_TRACE_SHOT_CLOCK')
$stdoutPath = Join-Path $bridgeInstance 'stdout.txt'
$stderrPath = Join-Path $bridgeInstance 'stderr.txt'
if ($isDefaultLogLocation) {
    $stdoutPath = Join-Path $bridgeInstance 'bridge-stdout.txt'
    $stderrPath = Join-Path $bridgeInstance 'bridge-stderr.txt'
}
try {
    if ($useFrameLauncher) {
        [Environment]::SetEnvironmentVariable('CS16_FRAME_PAUSE_US', "$FramePauseMicroseconds")
        $shotClock = if ($TraceShotClock) { '1' } else { '0' }
        [Environment]::SetEnvironmentVariable('CS16_TRACE_SHOT_CLOCK', $shotClock)
    }
    Start-Process -FilePath $serverExe -WorkingDirectory $serverPath `
        -ArgumentList $serverArgs -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $stdoutPath `
        -RedirectStandardError $stderrPath
} finally {
    if ($useFrameLauncher) {
        [Environment]::SetEnvironmentVariable('CS16_FRAME_PAUSE_US', $previousPause)
        [Environment]::SetEnvironmentVariable('CS16_TRACE_SHOT_CLOCK', $previousShotClock)
    }
}
