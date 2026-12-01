[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$GamePort = 27029,
    [switch]$Training,
    [switch]$AimTraining,
    [switch]$ModularAimTraining,
    [switch]$TrainingContractProbe,
    [string]$RconPassword,
    [ValidateRange(1024, 65535)]
    [int]$TrainingPort = 27032,
    [switch]$TimingProbe,
    [switch]$DiagnosticClientControl,
    [switch]$DiagnosticDirectControl,
    [switch]$DiagnosticDirectMovement,
    [ValidateRange(1, 1000)]
    [int]$DiagnosticYawRate = 60,
    [ValidateRange(1, 1000)]
    [int]$DiagnosticPitchRate = 16,
    [ValidateRange(10, 1000)]
    [int]$TimingServerTickrate
)

$ErrorActionPreference = 'Stop'
if (($ModularAimTraining -or $TrainingContractProbe) -and -not $AimTraining) { throw 'Experimental plugin options require -AimTraining.' }
if ($TrainingContractProbe -and ($ModularAimTraining -or $TimingProbe -or $DiagnosticClientControl -or $DiagnosticDirectControl -or $DiagnosticDirectMovement)) {
    throw 'The isolated contract probe cannot be combined with gameplay diagnostics.'
}
if ($Training -and $AimTraining) {
    throw 'Select either movement or aim training.'
}
if ($AimTraining) {
    if (-not $PSBoundParameters.ContainsKey('GamePort')) { $GamePort = 27033 }
    if (-not $PSBoundParameters.ContainsKey('TrainingPort')) { $TrainingPort = 27034 }
} elseif ($Training -and -not $PSBoundParameters.ContainsKey('GamePort')) {
    $GamePort = 27031
}
if (($TimingProbe -or $PSBoundParameters.ContainsKey('TimingServerTickrate')) -and -not $AimTraining) {
    throw 'Timing probe options require -AimTraining.'
}
if ($PSBoundParameters.ContainsKey('TimingServerTickrate') -and -not $TimingProbe) {
    throw '-TimingServerTickrate requires -TimingProbe.'
}
if ($DiagnosticClientControl -and -not $TimingProbe) {
    throw '-DiagnosticClientControl requires -TimingProbe.'
}
if (($DiagnosticDirectControl -or $DiagnosticDirectMovement) -and -not $TimingProbe) {
    throw 'Direct diagnostic control options require -TimingProbe.'
}
if (($DiagnosticDirectControl -or $DiagnosticDirectMovement) -and -not $AimTraining) {
    throw 'Direct diagnostic control options require -AimTraining.'
}
if (@($DiagnosticClientControl, $DiagnosticDirectControl, $DiagnosticDirectMovement | Where-Object { $_ }).Count -gt 1) {
    throw 'Select only one diagnostic control mode.'
}
$projectPath = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$serverPath = Join-Path $projectPath 'work/cs16/server'
$gamePath = Join-Path $serverPath 'cstrike'
$amxxPath = Join-Path $gamePath 'addons/amxmodx'
$compiler = Join-Path $amxxPath 'scripting/amxxpc.exe'
$serverExe = Join-Path $serverPath 'hlds.exe'
$map = 'cs_counterstrafe'
$mapSource = Join-Path $PSScriptRoot "карты/$map.bsp"
foreach ($file in $serverExe, $compiler, $mapSource) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Required file missing: $file"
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

$instanceName = "counterstrafe-$GamePort"
$instancePath = Join-Path $projectPath "work/cs16/$instanceName"
$amxxConfig = "addons/amxmodx/configs_counterstrafe_$GamePort"
# GoldSrc truncates +command arguments at a hyphen.
$configName = "counterstrafe_$GamePort.cfg"
$pluginName = if ($TrainingContractProbe) { "$instanceName-contract-probe.amxx" } elseif ($ModularAimTraining) { "$instanceName-modular.amxx" } else { "$instanceName.amxx" }
$pluginSource = if ($TrainingContractProbe) {
    'training_contract_probe.sma'
} elseif ($ModularAimTraining) {
    'training_environment.sma'
} elseif ($AimTraining) {
    'aim_hall.sma'
} elseif ($Training) {
    'counterstrafe_train.sma'
} else {
    'counterstrafe.sma'
}
$configPath = Join-Path $gamePath $amxxConfig
$null = New-Item -ItemType Directory -Force -Path $instancePath, $configPath

$timingProbeToken = $null
$timingProbeOutputPath = $null
if ($TimingProbe) {
	$timingProbeToken = [DateTime]::UtcNow.ToString('yyyyMMddHHmmssfff', [Globalization.CultureInfo]::InvariantCulture)
	$timingProbeOutputPath = Join-Path $amxxPath "logs/cs16_timing_$timingProbeToken.csv"
	if (Test-Path -LiteralPath $timingProbeOutputPath) {
		throw "Timing output already exists: $timingProbeOutputPath"
	}
}

# AMXX's Windows compiler expects project-relative source and include paths.
Push-Location -LiteralPath $projectPath
try {
    $sourceDirectory = 'environment/server'
    $compiled = "work/cs16/$instanceName/$pluginName"
    $compilerArgs = @(
        "$sourceDirectory/$pluginSource"
        '-iwork/cs16/server/cstrike/addons/amxmodx/scripting/include'
        "-o$compiled"
    )
    if ($ModularAimTraining -or $TrainingContractProbe) {
        $compilerArgs += '-ienvironment/server'
        # Only remove the generated output for the selected experimental plugin.
        if (Test-Path -LiteralPath $compiled) { Remove-Item -LiteralPath $compiled -Force }
    }
    & $compiler @compilerArgs | Out-Host
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $compiled -PathType Leaf)) {
        throw "Could not compile $pluginSource."
    }
    Copy-Item -LiteralPath $compiled -Destination (Join-Path $amxxPath "plugins/$pluginName") -Force
} finally {
    Pop-Location
}

$installedMap = Join-Path $gamePath "maps/$map.bsp"
if (-not (Test-Path -LiteralPath $installedMap -PathType Leaf) -or
    (Get-FileHash -LiteralPath $installedMap).Hash -ne (Get-FileHash -LiteralPath $mapSource).Hash) {
    Copy-Item -LiteralPath $mapSource -Destination $installedMap -Force
}

Set-Content -LiteralPath (Join-Path $configPath 'core.ini') -Encoding ascii -Value @(
    "amxx_configsdir $amxxConfig"
    "amxx_plugins $amxxConfig/plugins.ini"
)
Set-Content -LiteralPath (Join-Path $configPath 'plugins.ini') -Encoding ascii -Value $pluginName
Set-Content -LiteralPath (Join-Path $configPath 'amxx.cfg') -Encoding ascii -Value '// Settings are in the server config.'
$gameConfig = @(
    $(if ($AimTraining) { 'hostname "CS 1.6 Aim Hall"' } else { 'hostname "CS 1.6 Counter-strafe"' })
    'mp_freezetime 0'
    'mp_autokick 0'
    'mp_autoteambalance 0'
    'mp_limitteams 0'
    'mp_round_infinite 1'
    'mp_roundrespawn_time -1'
    'bot_quota 0'
    'sv_allowdownload 1'
    'sv_allowupload 0'
)
if ($RconPassword) {
    if ($RconPassword -notmatch '^[a-f0-9]{32}$') { throw 'Diagnostic RCON password must be a 32 hex token.' }
    $gameConfig += "rcon_password $RconPassword"
}

if ($Training -or $AimTraining) {
    $gameConfig += @('mp_auto_join_team 1', 'humans_join_team ct', 'mp_timelimit 0')
}
Set-Content -LiteralPath (Join-Path $gamePath $configName) -Encoding ascii -Value $gameConfig

$serverArgs = @(
    '-console', '-game', 'cstrike', '-nomaster', '-port', "$GamePort"
    '+ip', '127.0.0.1', '+sv_lan', '1', '+maxplayers', '2'
    '+localinfo', 'amxx_cfg', "$amxxConfig/core.ini"
    '+servercfgfile', $configName
)
if ($AimTraining) {
    $serverArgs += @('+localinfo', 'aim_hall_port', "$TrainingPort")
    if ($TimingProbe) {
		$serverArgs += @('+localinfo', 'aim_hall_timing_probe', $timingProbeToken)
        $serverArgs += @('+localinfo', 'aim_hall_diag_yawrate', "$DiagnosticYawRate")
        $serverArgs += @('+localinfo', 'aim_hall_diag_pitchrate', "$DiagnosticPitchRate")
        if ($DiagnosticClientControl) {
            $serverArgs += @('+localinfo', 'aim_hall_diag_client_control', '1')
        }
        if ($DiagnosticDirectControl) {
            $serverArgs += @('+localinfo', 'aim_hall_diag_direct_control', '1')
        }
        if ($DiagnosticDirectMovement) {
            $serverArgs += @('+localinfo', 'aim_hall_diag_direct_movement', '1')
        }
    }
} elseif ($Training) {
    $serverArgs += @('+localinfo', 'counterstrafe_train_port', "$TrainingPort")
}
$serverArgs += @(
    '+map', $map
)
if ($TimingProbe -and $PSBoundParameters.ContainsKey('TimingServerTickrate')) {
    $mapIndex = [Array]::IndexOf($serverArgs, '+map')
    $serverArgs = @($serverArgs[0..($mapIndex - 1)]) + @('+sys_ticrate', "$TimingServerTickrate") + @($serverArgs[$mapIndex..($serverArgs.Count - 1)])
}
$processOptions = @{
    FilePath = $serverExe
    WorkingDirectory = $serverPath
    ArgumentList = $serverArgs
    WindowStyle = 'Hidden'
    PassThru = $true
    RedirectStandardOutput = Join-Path $instancePath 'stdout.txt'
    RedirectStandardError = Join-Path $instancePath 'stderr.txt'
}
$serverProcess = Start-Process @processOptions
if ($TimingProbe) {
	$serverProcess | Add-Member -NotePropertyName TimingProbeOutputPath -NotePropertyValue $timingProbeOutputPath
}
$serverProcess
