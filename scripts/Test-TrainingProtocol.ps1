[CmdletBinding()]
param(
    [ValidateRange(1024,65535)][int]$GamePort = 27033,
    [ValidateRange(1024,65535)][int]$TrainingPort = 27034,
    [string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $root ('work/v2/m14_protocol_' + [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmssfff')) }
$output = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$results = [Collections.Generic.List[object]]::new()
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $TrainingPort)
$server = $null
$script:connection = $null
function Check([bool]$Condition, [string]$Name) {
    if (-not $Condition) { throw "FAIL: $Name" }
    $results.Add(@{ name=$Name; passed=$true })
}
function Read-Line {
    $bytes = [Collections.Generic.List[byte]]::new()
    while ($bytes.Count -lt 512) {
        $value = $script:networkStream.ReadByte()
        if ($value -lt 0) { throw 'Unexpected EOF' }
        $bytes.Add([byte]$value)
        if ($value -eq 10) { return [Text.Encoding]::ASCII.GetString($bytes.ToArray()).TrimEnd("`n") }
        if ($value -lt 32 -or $value -gt 126) { throw 'Non-ASCII reply' }
    }
    throw 'Oversized reply'
}
function Send-Raw([string]$Value) {
    $bytes = [Text.Encoding]::ASCII.GetBytes($Value)
    $script:networkStream.Write($bytes,0,$bytes.Length)
}
function Request([string]$Command) {
    Send-Raw "$Command`n"
    Read-Line
}
function Connect-Session {
    if ($script:connection) { $script:connection.Dispose() }
    $deadline = [DateTime]::UtcNow.AddSeconds(10)
    while (-not $listener.Pending()) {
        if ([DateTime]::UtcNow -gt $deadline) { throw 'Plugin did not reconnect' }
        Start-Sleep -Milliseconds 20
    }
    $script:connection = $listener.AcceptTcpClient()
    $script:connection.NoDelay = $true
    $script:connection.ReceiveTimeout = 4000
    $script:networkStream = $script:connection.GetStream()
    Check ((Read-Line) -ceq 'READY 2') 'versioned greeting'
}
function Handshake {
    $token = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(16)).ToLowerInvariant()
    Check ((Request "HELLO $token") -ceq "HELLO_OK $token") 'session handshake'
}
function Expect-Close([string]$Name) {
    # A reset and a graceful EOF both prove invalid framing was rejected.
    try { $value = $script:networkStream.ReadByte() }
    catch [IO.IOException] {
        if ($_.Exception.InnerException.SocketErrorCode -eq [Net.Sockets.SocketError]::TimedOut) { throw }
        $value = -1
    }
    Check ($value -eq -1) $Name
}
try {
    $listener.Start()
    $server = & (Join-Path $root 'environment/server/Start-Counterstrafe.ps1') -AimTraining -ModularAimTraining -GamePort $GamePort -TrainingPort $TrainingPort
    Connect-Session
    Send-Raw "STATUS`n"
    Expect-Close 'commands require handshake'
    Connect-Session
    Send-Raw "HELLO 0000000000000000000000000000000G`n"
    Expect-Close 'invalid session token'
    Connect-Session
    Handshake
    Check ((Request 'STATUS') -match '^STATUS UNAVAILABLE 0 0 [A-Z_]+$') 'read-only status without player'
    Check ((Request 'PREPARE') -match '^STATUS (UNAVAILABLE|ABORTED) 0 0 [A-Z_]+$') 'prepare without player'
    Check ((Request 'SAMPLE') -match '^ERR (NOT_READY|ABORTED) (UNAVAILABLE|ABORTED) 0$') 'no fabricated snapshot'
    Check ((Request 'START') -match '^ERR [A-Z_]+ (UNAVAILABLE|ABORTED) 0$') 'start requires ready'
    Check ((Request 'STOP') -ceq 'OK STOP') 'stop without start'
    foreach ($command in @('RESET HEAD 13','RESET HEAD -1','RESET HEAD 1 NaN 0','RESET HEAD 1 0 Inf','RESET HEAD 1 0 0 extra','RESET UNKNOWN 1','CONTROL 1junk','STATUS extra')) {
        Check ((Request $command) -match '^ERR [A-Z_]+ (UNAVAILABLE|ABORTED) 0$') "reject $command"
    }
    # Split an otherwise valid command across separate TCP writes.
    Send-Raw 'STA'
    Start-Sleep -Milliseconds 20
    Send-Raw "TUS`n"
    Check ((Read-Line) -match '^STATUS (UNAVAILABLE|ABORTED) 0 0 [A-Z_]+$') 'fragmented command'
    Check ((Request 'QUIT') -ceq 'OK QUIT') 'explicit quit'
    Expect-Close 'quit closes session'
    Connect-Session
    Handshake
    Check ((Request ('X' * 511)) -match '^ERR [A-Z_]+ UNAVAILABLE 0$') 'maximum 512 byte framed request'
    Send-Raw (('X' * 512) + "`n")
    Expect-Close 'oversized command'
    Connect-Session
    Handshake
    Send-Raw 'STAT'
    Expect-Close 'partial command without LF expires'
    Connect-Session
    Handshake
    Send-Raw 'STAT'
    $script:connection.Client.Shutdown([Net.Sockets.SocketShutdown]::Send)
    Expect-Close 'EOF before LF'
    Connect-Session
    Handshake
    Send-Raw "STATUS`0`n"
    Expect-Close 'embedded NUL'
    Connect-Session
    Handshake
    Send-Raw "STATUS`nSTATUS`n"
    Expect-Close 'pipelining rejected'
    Write-Output "Training protocol PASS ($($results.Count) assertions). $output"
} finally {
    if ($script:connection) { $script:connection.Dispose() }
    $listener.Stop()
    if ($server) {
        $server.Refresh()
        if (-not $server.HasExited) { Stop-Process -InputObject $server -Force }
        $server.WaitForExit()
        $server.Dispose()
    }
    $results.ToArray() | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $output 'assertions.json') -Encoding utf8
    foreach ($file in 'stdout.txt','stderr.txt') {
        $path = Join-Path $root "work/cs16/counterstrafe-$GamePort/$file"
        if (Test-Path -LiteralPath $path) { Copy-Item -LiteralPath $path -Destination (Join-Path $output $file) }
    }
}
