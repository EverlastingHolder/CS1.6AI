[CmdletBinding()]
param(
    [ValidateSet('burn-rocm-smoke', 'burn-frame-ppo')][string]$Binary = 'burn-rocm-smoke',
    [string[]]$ArgumentList = @()
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$drive = @('R:', 'Q:', 'P:', 'O:') | Where-Object {
    -not (Test-Path -LiteralPath "$_/") -and -not (Get-PSDrive -Name $_.TrimEnd(':') -ErrorAction SilentlyContinue)
} | Select-Object -First 1
if (-not $drive) { throw 'No free drive letter for the HIP compiler paths.' }
subst.exe $drive $project
if ($LASTEXITCODE -ne 0) { throw "Could not map the project to $drive." }

$oldEnvironment = @{}
try {
    $core = "$drive/work/rocm-7.14.1/Lib/site-packages/_rocm_sdk_core"
    $bin = "$core/bin"
    $smoke = "$drive/work/burn-rocm-smoke"
    $executable = "$smoke/.target-msvc/release/$Binary.exe"
    if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
        throw "Build the smoke test first. Expected executable at $executable."
    }

    $scratch = (New-Item -ItemType Directory -Force -Path "$smoke/temp").FullName

    # HIPRTC also needs an ASCII path for its temporary files.
    $launchEnvironment = @{
        PATH = "$bin;$env:PATH"
        HIP_PATH = $core
        ROCM_PATH = $core
        CUBECL_ROCM_DEVICE_LIB_PATH = "$core/lib/llvm/amdgcn/bitcode"
        TEMP = $scratch
        TMP = $scratch
    }
    foreach ($name in $launchEnvironment.Keys) {
        $oldEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $launchEnvironment[$name], 'Process')
    }
    & $executable @ArgumentList
    if ($LASTEXITCODE -ne 0) { throw "Burn ROCm smoke test exited with code $LASTEXITCODE." }
} finally {
    foreach ($name in $oldEnvironment.Keys) {
        if ($null -eq $oldEnvironment[$name]) { Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($name, $oldEnvironment[$name], 'Process') }
    }
    subst.exe $drive /D
}
