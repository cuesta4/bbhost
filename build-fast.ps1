# Local Windows build for bbhost on this machine.
# Mirrors the recipe in build\toolchain-local.cmake (untracked, local-only):
# native clang targeting mingw64, deps from
# build\win-deps\prefix. Configure is skipped when build-win-local already
# has a CMakeCache.txt; pass -Reconfigure to force it.
# A successful build updates Bloodborne's bbhost.exe unless -NoDeploy is set.
[CmdletBinding()]
param(
    [ValidateRange(1, 256)][int]$Jobs = [Environment]::ProcessorCount,
    [switch]$Reconfigure,
    [switch]$NoDeploy
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$BuildDirectory = Join-Path $Root 'build-win-local'
$Toolchain = Join-Path $Root 'build\toolchain-local.cmake'
$Prefix = (Join-Path $Root 'build\win-deps\prefix') -replace '\\', '/'

if (-not (Test-Path -LiteralPath $Toolchain)) {
    throw "Missing $Toolchain (local-only toolchain, see docs\building.md Windows section)."
}
$CMake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $CMake -and (Test-Path -LiteralPath 'D:\CODING\SDKs\mingw64\bin\cmake.exe')) {
    $CMake = 'D:\CODING\SDKs\mingw64\bin\cmake.exe'
}
if (-not $CMake) { throw 'cmake not found on PATH.' }

$cache = Join-Path $BuildDirectory 'CMakeCache.txt'
if ($Reconfigure -or -not (Test-Path -LiteralPath $cache)) {
    & $CMake -S $Root -B $BuildDirectory -G Ninja `
        "-DCMAKE_TOOLCHAIN_FILE=$($Toolchain -replace '\\', '/')" `
        "-DCMAKE_PREFIX_PATH=$Prefix" `
        '-DCMAKE_MAKE_PROGRAM=D:/CODING/SDKs/mingw64/bin/ninja.exe' `
        '-DCMAKE_BUILD_TYPE=RelWithDebInfo'
    if ($LASTEXITCODE -ne 0) { throw "Configuration failed with exit code $LASTEXITCODE." }
}

& $CMake --build $BuildDirectory --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE." }
$Executable = Join-Path $BuildDirectory 'bbhost.exe'
Write-Output "BUILD SUCCEEDED: $Executable"
if (-not $NoDeploy) {
    $Destination = 'D:\Games\Outros\Bloodborne\bbhost.exe'
    Copy-Item -LiteralPath $Executable -Destination $Destination -Force
    Write-Output "DEPLOY SUCCEEDED: $Destination"
}
exit 0
