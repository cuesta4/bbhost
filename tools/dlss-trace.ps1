param([ValidateSet('start','capture','status')] [string]$Action='status',
      [string]$Game='D:\GAMES\OUTROS\Bloodborne',
      [switch]$Focus)
$ErrorActionPreference='Stop'
$exe=Join-Path $Game 'bbhost-dlss-trace.exe'
$state=Join-Path $Game 'logs\dlss-trace-session.json'
if ($Action -eq 'start') {
    if (Get-Process bbhost,bbhost-dlss-trace -ErrorAction SilentlyContinue) { throw 'Game already running' }
    $r=Join-Path $Game ("logs\trace-"+(Get-Date -Format yyyyMMdd-HHmmss))
    New-Item -ItemType Directory -Path "$r\requests","$r\seq" | Out-Null
    Copy-Item "$PSScriptRoot\..\build-win-local\bbhost.exe" $exe
    $env:BBHOST_DLSS_TRACE=$r
    if ($Focus) { $env:BBHOST_DLSS_FOCUS='1' } else { $env:BBHOST_DLSS_FOCUS=$null }
    $env:BBHOST_CAPTURE_DIR=$r
    $env:BBHOST_TEST_REQUESTS="$r\requests"
    $env:BBHOST_F12_DEPTH='1'
    $env:BBHOST_UPSCALE_MIP_BIAS='1'
    $p=Start-Process -FilePath $exe -WorkingDirectory $Game -ArgumentList '--log' -PassThru -RedirectStandardOutput "$r\out.log" -RedirectStandardError "$r\err.log"
    @{id=$p.Id;dir=$r;focus=$Focus.IsPresent} | ConvertTo-Json | Set-Content $state
    Write-Output $r
    return
}
$session=Get-Content $state -Raw | ConvertFrom-Json
$r=$session.dir
if ((Get-Process -Id $session.id).Path -ne $exe) { throw 'Wrong process' }
if ($Action -eq 'status') { Write-Output $r; Get-ChildItem $r; return }
function Send-TraceRequest([string]$command) {
    $path="$r\requests\$([guid]::NewGuid())"
    Set-Content "$path.tmp" $command -Encoding ascii
    Move-Item -LiteralPath "$path.tmp" -Destination "$path.req"
}
function Wait-TraceFile([string]$file) {
    $until=(Get-Date).AddSeconds(10)
    while (!(Test-Path $file)) {
        if ((Get-Date) -gt $until) { throw "Timed out waiting for $file" }
        Start-Sleep -Milliseconds 200
    }
}
if (Test-Path "$r\frames.csv") { throw 'Already captured' }
Send-TraceRequest 'dlss_trace'
Wait-TraceFile "$r\frames.csv"
$data=Import-Csv "$r\frames.csv"
$tileBytes=34816
if ($session.focus) { $tileBytes+=8*(32*32+48*48+24*24) }
if ($data.Count -ne 76 -or (Get-Item "$r\tiles.bin").Length -ne (76*60*$tileBytes)) { throw 'Incomplete trace' }
$data | Group-Object reset,created,depth32,prev,ok,mismatch | Select-Object Count,Name
if ($session.focus) {
    $data | Group-Object precise,capture,post,prevGlareFormat | Select-Object Count,Name
    Write-Output $r
    return
}
# Keep synchronous display dumps out of the temporal measurement.
Send-TraceRequest "dumpseq logs/$(Split-Path $r -Leaf)/seq 76"
Wait-TraceFile "$r\seq\seq-0075.ppm"
Send-TraceRequest 'f12 depth'
Wait-TraceFile "$r\f12-*\*draws.txt"
Write-Output $r
