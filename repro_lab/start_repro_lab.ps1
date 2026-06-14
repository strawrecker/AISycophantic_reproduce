param(
    [int]$Port = 8765,
    [string]$HostAddress = "127.0.0.1",
    [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$env:REPRO_LAB_PORT = [string]$Port
$env:REPRO_LAB_HOST = $HostAddress

$Url = "http://${HostAddress}:$Port"
Write-Host "Starting Sycophancy Reproduction Lab..."
Write-Host "URL: $Url"
Write-Host "Press Ctrl+C in this window to stop the server."

if ($OpenBrowser) {
    Start-Process $Url
}

python server.py
