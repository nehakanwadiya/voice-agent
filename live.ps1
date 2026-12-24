# Share Echo running on this laptop through a free, temporary public link.
#   powershell -ExecutionPolicy Bypass -File live.ps1
# Uses a Cloudflare quick tunnel: no account, no cost. The link works only while
# this window stays open, it changes every time, and anyone with it can use Echo.
# Press Ctrl+C to stop Echo and the link.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$tunnel = "tools\cloudflared.exe"
if (-not (Test-Path $tunnel)) {
    Write-Host "Downloading cloudflared (about 60 MB, once)..."
    New-Item -ItemType Directory -Force tools | Out-Null
    Invoke-WebRequest "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $tunnel
}

New-Item -ItemType Directory -Force logs | Out-Null
Write-Host "Starting Echo (about 20 seconds; up to 2 minutes for the first start after a reboot)..."
$echo = Start-Process ".\.venv\Scripts\python.exe" -ArgumentList "-m", "uvicorn", "server:app", "--port", "8000" `
    -NoNewWindow -PassThru -RedirectStandardOutput "logs\live-server.log" -RedirectStandardError "logs\live-server.err"
$tun = $null
try {
    $ready = $false
    for ($i = 0; $i -lt 300 -and -not $ready; $i++) {
        Start-Sleep 1
        if ($echo.HasExited) { throw "Echo stopped while starting; see logs\live-server.err" }
        try { $ready = (Invoke-WebRequest "http://127.0.0.1:8000/" -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch {}
    }
    if (-not $ready) { throw "Echo did not start in 5 minutes; see logs\live-server.err" }

    Write-Host "Opening the public link..."
    $tun = Start-Process $tunnel -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000" `
        -NoNewWindow -PassThru -RedirectStandardOutput "logs\tunnel.out" -RedirectStandardError "logs\tunnel.log"
    $url = $null
    for ($i = 0; $i -lt 60 -and -not $url; $i++) {
        Start-Sleep 1
        $m = Select-String -Path "logs\tunnel.log" -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value }
    }
    if (-not $url) { throw "No public link from cloudflared; see logs\tunnel.log" }

    Write-Host ""
    Write-Host "Echo is live at:  $url" -ForegroundColor Green
    Write-Host "Send this link (it can take up to a minute before it opens). It works while this window is open. Ctrl+C to stop."
    while (-not $echo.HasExited -and -not $tun.HasExited) { Start-Sleep 2 }
} finally {
    foreach ($p in @($tun, $echo)) { if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force } }
    Write-Host "Echo and the public link are stopped."
}
