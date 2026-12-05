# Launch Ministral-3 14B Reasoning + BFSI Audit Studio Web UI
$ErrorActionPreference = "Stop"

$EngineDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $EngineDir
$GgufDir = Join-Path $RootDir "ministral3_14b_reasoning_gguf"

$LlamaServer = "C:\Users\Windows 11 Pro\llama.cpp\llama-server.exe"
$ModelPath = Join-Path $GgufDir "Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf"
$MmprojPath = Join-Path $GgufDir "Ministral-3-14B-Reasoning-2512-BF16-mmproj.gguf"
$ChatTemplate = Join-Path $GgufDir "chat_template.jinja"
$LogFile = Join-Path $EngineDir "data\llama_server.log"

Set-Location $EngineDir
New-Item -ItemType Directory -Force -Path (Join-Path $EngineDir "data") | Out-Null

$portListening = Get-NetTCPConnection -LocalPort 8081 -State Listen -ErrorAction SilentlyContinue
if (-not $portListening) {
    Write-Host "Starting llama-server on http://127.0.0.1:8081 ..." -ForegroundColor Cyan
    $argsList = @(
        "-m", "`"$ModelPath`"",
        "--mmproj", "`"$MmprojPath`"",
        "--jinja",
        "--chat-template-file", "`"$ChatTemplate`"",
        "--host", "127.0.0.1",
        "--port", "8081",
        "--ctx-size", "8192",
        "--fit", "on",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0"
    )
    Start-Process -FilePath $LlamaServer -ArgumentList $argsList -RedirectStandardOutput $LogFile -RedirectStandardError (Join-Path $EngineDir "data\llama_server.err.log") -WindowStyle Minimized
} else {
    Write-Host "llama-server already listening on port 8081." -ForegroundColor Green
}

Write-Host "Starting BFSI Audit Studio UI at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
py -3.12 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
