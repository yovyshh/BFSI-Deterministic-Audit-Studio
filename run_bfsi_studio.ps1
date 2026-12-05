# Portable Launcher: Ministral-3 14B Reasoning (llama-server) + BFSI Audit Studio Web UI
$ErrorActionPreference = "Stop"

$EngineDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $EngineDir
$GgufDir = if ($env:BFSI_GGUF_DIR) { $env:BFSI_GGUF_DIR } else { Join-Path $RootDir "ministral3_14b_reasoning_gguf" }

# Locate llama-server binary (env override -> PATH -> user home fallback)
$LlamaServer = $env:BFSI_LLAMA_SERVER_BIN
if (-not $LlamaServer) {
    $cmd = Get-Command "llama-server" -ErrorAction SilentlyContinue
    if ($cmd) {
        $LlamaServer = $cmd.Source
    } else {
        $LlamaServer = Join-Path $HOME "llama.cpp\llama-server.exe"
    }
}

$ModelPath = if ($env:BFSI_MODEL_PATH) { $env:BFSI_MODEL_PATH } else { Join-Path $GgufDir "Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf" }
$MmprojPath = if ($env:BFSI_MMPROJ_PATH) { $env:BFSI_MMPROJ_PATH } else { Join-Path $GgufDir "Ministral-3-14B-Reasoning-2512-BF16-mmproj.gguf" }
$ChatTemplate = if ($env:BFSI_CHAT_TEMPLATE_PATH) { $env:BFSI_CHAT_TEMPLATE_PATH } else { Join-Path $GgufDir "chat_template.jinja" }
$LogFile = Join-Path $EngineDir "data\llama_server.log"

Set-Location $EngineDir
New-Item -ItemType Directory -Force -Path (Join-Path $EngineDir "data") | Out-Null

$portListening = Get-NetTCPConnection -LocalPort 8081 -State Listen -ErrorAction SilentlyContinue
if ($portListening) {
    Write-Host "llama-server is already listening on http://127.0.0.1:8081." -ForegroundColor Green
} elseif ((Test-Path $LlamaServer) -and (Test-Path $ModelPath)) {
    Write-Host "Starting llama-server on http://127.0.0.1:8081 ..." -ForegroundColor Cyan
    $argsList = @(
        "-m", "`"$ModelPath`"",
        "--host", "127.0.0.1",
        "--port", "8081",
        "--ctx-size", "8192",
        "--fit", "on",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0"
    )
    if (Test-Path $MmprojPath) {
        $argsList += @("--mmproj", "`"$MmprojPath`"")
    }
    if (Test-Path $ChatTemplate) {
        $argsList += @("--jinja", "--chat-template-file", "`"$ChatTemplate`"")
    }
    Start-Process -FilePath $LlamaServer -ArgumentList $argsList -RedirectStandardOutput $LogFile -RedirectStandardError (Join-Path $EngineDir "data\llama_server.err.log") -WindowStyle Minimized
} else {
    Write-Host "llama-server or GGUF model not found — starting in Deterministic Python Mode (no local LLM)." -ForegroundColor Yellow
}

Write-Host "Starting BFSI Audit Studio UI at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
if (Get-Command "py" -ErrorAction SilentlyContinue) {
    py -3.12 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
} else {
    python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
}
