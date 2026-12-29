#requires -Version 5.1
<#
.SYNOPSIS
  One-file launcher for the NemoChonk Nano 95B-A7B OpenCode models (port 18096).

.DESCRIPTION
  Starts, stops and inspects one local model server and prints the matching
  OpenCode model. Profiles:
    gsq       Strata 0.2.44 GSQ-RCO-IQ3_S GGUF, 262144 ctx, DMTP-5 MTP on,
              NCX_RESERVE_GIB=4.0 (recommended: 99.9% quality, MTP drafts at
              T=1.0, min free 1,007 MiB at 256K measured)
    256k      Strata 0.2.36 Compact, 262144 ctx, MTP off, NCX_RESERVE_GIB=4.0
    256k-mtp  Strata 0.2.36 Compact, 262144 ctx, DMTP-5 MTP on,
              NCX_RESERVE_GIB=3.0 (greedy/temp-0 drafts only; full 256K sweep
              passed but tight VRAM - measured 482 MiB free at peak)
    128k      Strata 0.2.36 Compact, 131072 ctx, DMTP-5 MTP on, NCX_RESERVE_GIB=3.0
              (MTP drafts only on greedy/temp 0 requests; use variant #greedy)
    q8        llama.cpp b13559 UD-Q8_K_XL, 32768 ctx (reference/eval, slow)

  Only one server can run on port 18096 at a time. No server is left running
  unless you start one.

.EXAMPLE
  .\nemochonk.ps1
  .\nemochonk.ps1 gsq
  .\nemochonk.ps1 256k
  .\nemochonk.ps1 256k-mtp
  .\nemochonk.ps1 status
  .\nemochonk.ps1 stop
  .\nemochonk.ps1 logs gsq
  .\nemochonk.ps1 ask "Reply with exactly: OK"
  .\nemochonk.ps1 ask "Explain this error" -Mode gsq -Variant low
  .\nemochonk.ps1 ask "Use MTP at 256K" -Mode 256k-mtp
#>
param(
    [Parameter(Position = 0)]
    [string]$Action = '',
    [Parameter(Position = 1)]
    [string]$Argument = '',
    [ValidateSet('auto', 'gsq', '256k', '256k-mtp', '128k', 'q8')]
    [string]$Mode = 'auto',
    [ValidateSet('', 'off', 'low', 'high', 'max', 'greedy')]
    [string]$Variant = '',
    [ValidateRange(1, 500)]
    [int]$Lines = 30,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$Port = 18096
$ApiKey = 'local'
$RepoRoot = $PSScriptRoot
$StrataHome = if ($env:NEMOCHONK_STRATA_HOME) { $env:NEMOCHONK_STRATA_HOME } else { 'D:\Strata0236' }
$StrataDataDir = Join-Path $StrataHome 'data'
$StrataCmd = Join-Path $StrataHome 'terminal\current\bin\strata.cmd'
$StrataLocal = Join-Path $env:LOCALAPPDATA 'Strata'
$LlamaLabel = 'nemochonk-q8kxl-opencode'
$StartLlama = Join-Path $RepoRoot 'scripts\start_nemochonk.ps1'
$StopLlama = Join-Path $RepoRoot 'scripts\stop_nemochonk.ps1'

$Profiles = @{
    'gsq' = @{
        Title = 'Strata 0.2.44 GSQ-RCO-IQ3_S 256K + DMTP-5 (MTP on, reserve 4.0 GiB)'
        Model = 'IQ3_S'
        Context = '256k'
        ExpectedModel = 'nemochonk-gsq-rco-iq3_s'
        Strata = $true
        EngineLog = Join-Path $StrataLocal 'launch\gsq-rco-iq3_s-256k.engine.log'
        ServerLog = Join-Path $StrataLocal 'runtime\launch-gsq-rco-iq3_s-256k.server.log'
        OpenCode = 'strata-nemochonk/nemochonk-gsq-rco-iq3s-256k'
        Variants = 'off, low, high, max, greedy'
        Hint = 'Recommended best NemoChonk quality profile: official GSQ-RCO-IQ3_S (99.9% base recovery upstream), 256K, MTP on, reserve 4.0 GiB (min free 1,007 MiB at 256K), vision CPU. MTP drafts at T=1.0 (no greedy needed); ~110 tok/s decode, 2.9-4.0k tok/s prefill. Use #low for quick replies, #max for hard reasoning.'
    }
    '256k' = @{
        Title = 'Strata 0.2.36 Compact 256K (MTP off, reserve 4.0 GiB)'
        Model = 'Compact'
        Context = '256k'
        ExpectedModel = 'nemochonk-compact'
        Strata = $true
        EngineLog = Join-Path $StrataLocal 'launch\compact-256k.engine.log'
        ServerLog = Join-Path $StrataLocal 'runtime\launch-compact-256k.server.log'
        OpenCode = 'strata-nemochonk/nemochonk-compact-256k'
        Variants = 'off, low, high, max, greedy'
        Hint = 'Earlier Compact pack (0.2.36) 256K, MTP off; default temp 1.0 gets no MTP drafts anyway. Use gsq for the newer official GSQ-RCO-IQ3_S profile.'
    }
    '256k-mtp' = @{
        Title = 'Strata 0.2.36 Compact 256K + DMTP-5 (MTP on, reserve 3.0 GiB, tight VRAM)'
        Model = 'Compact'
        Context = '256k'
        ExpectedModel = 'nemochonk-compact'
        Strata = $true
        EngineLog = Join-Path $StrataLocal 'launch\compact-256k.engine.log'
        ServerLog = Join-Path $StrataLocal 'runtime\launch-compact-256k.server.log'
        OpenCode = 'strata-nemochonk/nemochonk-compact-256k-mtp'
        Variants = 'off, low, high, max, greedy'
        DefaultVariant = 'greedy'
        Hint = 'Model 256k-mtp defaults to greedy (temp 0) so MTP drafts occur; single full 256K sweep passed with only 482 MiB free at peak (tight VRAM).'
    }
    '128k' = @{
        Title = 'Strata 0.2.36 Compact 128K + DMTP-5 (MTP on, reserve 3.0 GiB)'
        Model = 'Compact'
        Context = '128k'
        ExpectedModel = 'nemochonk-compact'
        Strata = $true
        EngineLog = Join-Path $StrataLocal 'launch\compact-128k.engine.log'
        ServerLog = Join-Path $StrataLocal 'runtime\launch-compact-128k.server.log'
        OpenCode = 'strata-nemochonk/nemochonk-compact-128k'
        Variants = 'off, low, high, max, greedy'
        Hint = 'MTP drafts only on greedy (temp 0): use #greedy. Default temp 1.0 gets 0 drafts.'
    }
    'q8' = @{
        Title = 'llama.cpp UD-Q8_K_XL 32K (reference/eval)'
        Context = '32k'
        ExpectedModel = 'nemochonk-nano-95b-a7b-ud-q8_k_xl'
        Strata = $false
        EngineLog = Join-Path $RepoRoot "logs\$LlamaLabel-stderr.log"
        ServerLog = Join-Path $RepoRoot "logs\$LlamaLabel-stderr.log"
        OpenCode = 'llamacpp-nemochonk/nemochonk-q8kxl-32k'
        Variants = 'low, high, max'
        Hint = 'Q8 reference/eval only; slow at OpenCode-sized prompts (~24 tok/s decode).'
    }
}

function Write-Section {
    param([string]$Text)
    Write-Host ''
    Write-Host "=== $Text ===" -ForegroundColor Cyan
}

function Show-Usage {
    Write-Host ''
    Write-Host 'NemoChonk Nano 95B-A7B - one-file OpenCode launcher' -ForegroundColor Cyan
    Write-Host ''
    Write-Host 'Usage:'
    Write-Host '  .\nemochonk.ps1                    Interactive menu'
    Write-Host '  .\nemochonk.ps1 gsq                Start recommended Strata 0.2.44 GSQ-RCO-IQ3_S 256K + DMTP-5 (reserve 4.0 GiB)'
    Write-Host '  .\nemochonk.ps1 256k               Start Strata 0.2.36 Compact 256K (MTP off)'
    Write-Host '  .\nemochonk.ps1 256k-mtp           Start Strata 0.2.36 Compact 256K + DMTP-5 (MTP on, tight VRAM)'
    Write-Host '  .\nemochonk.ps1 128k               Start Strata 0.2.36 Compact 128K + DMTP-5 (MTP on)'
    Write-Host '  .\nemochonk.ps1 q8                 Start llama.cpp UD-Q8_K_XL 32K'
    Write-Host '  .\nemochonk.ps1 stop               Stop the active server'
    Write-Host '  .\nemochonk.ps1 status             Show active server + matching OpenCode model'
    Write-Host '  .\nemochonk.ps1 logs [gsq|256k|256k-mtp|128k|q8] Show recent server/engine logs'
    Write-Host '  .\nemochonk.ps1 ask "prompt"       One-shot OpenCode run (starts gsq if needed)'
    Write-Host ''
    Write-Host 'Options for ask:'
    Write-Host '  -Mode auto|gsq|256k|256k-mtp|128k|q8 Profile to use (auto = running server, else gsq)'
    Write-Host '  -Variant off|low|high|max|greedy   OpenCode model variant (q8: low/high/max only)'
    Write-Host '  -Lines 30                          Log tail size for logs'
    Write-Host '  -DryRun                            Print commands without starting anything'
    Write-Host ''
    Write-Host 'Examples:'
    Write-Host '  .\nemochonk.ps1 gsq; opencode       (pick strata-nemochonk/nemochonk-gsq-rco-iq3s-256k)'
    Write-Host '  .\nemochonk.ps1 256k-mtp; opencode   (pick strata-nemochonk/nemochonk-compact-256k-mtp)'
    Write-Host '  .\nemochonk.ps1 ask "Reply with exactly: OK"'
    Write-Host '  .\nemochonk.ps1 ask "Use MTP at 256K" -Mode 256k-mtp'
    Write-Host '  .\nemochonk.ps1 ask "Fix this bug" -Mode gsq -Variant low'
    Write-Host '  .\nemochonk.ps1 status'
    Write-Host '  .\nemochonk.ps1 stop'
    Write-Host ''
    Write-Host 'After starting, pick the printed OpenCode model in the OpenCode model picker,'
    Write-Host 'or use: opencode run --standalone --auto -m <model> "your prompt"'
    Write-Host ''
}

function Get-PortListener {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) { return $conn }
    return $null
}

function Get-ApiModels {
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/models" -Headers @{ Authorization = "Bearer $ApiKey" } -TimeoutSec 5
        return @($r.data | ForEach-Object { $_.id })
    } catch {
        return @()
    }
}

function Get-ApiHealth {
    try {
        return Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -Headers @{ Authorization = "Bearer $ApiKey" } -TimeoutSec 5
    } catch {
        return $null
    }
}

function Get-Vram {
    try {
        $line = (& nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        $parts = "$line".Split(',')
        if ($parts.Count -ge 2) {
            return [pscustomobject]@{ Used = [int]$parts[0].Trim(); Free = [int]$parts[1].Trim() }
        }
    } catch { }
    return $null
}

function Get-StrataProcesses {
    $procs = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -match 'strata-nemochonk|strata-vision|strata_control\.runtime|serve\.server' -or
        ($_.Name -match 'python' -and $_.CommandLine -match 'Strata0236|serve[\\/]server\.py')
    })
    return $procs
}

function Get-ServerState {
    $conn = Get-PortListener
    if (-not $conn) { return $null }
    $proc = $null
    try { $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$($conn.OwningProcess)" -ErrorAction SilentlyContinue } catch { }
    $models = @(Get-ApiModels)
    $apiModel = $null
    if ($models.Count -gt 0) { $apiModel = $models[0] }
    $health = Get-ApiHealth
    $ctx = $null
    if ($health -and ($health.PSObject.Properties.Name -contains 'max_context')) {
        try { $ctx = [int]$health.max_context } catch { }
    }
    if (-not $ctx -and @('nemochonk-compact', 'nemochonk-gsq-rco-iq3_s') -contains $apiModel) {
        try {
            $met = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/metrics" -Headers @{ Authorization = "Bearer $ApiKey" } -TimeoutSec 5
            if ($met.engine.max_context) { $ctx = [int]$met.engine.max_context }
        } catch { }
    }
    if (-not $ctx -and $apiModel -eq 'nemochonk-nano-95b-a7b-ud-q8_k_xl') {
        try {
            $props = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/props" -Headers @{ Authorization = "Bearer $ApiKey" } -TimeoutSec 5
            if ($props.default_generation_settings.n_ctx) { $ctx = [int]$props.default_generation_settings.n_ctx }
        } catch { }
    }
    $mtp = $null
    $drafting = $null
    $vramExperts = $null
    if (@('nemochonk-compact', 'nemochonk-gsq-rco-iq3_s') -contains $apiModel) {
        try {
            $met = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/metrics" -Headers @{ Authorization = "Bearer $ApiKey" } -TimeoutSec 5
            $mtp = $met.engine.mtp
            $vramExperts = $met.engine.vram_experts
            if ($met.engine.nemochonk -and $met.engine.nemochonk.drafting) { $drafting = $met.engine.nemochonk.drafting.on }
        } catch { }
    }
    $profile = 'unknown'
    if ($apiModel -eq 'nemochonk-compact') {
        if ($ctx -and $ctx -ge 200000) {
            if ($mtp -eq 1) { $profile = '256k-mtp' } else { $profile = '256k' }
        } elseif ($ctx -and $ctx -le 200000) {
            $profile = '128k'
        }
    } elseif ($apiModel -eq 'nemochonk-gsq-rco-iq3_s') {
        if ($ctx -and $ctx -ge 200000) { $profile = 'gsq' }
    } elseif ($apiModel -eq 'nemochonk-nano-95b-a7b-ud-q8_k_xl') {
        $profile = 'q8'
    }
    $opencode = ''
    $variants = ''
    $hint = ''
    if ($Profiles.ContainsKey($profile)) {
        $opencode = $Profiles[$profile].OpenCode
        $variants = $Profiles[$profile].Variants
        $hint = $Profiles[$profile].Hint
    }
    $procName = ''
    if ($proc) { $procName = $proc.Name }
    return [pscustomobject]@{
        Pid = $conn.OwningProcess
        ProcessName = $procName
        ApiModel = $apiModel
        Context = $ctx
        Profile = $profile
        OpenCode = $opencode
        Variants = $variants
        Hint = $hint
        Mtp = $mtp
        Drafting = $drafting
        VramExperts = $vramExperts
    }
}

function Show-Status {
    $state = Get-ServerState
    $vram = Get-Vram
    Write-Section 'Status'
    if (-not $state) {
        Write-Host "Port $Port : free (no server listening)"
        if ($vram) { Write-Host ("VRAM       : {0} MiB used / {1} MiB free" -f $vram.Used, $vram.Free) }
        $left = @(Get-StrataProcesses)
        if ($left.Count -gt 0) {
            Write-Host ('Leftover Strata processes detected: ' + (($left | ForEach-Object { "$($_.Name)($($_.ProcessId))" }) -join ', ')) -ForegroundColor Yellow
            Write-Host 'Run: .\nemochonk.ps1 stop'
        } elseif (Test-Path (Join-Path $RepoRoot "logs\$LlamaLabel.pid")) {
            Write-Host 'A llama.cpp PID file exists; run .\nemochonk.ps1 stop if it is stale.' -ForegroundColor Yellow
        }
        Write-Host 'Start      : .\nemochonk.ps1 gsq    (recommended)  |  .\nemochonk.ps1 256k  |  .\nemochonk.ps1 256k-mtp  |  .\nemochonk.ps1 128k  |  .\nemochonk.ps1 q8'
        return
    }
    Write-Host ("Port $Port : listening (pid {0}, {1})" -f $state.Pid, $state.ProcessName)
    if ($vram) { Write-Host ("VRAM       : {0} MiB used / {1} MiB free" -f $vram.Used, $vram.Free) }
    if ($state.ApiModel) { Write-Host ("API model  : {0} (context {1})" -f $state.ApiModel, $state.Context) }
    else { Write-Host 'API model  : not responding yet on /v1/models' -ForegroundColor Yellow }
    if ($state.Profile -ne 'unknown') {
        Write-Host ("Profile    : {0}" -f $state.Profile)
        Write-Host ("OpenCode   : {0}" -f $state.OpenCode) -ForegroundColor Green
        Write-Host ("Variants   : {0}" -f $state.Variants)
        Write-Host ("Hint       : {0}" -f $state.Hint)
        if ($state.Profile -eq '256k-mtp') {
            Write-Host 'Warning    : tight VRAM profile (measured min free 482 MiB at 240K prompt).' -ForegroundColor Yellow
        }
        if (@('nemochonk-compact', 'nemochonk-gsq-rco-iq3_s') -contains $state.ApiModel) {
            Write-Host ("MTP metrics: mtp={0}, drafting={1}, vram_experts={2}" -f $state.Mtp, $state.Drafting, $state.VramExperts)
        }
        Write-Host ''
        Write-Host 'Use in OpenCode:'
        Write-Host ("  opencode                         (then pick {0})" -f $state.OpenCode)
        Write-Host ("  opencode run --standalone --auto -m '{0}' `"Reply with exactly: OK`"" -f $state.OpenCode)
        if (@('128k', '256k-mtp') -contains $state.Profile) {
            Write-Host ("  MTP drafts only: -m '{0}#greedy' `"<prompt>`"" -f $state.OpenCode)
        }
        Write-Host 'Stop: .\nemochonk.ps1 stop'
    } else {
        Write-Host 'OpenCode   : unknown (server does not match a known NemoChonk profile)' -ForegroundColor Yellow
        Write-Host 'Use .\nemochonk.ps1 stop if this is a stale/wrong server on port 18096.'
    }
}

function Get-EngineSection {
    param([string]$Path, [int]$MinStartIndex)
    if (-not (Test-Path $Path)) { return @() }
    $all = @(Get-Content -Path $Path -Encoding UTF8)
    $start = -1
    for ($i = $all.Count - 1; $i -ge $MinStartIndex; $i--) {
        if ($all[$i] -match 'engine started') { $start = $i; break }
    }
    if ($start -lt 0) { return @() }
    return @($all[$start..($all.Count - 1)])
}

function Stop-StrataServer {
    if (-not (Test-Path $StrataCmd)) { throw "Strata launcher not found: $StrataCmd" }
    $old = $env:STRATA_DATA_DIR
    $env:STRATA_DATA_DIR = $StrataHome
    try {
        $out = @(& $StrataCmd launch --stop --output human 2>&1 | ForEach-Object { "$_" })
    } finally {
        if ($null -eq $old) { Remove-Item Env:STRATA_DATA_DIR -ErrorAction SilentlyContinue } else { $env:STRATA_DATA_DIR = $old }
    }
    $out | Select-Object -Last 6 | ForEach-Object { Write-Host "  $_" }
}

function Stop-LlamaServer {
    param([Nullable[int]]$TargetPid)
    $pidFile = Join-Path $RepoRoot "logs\$LlamaLabel.pid"
    if (Test-Path $pidFile) {
        try {
            & $StopLlama -Label $LlamaLabel | ForEach-Object { Write-Host "  $_" }
            return
        } catch {
            Write-Host "stop_nemochonk.ps1 fallback: $($_.Exception.Message)" -ForegroundColor Yellow
        }
    }
    if ($TargetPid) {
        $p = Get-CimInstance Win32_Process -Filter "ProcessId=$TargetPid" -ErrorAction SilentlyContinue
        if ($p -and $p.Name -eq 'llama-server.exe') {
            Stop-Process -Id $TargetPid -Force -ErrorAction SilentlyContinue
            return
        }
    }
    Write-Host 'No running llama.cpp server found.' -ForegroundColor Yellow
}

function Stop-Active {
    $conn = Get-PortListener
    $strataProcs = @(Get-StrataProcesses)
    $llamaPidFile = Join-Path $RepoRoot "logs\$LlamaLabel.pid"
    $llamaPid = $null
    $didStop = $false
    $stoppedStrata = $false
    if ($conn) {
        $proc = $null
        try { $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$($conn.OwningProcess)" -ErrorAction SilentlyContinue } catch { }
        $pname = ''
        if ($proc) { $pname = $proc.Name }
        if ($pname -eq 'llama-server.exe') {
            $llamaPid = [int]$conn.OwningProcess
            Write-Host "Stopping llama.cpp server (pid $($conn.OwningProcess)) ..."
            Stop-LlamaServer -TargetPid $llamaPid
            $didStop = $true
        } elseif ($strataProcs.Count -gt 0 -or $pname -match 'python|strata|serve') {
            Write-Host "Stopping Strata server (pid $($conn.OwningProcess)) ..."
            Stop-StrataServer
            $didStop = $true
            $stoppedStrata = $true
        } else {
            $shown = if ($pname) { $pname } else { 'unknown' }
            Write-Host "Port $Port is owned by an unrecognized process ($shown, pid $($conn.OwningProcess)); refusing to kill it." -ForegroundColor Red
            return $false
        }
    } else {
        if ($strataProcs.Count -gt 0) {
            Write-Host 'Stopping leftover Strata processes ...'
            Stop-StrataServer
            $didStop = $true
            $stoppedStrata = $true
        }
        if (Test-Path $llamaPidFile) {
            $rawPid = (Get-Content $llamaPidFile -Raw).Trim()
            $parsed = 0
            if ($rawPid -and [int]::TryParse($rawPid, [ref]$parsed)) {
                $lp = Get-Process -Id $parsed -ErrorAction SilentlyContinue
                if ($lp) {
                    $llamaPid = $parsed
                    Write-Host "Stopping llama.cpp server (pid $parsed) ..."
                    Stop-LlamaServer -TargetPid $parsed
                    $didStop = $true
                } else {
                    Remove-Item $llamaPidFile -ErrorAction SilentlyContinue
                }
            } else {
                Remove-Item $llamaPidFile -ErrorAction SilentlyContinue
            }
        }
        if (-not $didStop) {
            Write-Host "Nothing to stop: port $Port is free and no known NemoChonk server process is running."
            return $true
        }
    }
    $deadline = (Get-Date).AddSeconds(45)
    do {
        Start-Sleep -Milliseconds 800
        $busy = Get-PortListener
        $sp = @(Get-StrataProcesses)
        $llamaAlive = $false
        if ($llamaPid) { $llamaAlive = [bool](Get-Process -Id $llamaPid -ErrorAction SilentlyContinue) }
    } while ((Get-Date) -lt $deadline -and ($busy -or $sp.Count -gt 0 -or $llamaAlive))
    if ($busy -or $sp.Count -gt 0 -or $llamaAlive) {
        Write-Host "Warning: cleanup did not finish within 45 s. Check processes manually." -ForegroundColor Yellow
        return $false
    }
    if ($stoppedStrata) {
        # Give Windows a moment to release pinned mappings before a relaunch.
        Start-Sleep -Seconds 5
    }
    Write-Host "Stopped. Port $Port is free." -ForegroundColor Green
    return $true
}

function Start-Strata {
    param([string]$Profile)
    $cfg = $Profiles[$Profile]
    if (-not (Test-Path $StrataCmd)) {
        Write-Host "Strata launcher not found: $StrataCmd" -ForegroundColor Red
        return $false
    }
    $state = Get-ServerState
    if ($state) {
        if ($state.Profile -eq $Profile -and $state.OpenCode) {
            Write-Host "Already running: $($cfg.Title)" -ForegroundColor Green
            Show-Status
            return $true
        }
        Write-Host "Port $Port is busy (pid $($state.Pid), model $($state.ApiModel), profile $($state.Profile))." -ForegroundColor Yellow
        Write-Host 'Run .\nemochonk.ps1 stop first.'
        return $false
    }
    $left = @(Get-StrataProcesses)
    if ($left.Count -gt 0) {
        Write-Host 'Leftover Strata processes found; stopping them before launch ...' -ForegroundColor Yellow
        Stop-StrataServer
        $deadline = (Get-Date).AddSeconds(30)
        do {
            Start-Sleep -Milliseconds 800
            $left = @(Get-StrataProcesses)
        } while ((Get-Date) -lt $deadline -and $left.Count -gt 0)
        if ($left.Count -gt 0) { Write-Host 'Strata processes did not exit in time.' -ForegroundColor Red; return $false }
        Start-Sleep -Seconds 5
    }
    $argsList = @(
        'launch',
        '--family', 'nemochonk',
        '--model', $cfg.Model,
        '--context', $cfg.Context,
        '--data-dir', $StrataDataDir,
        '--port', "$Port",
        '--parallel', '1',
        '--api-key', $ApiKey,
        '--tune', 'skip',
        '--access', 'local',
        '--vision', 'cpu',
        '--no-tui',
        '--yes'
    )
    if ($Profile -eq '256k') {
        $argsList += @('--mtp', 'off', '--set', 'NCX_RESERVE_GIB=4.0')
    } elseif ($Profile -eq 'gsq') {
        $argsList += @('--mtp', 'on', '--set', 'NCX_RESERVE_GIB=4.0')
    } else {
        $argsList += @('--mtp', 'on', '--set', 'NCX_RESERVE_GIB=3.0')
    }
    $argsList += @('--output', 'human')
    if ($DryRun) {
        Write-Host 'DRY RUN - no server started.'
        Write-Host "  `$env:STRATA_DATA_DIR = '$StrataHome'"
        Write-Host "  `"$StrataCmd`" $($argsList -join ' ')"
        Write-Host "  OpenCode model: $($cfg.OpenCode)"
        if ($cfg.DefaultVariant) { Write-Host "  MTP drafts only: $($cfg.OpenCode)#$($cfg.DefaultVariant)" }
        return $true
    }
    if ($Profile -eq '256k-mtp') {
        Write-Host 'WARNING: 256K MTP-on reserve 3.0 is a tight-VRAM profile (measured min free 482 MiB at 240K prompt).' -ForegroundColor Yellow
    }
    $engineLog = $cfg.EngineLog
    $before = 0
    if (Test-Path $engineLog) { $before = (Get-Content -Path $engineLog -Encoding UTF8).Count }
    Write-Host ("Starting {0} ... first load takes about 30-75 s." -f $cfg.Title) -ForegroundColor Cyan
    $oldData = $env:STRATA_DATA_DIR
    $env:STRATA_DATA_DIR = $StrataHome
    $out = @()
    $code = 1
    try {
        $out = @(& $StrataCmd @argsList 2>&1 | ForEach-Object { "$_" })
        $code = $LASTEXITCODE
    } finally {
        if ($null -eq $oldData) { Remove-Item Env:STRATA_DATA_DIR -ErrorAction SilentlyContinue } else { $env:STRATA_DATA_DIR = $oldData }
    }
    if ($code -ne 0) {
        Write-Host "Strata launch failed (exit $code). Last output:" -ForegroundColor Red
        $out | Select-Object -Last 20 | ForEach-Object { Write-Host "  $_" }
        return $false
    }
    $ok = $false
    $section = @()
    $bad = @()
    $deadline = (Get-Date).AddSeconds(120)
    do {
        Start-Sleep -Milliseconds 800
        $section = @(Get-EngineSection -Path $engineLog -MinStartIndex $before)
        $bad = @($section | Where-Object { $_ -match 'pinned RAM 0\.00 GiB|experts remain on pageable/PACK|allocation failed \(resource already mapped\)' })
        if ($bad.Count -gt 0) { break }
        $hasReady = @($section | Where-Object { $_ -match '^\[ncx\] READY:' }).Count -gt 0
        if ($hasReady) {
            $models = @(Get-ApiModels)
            if ($models -contains $cfg.ExpectedModel) { $ok = $true; break }
        }
    } while ((Get-Date) -lt $deadline)
    if ($bad.Count -gt 0 -or -not $ok) {
        if ($bad.Count -gt 0) {
            Write-Host 'Engine fell back to pageable/PACK (pinned RAM allocation failed); stopping it. This state is unmeasured.' -ForegroundColor Red
        } else {
            Write-Host 'Server did not become ready in time.' -ForegroundColor Red
        }
        $section | Select-Object -Last 25 | ForEach-Object { Write-Host "  $_" }
        if (Test-Path $cfg.ServerLog) {
            Write-Host 'Server log tail:'
            Get-Content -Path $cfg.ServerLog -Encoding UTF8 -Tail 10 | ForEach-Object { Write-Host "  $_" }
        }
        try {
            if ((Get-PortListener) -or (@(Get-StrataProcesses).Count -gt 0)) { Stop-StrataServer }
        } catch { }
        return $false
    }
    if (@('gsq', '128k', '256k-mtp') -contains $Profile) {
        $hasDmtp = @($section | Where-Object { $_ -match 'DMTP-5 loaded' }).Count -gt 0
        if (-not $hasDmtp) { Write-Host 'Warning: DMTP-5 loaded line was not found in the engine log.' -ForegroundColor Yellow }
    }
    Start-Sleep -Seconds 2
    Write-Host 'Server READY.' -ForegroundColor Green
    Show-Status
    return $true
}

function Start-Q8 {
    $cfg = $Profiles['q8']
    $state = Get-ServerState
    if ($state) {
        if ($state.Profile -eq 'q8') {
            Write-Host 'Already running: llama.cpp UD-Q8_K_XL 32K' -ForegroundColor Green
            Show-Status
            return $true
        }
        Write-Host "Port $Port is busy (pid $($state.Pid), model $($state.ApiModel)). Run .\nemochonk.ps1 stop first." -ForegroundColor Yellow
        return $false
    }
    $left = @(Get-StrataProcesses)
    if ($left.Count -gt 0) {
        Write-Host 'Leftover Strata processes found. Run .\nemochonk.ps1 stop first.' -ForegroundColor Yellow
        return $false
    }
    if ($DryRun) {
        Write-Host 'DRY RUN - no server started.'
        Write-Host "  .\scripts\start_nemochonk.ps1 -Label $LlamaLabel -Run"
        Write-Host "  OpenCode model: $($cfg.OpenCode)"
        return $true
    }
    if (-not (Test-Path $StartLlama)) { Write-Host "Missing helper: $StartLlama" -ForegroundColor Red; return $false }
    Write-Host 'Starting llama.cpp UD-Q8_K_XL 32K ... first load takes about 40-60 s.' -ForegroundColor Cyan
    & $StartLlama -Label $LlamaLabel -Run 2>&1 | ForEach-Object { Write-Host "$_" }
    $deadline = (Get-Date).AddSeconds(30)
    $ok = $false
    do {
        Start-Sleep -Milliseconds 800
        $models = @(Get-ApiModels)
        if ($models -contains $cfg.ExpectedModel) { $ok = $true; break }
    } while ((Get-Date) -lt $deadline)
    if (-not $ok) {
        Write-Host 'llama.cpp server did not become ready or /v1/models returned an unexpected model.' -ForegroundColor Red
        return $false
    }
    Write-Host 'Server READY.' -ForegroundColor Green
    Show-Status
    return $true
}

function Show-Logs {
    param([string]$Profile)
    if (-not $Profile) {
        $state = Get-ServerState
        if ($state -and @('gsq', '256k', '256k-mtp', '128k', 'q8') -contains $state.Profile) { $Profile = $state.Profile }
        else { $Profile = 'gsq' }
    }
    $Profile = $Profile.ToLowerInvariant()
    if (-not $Profiles.ContainsKey($Profile)) {
        Write-Host "Unknown profile '$Profile' (use gsq, 256k, 256k-mtp, 128k or q8)." -ForegroundColor Red
        return
    }
    $cfg = $Profiles[$Profile]
    Write-Section ("Logs: {0}" -f $cfg.Title)
    if ($cfg.Strata) {
        if (Test-Path $cfg.EngineLog) {
            Write-Host "--- Engine log: $($cfg.EngineLog) (tail $Lines) ---"
            Get-Content -Path $cfg.EngineLog -Encoding UTF8 -Tail $Lines | ForEach-Object { Write-Host $_ }
        } else { Write-Host "Engine log not found: $($cfg.EngineLog)" -ForegroundColor Yellow }
        if (Test-Path $cfg.ServerLog) {
            Write-Host "--- Server log: $($cfg.ServerLog) (tail $Lines) ---"
            Get-Content -Path $cfg.ServerLog -Encoding UTF8 -Tail $Lines | ForEach-Object { Write-Host $_ }
        } else { Write-Host "Server log not found: $($cfg.ServerLog)" -ForegroundColor Yellow }
    } else {
        $log = Join-Path $RepoRoot "logs\$LlamaLabel-stderr.log"
        if (Test-Path $log) {
            Write-Host "--- llama.cpp stderr: $log (tail $Lines) ---"
            Get-Content -Path $log -Encoding UTF8 -Tail $Lines | ForEach-Object { Write-Host $_ }
        } else { Write-Host "Log not found: $log" -ForegroundColor Yellow }
    }
}

function Invoke-Ask {
    param([string]$Prompt, [string]$RequestedMode, [string]$VariantName)
    if (-not $Prompt) {
        Write-Host 'Usage: .\nemochonk.ps1 ask "your prompt" [-Mode gsq|256k|256k-mtp|128k|q8] [-Variant off|low|high|max|greedy]' -ForegroundColor Yellow
        return $false
    }
    $state = Get-ServerState
    $profile = $null
    if ($state) {
        if (@('gsq', '256k', '256k-mtp', '128k', 'q8') -notcontains $state.Profile) {
            Write-Host "A server is listening, but model/context could not be matched (model=$($state.ApiModel), context=$($state.Context)). Run .\nemochonk.ps1 status." -ForegroundColor Red
            return $false
        }
        if ($RequestedMode -ne 'auto' -and $RequestedMode -ne $state.Profile) {
            Write-Host "Running server is profile $($state.Profile) (model $($state.ApiModel)), not $RequestedMode. Run .\nemochonk.ps1 stop first." -ForegroundColor Yellow
            return $false
        }
        $profile = $state.Profile
    } else {
        if ($RequestedMode -eq 'auto') { $profile = 'gsq' } else { $profile = $RequestedMode }
        if ($DryRun) {
            $cfg = $Profiles[$profile]
            $effVariant = $VariantName
            if (-not $effVariant -and $cfg.DefaultVariant) { $effVariant = $cfg.DefaultVariant }
            $suffix = ''
            if ($effVariant) { $suffix = "#$effVariant" }
            Write-Host 'DRY RUN - no server started.'
            Write-Host ("  would start profile {0}, then: opencode run --standalone --auto -m '{1}{2}' `"<prompt>`"" -f $profile, $cfg.OpenCode, $suffix)
            return $true
        }
        Write-Host "No server is running; starting profile '$profile' for this ask ..." -ForegroundColor Cyan
        if ($Profiles[$profile].Strata) { $started = Start-Strata -Profile $profile }
        else { $started = Start-Q8 }
        if (-not $started) { return $false }
    }
    $cfg = $Profiles[$profile]
    if (-not $VariantName -and $cfg.DefaultVariant) { $VariantName = $cfg.DefaultVariant }
    if ($profile -eq 'q8') { $allowed = @('low', 'high', 'max') }
    else { $allowed = @('off', 'low', 'high', 'max', 'greedy') }
    if ($VariantName -and ($allowed -notcontains $VariantName)) {
        Write-Host "Variant '$VariantName' is not supported for profile $profile (allowed: $($allowed -join ', '))." -ForegroundColor Red
        return $false
    }
    $modelRef = $cfg.OpenCode
    if ($VariantName) { $modelRef = "$modelRef#$VariantName" }
    if ($DryRun) {
        Write-Host 'DRY RUN - would run:'
        Write-Host "  opencode run --standalone --auto -m '$modelRef' `"<prompt>`""
        return $true
    }
    Write-Host ("Asking OpenCode model {0} ..." -f $modelRef) -ForegroundColor Cyan
    $oldKey = $env:STRATA_API_KEY
    $env:STRATA_API_KEY = $ApiKey
    $oldEap = $ErrorActionPreference
    $code = 1
    try {
        # opencode.cmd writes ANSI/progress lines to stderr; keep them as text.
        $ErrorActionPreference = 'Continue'
        & opencode run --standalone --auto -m $modelRef $Prompt 2>&1 | ForEach-Object { Write-Host "$_" }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $oldEap
        if ($null -eq $oldKey) { Remove-Item Env:STRATA_API_KEY -ErrorAction SilentlyContinue } else { $env:STRATA_API_KEY = $oldKey }
    }
    Write-Host ("opencode exit={0}. Server stays running; stop with .\nemochonk.ps1 stop" -f $code)
    return ($code -eq 0)
}

function Show-Menu {
    Write-Host ''
    Write-Host 'NemoChonk Nano 95B-A7B - OpenCode one-file launcher' -ForegroundColor Cyan
    Write-Host '  1) Start GSQ-RCO-IQ3_S 256K Strata 0.2.44 + DMTP-5 (recommended; reserve 4.0)'
    Write-Host '  2) Start Compact 256K Strata 0.2.36 (MTP off)'
    Write-Host '  3) Start Compact 256K Strata 0.2.36 + DMTP-5 (MTP on, tight VRAM; #greedy for drafts)'
    Write-Host '  4) Start Compact 128K Strata 0.2.36 + DMTP-5 (MTP on; #greedy for drafts)'
    Write-Host '  5) Start llama.cpp Q8 32K (reference/eval, slow)'
    Write-Host '  6) Status'
    Write-Host '  7) Stop active server'
    Write-Host '  8) Ask one-shot via OpenCode'
    Write-Host '  9) Show logs'
    Write-Host '  0) Exit'
    $choice = Read-Host 'Choose 0-9 [1]'
    if ([string]::IsNullOrWhiteSpace($choice)) { $choice = '1' }
    switch ($choice.Trim()) {
        '1' { $ok = Start-Strata -Profile 'gsq' }
        '2' { $ok = Start-Strata -Profile '256k' }
        '3' { $ok = Start-Strata -Profile '256k-mtp' }
        '4' { $ok = Start-Strata -Profile '128k' }
        '5' { $ok = Start-Q8 }
        '6' { Show-Status; $ok = $true }
        '7' { $ok = Stop-Active }
        '8' {
            $p = Read-Host 'Prompt'
            if ($p) { $ok = Invoke-Ask -Prompt $p -RequestedMode 'auto' -VariantName '' } else { $ok = $false }
        }
        '9' { Show-Logs -Profile ''; $ok = $true }
        default { Write-Host 'Bye.'; $ok = $true }
    }
    if (-not $ok) { exit 1 }
}

$act = $Action.ToLowerInvariant()
$ok = $true
switch ($act) {
    '' { Show-Menu; exit 0 }
    'help' { Show-Usage; exit 0 }
    '-h' { Show-Usage; exit 0 }
    '--help' { Show-Usage; exit 0 }
    'gsq' { $ok = Start-Strata -Profile 'gsq' }
    '256k' { $ok = Start-Strata -Profile '256k' }
    '256k-mtp' { $ok = Start-Strata -Profile '256k-mtp' }
    '128k' { $ok = Start-Strata -Profile '128k' }
    'q8' { $ok = Start-Q8 }
    'start' {
        $p = 'gsq'
        if ($Argument) { $p = $Argument.ToLowerInvariant() }
        if (@('gsq', '256k', '256k-mtp', '128k', 'q8') -notcontains $p) {
            Write-Host "Use: .\nemochonk.ps1 start gsq|256k|256k-mtp|128k|q8" -ForegroundColor Red
            exit 2
        }
        if ($p -eq 'q8') { $ok = Start-Q8 } else { $ok = Start-Strata -Profile $p }
    }
    'stop' { $ok = Stop-Active }
    'status' { Show-Status; $ok = $true }
    'logs' {
        $p = $Argument
        if (-not $p -and $Mode -ne 'auto') { $p = $Mode }
        Show-Logs -Profile $p
        $ok = $true
    }
    'ask' { $ok = Invoke-Ask -Prompt $Argument -RequestedMode $Mode -VariantName $Variant }
    default {
        Write-Host "Unknown action '$Action'." -ForegroundColor Red
        Show-Usage
        exit 2
    }
}
if (-not $ok) { exit 1 }
exit 0
