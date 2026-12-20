# start_nemochonk.ps1 - start NemoChonk Nano 95B-A7B Preview (UD-Q8_K_XL)
# on llama.cpp CUDA for the local RTX 4090 audit.
# Dry run by default; pass -Run to start. Refuses a busy port and waits for
# /health, /v1/models and the VRAM threshold before reporting READY.
param(
    [string]$ModelFile = '',
    [string]$MmprojFile = '',
    [string]$ModelPath = '',
    [string]$MmprojPath = '',
    [int]$Port = 0,
    [string]$BindHost = '',
    [string]$LlamaDir = '',
    [string]$ModelsDir = '',
    [int]$Context = 0,
    [string]$GpuLayers = '99',
    [int]$NCpuMoe = 999,
    [int]$Threads = 16,
    [int]$BatchSize = 2048,
    [int]$UbatchSize = 512,
    [string]$KvType = 'q8_0',
    [ValidateSet('auto', 'none', 'mmap', 'dio')]
    [string]$LoadMode = 'auto',
    [ValidateSet('on', 'off')]
    [string]$Fit = 'off',
    [ValidateSet('low', 'high', 'max')]
    [string]$ReasoningEffort = 'high',
    [int]$Seed = 42,
    [switch]$NoMmproj,
    [switch]$NoCpuMoe,
    [switch]$NoMmprojOffload,
    [string]$ExtraArgs = '',
    [string]$Label = '',
    [int]$ReadyTimeoutSeconds = 1800,
    [int]$MinVramMiB = 8000,
    [switch]$Run
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'config-resolve.ps1')

$LlamaDir = Resolve-NemoChonkConfigString -Name 'LlamaDir' -HasCli ($PSBoundParameters.ContainsKey('LlamaDir')) -CliValue $LlamaDir `
    -EnvName 'LLAMA_BIN_DIR' -ConfigKey 'llama_bin_dir' -FallbackKey 'llama_server_bin' -ExampleKey 'llama_bin_dir (or llama_server_bin)'
$ModelsDir = Resolve-NemoChonkConfigString -Name 'ModelsDir' -HasCli ($PSBoundParameters.ContainsKey('ModelsDir')) -CliValue $ModelsDir `
    -EnvName 'NEMOCHONK_MODELS_DIR' -ConfigKey 'models_dir' -ExampleKey 'models_dir'
$ModelFile = Resolve-NemoChonkConfigString -Name 'ModelFile' -HasCli ($PSBoundParameters.ContainsKey('ModelFile')) -CliValue $ModelFile `
    -EnvName 'NEMOCHONK_MODEL_FILE' -ConfigKey 'model_file' -ExampleKey 'model_file' `
    -DefaultValue 'UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf'
$MmprojFile = Resolve-NemoChonkConfigString -Name 'MmprojFile' -HasCli ($PSBoundParameters.ContainsKey('MmprojFile')) -CliValue $MmprojFile `
    -EnvName 'NEMOCHONK_MMPROJ_FILE' -ConfigKey 'mmproj_file' -ExampleKey 'mmproj_file' `
    -DefaultValue 'mmproj-BF16.gguf'
$resolvedHost = Resolve-NemoChonkConfigString -Name 'BindHost' -HasCli ($PSBoundParameters.ContainsKey('BindHost')) -CliValue $BindHost `
    -EnvName 'NEMOCHONK_HOST' -ConfigKey 'default_host' -ExampleKey 'default_host' -DefaultValue '127.0.0.1'
$resolvedAlias = Resolve-NemoChonkConfigString -Name 'Alias' -HasCli $false -CliValue '' `
    -EnvName 'NEMOCHONK_ALIAS' -ConfigKey 'alias' -ExampleKey 'alias' -DefaultValue 'nemochonk-nano-95b-a7b-ud-q8_k_xl'
$portText = Resolve-NemoChonkConfigString -Name 'Port' -HasCli ($PSBoundParameters.ContainsKey('Port')) -CliValue $(if ($Port -gt 0) { [string]$Port } else { '' }) `
    -EnvName 'NEMOCHONK_PORT' -ConfigKey 'default_port' -ExampleKey 'default_port' -DefaultValue '18096'
$Port = [int]$portText
if ($Port -lt 1 -or $Port -gt 65535) { throw "Invalid Port '$portText'." }
if (-not $PSBoundParameters.ContainsKey('Context')) {
    $ctxText = Resolve-NemoChonkConfigString -Name 'Context' -HasCli $false -CliValue '' `
        -EnvName 'NEMOCHONK_CONTEXT' -ConfigKey 'context' -ExampleKey 'context' -DefaultValue '32768'
    $Context = [int]$ctxText
}
if ($Context -lt 1) { throw "Invalid Context '$Context'." }
if ($NoCpuMoe) { $NCpuMoe = 0 }

$modelRel = $ModelFile -replace '/', '\'
$modelPath = if ($ModelPath) { $ModelPath } else { Join-Path $ModelsDir $modelRel }
$mmprojPath = if ($MmprojPath) { $MmprojPath } else { Join-Path $ModelsDir $MmprojFile }
$exe = Join-Path $LlamaDir 'llama-server.exe'
if (-not $Label) { $Label = "nemochonk-q8kxl-ctx$Context" }
$RepoRoot = Split-Path -Parent $PSScriptRoot
$logs = Join-Path $RepoRoot 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$outLog = Join-Path $logs "$Label-stdout.log"
$errLog = Join-Path $logs "$Label-stderr.log"
$pidPath = Join-Path $logs "$Label.pid"
$cfgPath = Join-Path $logs "$Label-launch.json"

$required = @($exe, $modelPath, (Join-Path $LlamaDir 'ggml-cuda.dll'))
if (-not $NoMmproj) { $required += $mmprojPath }
foreach ($p in $required) {
    if (-not (Test-Path $p)) { throw "Missing required file: $p" }
}

$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    if ($Run) { throw "Port $Port is already in use (pid $($busy[0].OwningProcess)); refusing to start." }
    Write-Host "Port $Port is already in use (pid $($busy[0].OwningProcess))." -ForegroundColor Yellow
}

$argsList = @(
    '--model', $modelPath,
    '--alias', $resolvedAlias,
    '--host', $resolvedHost,
    '--port', "$Port",
    '--ctx-size', "$Context",
    '--n-gpu-layers', "$GpuLayers",
    '--threads', "$Threads",
    '--threads-batch', "$Threads",
    '--batch-size', "$BatchSize",
    '--ubatch-size', "$UbatchSize",
    '--flash-attn', 'on',
    '--cache-type-k', $KvType,
    '--cache-type-v', $KvType,
    '--fit', $Fit,
    '--load-mode', $LoadMode,
    '--cache-ram', '0',
    '--parallel', '1',
    '--no-context-shift',
    '--jinja',
    '--reasoning-format', 'auto',
    '--reasoning-effort', $ReasoningEffort,
    '--temp', '1.0',
    '--top-p', '1.0',
    '--top-k', '0',
    '--min-p', '0.005',
    '--seed', "$Seed",
    '--metrics'
)
if (-not $NoMmproj) {
    $argsList += @('--mmproj', $mmprojPath)
    if ($NoMmprojOffload) { $argsList += '--no-mmproj-offload' }
}
if ($NCpuMoe -gt 0) { $argsList += @('--n-cpu-moe', "$NCpuMoe") }
if ($ExtraArgs) {
    $extra = $ExtraArgs -split '\s+' | Where-Object { $_ -ne '' }
    $argsList += $extra
}

$modelInfo = Get-Item $modelPath
$mmprojInfo = if (-not $NoMmproj) { Get-Item $mmprojPath } else { $null }
$launch = [ordered]@{
    engine_label = 'llama.cpp-b13559-NemoChonk-Nano-95B-A7B-UD-Q8_K_XL'
    llama_build = 'b13559'
    quant = 'UD-Q8_K_XL'
    alias = $resolvedAlias
    exe = $exe
    args = $argsList
    model = $modelPath
    model_shard_1_bytes = $modelInfo.Length
    model_shard_1_sha256_expected = '6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392'
    mmproj = if ($NoMmproj) { $null } else { $mmprojPath }
    mmproj_bytes = if ($mmprojInfo) { $mmprojInfo.Length } else { $null }
    mmproj_offload = if ($NoMmproj) { $null } else { -not $NoMmprojOffload }
    context = $Context
    kv_type = $KvType
    gpu_layers = $GpuLayers
    n_cpu_moe = $NCpuMoe
    fit = $Fit
    load_mode = $LoadMode
    threads = $Threads
    batch_size = $BatchSize
    ubatch_size = $UbatchSize
    reasoning_effort_default = $ReasoningEffort
    seed = $Seed
    port = $Port
    host = $resolvedHost
    started_at = (Get-Date).ToString('s')
}
$launch | ConvertTo-Json -Depth 6 | Set-Content $cfgPath -Encoding utf8

Write-Host 'Mistral 5 Nano / NemoChonk Nano 95B-A7B local audit server' -ForegroundColor Cyan
Write-Host "  quant     : UD-Q8_K_XL (2 shards; first shard $($ModelFile))"
Write-Host "  alias     : $resolvedAlias"
Write-Host "  url       : http://$resolvedHost`:$Port/v1"
Write-Host "  context   : $Context ; kv=$KvType ; ngl=$GpuLayers ; n-cpu-moe=$NCpuMoe ; mmproj=$([bool](-not $NoMmproj)) ; load-mode=$LoadMode"
Write-Host "  engine    : $exe"
Write-Host "  config    : $cfgPath"
Write-Host "  stdout    : $outLog"
Write-Host "  stderr    : $errLog (llama.cpp logs go to stderr)"
Write-Host "  command   : $exe $($argsList -join ' ')"

if (-not $Run) {
    Write-Host 'DRY RUN: nothing started. Re-run with -Run.' -ForegroundColor Yellow
    exit 0
}

$env:PATH = $LlamaDir + ';' + $env:PATH
Remove-Item $outLog, $errLog, $pidPath -ErrorAction SilentlyContinue
$proc = Start-Process -FilePath $exe -ArgumentList $argsList -WorkingDirectory $LlamaDir -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $outLog -RedirectStandardError $errLog
$proc.Id | Set-Content $pidPath -Encoding ascii

$deadline = (Get-Date).AddSeconds($ReadyTimeoutSeconds)
$ready = $false
$lastVram = 0
while ((Get-Date) -lt $deadline) {
    if ($proc.HasExited) { break }
    Start-Sleep -Seconds 3
    try {
        $health = Invoke-WebRequest "http://$resolvedHost`:$Port/health" -TimeoutSec 5 -UseBasicParsing
        if ($health.StatusCode -ne 200) { continue }
        $models = Invoke-RestMethod "http://$resolvedHost`:$Port/v1/models" -TimeoutSec 5
        if (-not $models.data[0].id) { continue }
        $lastVram = [int](& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1)
        if ($lastVram -ge $MinVramMiB) { $ready = $true; break }
    } catch { }
}

if (-not $ready) {
    Write-Host "NemoChonk server did not become ready (pid $($proc.Id), exited=$($proc.HasExited), vram=${lastVram} MiB)." -ForegroundColor Red
    if (Test-Path $outLog) { Get-Content $outLog -Tail 20 | ForEach-Object { "out| $_" } }
    if (Test-Path $errLog) { Get-Content $errLog -Tail 60 | ForEach-Object { "err| $_" } }
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    Remove-Item $pidPath -ErrorAction SilentlyContinue
    exit 1
}

Start-Sleep -Seconds 2
$m = (Invoke-RestMethod "http://$resolvedHost`:$Port/v1/models" -TimeoutSec 10).data[0]
$used = [int](& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1)
$free = [int](& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1)
Write-Host ("READY pid={0} model={1} vram_used={2} MiB vram_free={3} MiB url=http://{4}:{5}/ config={6}" -f $proc.Id, $m.id, $used, $free, $resolvedHost, $Port, $cfgPath) -ForegroundColor Green
exit 0
