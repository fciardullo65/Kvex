# ============================================================================
#  S2 validation campaign: the MoE expert fill as an explicit graph op
#  (GGML_OP_MOE_FILL, flag --moe-fill-op, default off)
#
#  Run this AFTER stopping the 27B inference server (port 8082): the campaign
#  needs ~15.75 GB free on GPU0 and ~11.8 GB on GPU1 (preflight below).
#  Restart the 27B server only after the campaign finishes (SUMMARY.txt).
#
#  Steps (resumable via .done markers in results\s2\):
#   1. preflight: VRAM, port 8100, binaries, backup of the aborted R64_H
#   2. R64_G with the flag OFF  (new binary, baseline path)  -> R64_G_s2off
#   3. R64_G with the flag ON   (--moe-fill-op)              -> R64_G_s2on
#   4. R64_H with the flag ON   (targeted: the MoE split assert must be gone)
#   5. llama-cli MoE hit/miss/bytes stats, OFF vs ON (graceful exit -> log_stats)
#   6. summary: results\s2\SUMMARY.txt
#
#  Expected results:
#   - R64_G off: anchor ok, determinism ok (validates the rebuilt binary)
#   - R64_G on : req1.txt byte-identical to the off run, same hit/miss,
#                decode t/s within noise
#   - R64_H on : request completes (no "selected in the same split" abort),
#                the loud [KVEX] fallthrough log appears (S1c: expected until S1b)
# ============================================================================
param(
    [switch]$Force  # ignore .done markers and re-run every step
)

$ErrorActionPreference = 'Stop'
[Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture

$ROOT  = 'D:\AI\llama.cpp'
$BIN   = Join-Path $ROOT 'build-matrix\bin\Release'
$SRV   = Join-Path $BIN 'llama-server.exe'
$CLI   = Join-Path $BIN 'llama-cli.exe'
$MODEL = 'D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf'
$MAT   = Join-Path $ROOT 'expert-stream\matrix'
$PROM  = Join-Path $MAT 'prompts'
$RES   = Join-Path $MAT 'results'
$S2    = Join-Path $ROOT 'expert-stream\s2'
$PROMPT = Join-Path $PROM 'p1_tech.txt'
$PORT  = 8100
$MODELNAME = 'Qwen3.8-Flash-Next'

New-Item -ItemType Directory -Force -Path $S2 | Out-Null
Add-Type -AssemblyName System.Net.Http

function Done-Marker([string]$Name) {
    if ($Force) { return $false }
    return (Test-Path (Join-Path $S2 ("$Name.done")))
}
function Mark-Done([string]$Name) {
    (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | Out-File -Encoding utf8 (Join-Path $S2 ("$Name.done"))
}
function Fail([string]$Msg) {
    Write-Host ""
    Write-Host ">>> S2 CAMPAIGN ABORTED: $Msg"
    Write-Host ">>> Re-run validate_s2.ps1 to resume from the last .done marker."
    exit 2
}

$script:SrvProc = $null
function Stop-Server {
    if ($script:SrvProc -and -not $script:SrvProc.HasExited) {
        $script:SrvProc.Kill()
        $script:SrvProc.WaitForExit(15000) | Out-Null
    }
    $script:SrvProc = $null
}

# ---------------------------------------------------------------- step 1
if (Done-Marker 'step1') { Write-Host "[1/6] preflight: done (skipped, -Force to redo)" }
else {
    Write-Host "[1/6] preflight"
    if (-not (Test-Path $SRV))  { Fail "llama-server not found: $SRV" }
    if (-not (Test-Path $CLI))  { Fail "llama-cli not found: $CLI" }
    if (-not (Test-Path $MODEL)){ Fail "model not found: $MODEL" }
    if (-not (Test-Path $PROMPT)) { Fail "prompt not found: $PROMPT" }

    $portUsers = @(Get-NetTCPConnection -LocalPort $PORT -State Listen -ErrorAction SilentlyContinue)
    if ($portUsers.Count -gt 0) { Fail "port $PORT already in use (pid $($portUsers[0].OwningProcess))" }

    $gpus = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | ForEach-Object { [int]$_.Trim() })
    Write-Host ("  free VRAM: GPU0 {0} MiB, GPU1 {1} MiB" -f $gpus[0], $gpus[1])
    if ($gpus[0] -lt 15750 -or $gpus[1] -lt 11800) {
        Fail "not enough free VRAM (need >= 15750 MiB GPU0 / >= 11800 MiB GPU1): stop the 27B server (port 8082) first"
    }

    # keep the evidence of the pre-S2 aborted R64_H run
    $oldH  = Join-Path $RES 'R64_H'
    $bakH  = Join-Path $RES 'R64_H_preS2_aborted'
    if ((Test-Path $oldH) -and -not (Test-Path $bakH)) {
        Move-Item $oldH $bakH
        Write-Host "  backed up the aborted pre-S2 R64_H run to R64_H_preS2_aborted"
    }
    Mark-Done 'step1'
}

# ---------------------------------------------------------------- steps 2-3 (driver)
function Run-Row([string]$Row, [string]$Extra, [string]$Tag) {
    $name = "row_$Tag"
    if (Done-Marker $name) { Write-Host "[$Row -> $Tag] done (skipped, -Force to redo)"; return }
    Write-Host ""
    Write-Host ("[2-3/6] row {0} extra=[{1}] -> {2}" -f $Row, $Extra, $Tag)
    $driverArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $MAT 'matrix_driver.ps1'), '-ForceRow', $Row)
    if ($Extra -ne '') { $driverArgs += '-ExtraArgs', $Extra }
    & powershell @driverArgs
    if ($LASTEXITCODE -ne 0) { Stop-Server; Fail "driver exited with code $LASTEXITCODE on row $Row (see $RES\ABORT.txt)" }
    $src = Join-Path $RES $Row
    $dst = Join-Path $RES ("{0}_{1}" -f $Row, $Tag)
    Copy-Item -Path $src -Destination $dst -Recurse -Force
    Write-Host ("  saved row to {0}" -f (Split-Path $dst -Leaf))
    Mark-Done $name
}
Run-Row 'R64_G' ''              's2off'
Run-Row 'R64_G' '--moe-fill-op' 's2on'

# ---------------------------------------------------------------- step 4 (H, targeted)
if (Done-Marker 'step4') { Write-Host "[4/6] R64_H on: done (skipped, -Force to redo)" }
else {
    Write-Host ""
    Write-Host "[4/6] R64_H with --moe-fill-op (short prompt: the assert fires on the first decode, any length triggers it)"
    $rowDir = Join-Path $RES 'R64_H_s2on'
    if (Test-Path $rowDir) { Remove-Item -Recurse -Force $rowDir }
    New-Item -ItemType Directory -Force -Path $rowDir | Out-Null

    $srvArgs = @('-m', $MODEL, '-ngl', '99', '-ncmoe', '48',
        '--moe-cache-mib', '19130', '-lzm', 'on', '-c', '65536',
        '-ctk', 'q8_0', '-ctv', 'q8_0', '--parallel', '1',
        '-b', '512', '-ub', '512', '--temp', '0', '--seed', '42',
        '-lv', '4', '--no-warmup',
        '--kv-host-attn', '--moe-fill-op',
        '--port', "$PORT", '--host', '127.0.0.1', '--alias', $MODELNAME)
    $srvErr = Join-Path $rowDir 'server.err.log'
    $srvOut = Join-Path $rowDir 'server.out.log'
    Write-Host ("  args: {0}" -f ($srvArgs -join ' '))
    $script:SrvProc = Start-Process -FilePath $SRV -ArgumentList $srvArgs -WorkingDirectory $BIN `
        -NoNewWindow -RedirectStandardOutput $srvOut -RedirectStandardError $srvErr -PassThru
    Write-Host ("  server pid {0}" -f $script:SrvProc.Id)

    $sw = [System.Diagnostics.Stopwatch]::new(); $sw.Start()
    while ($true) {
        if ($sw.Elapsed.TotalMinutes -gt 45) { Stop-Server; Fail "R64_H: server not ready after 45 min (see $srvErr)" }
        if ($script:SrvProc.HasExited) { Stop-Server; Fail "R64_H: server exited during load (see $srvErr)" }
        $tail = ''
        try {
            $fs = [System.IO.File]::Open($srvErr, 'Open', 'Read', 'ReadWrite')
            try { if ($fs.Length -gt 131072) { $fs.Position = $fs.Length - 131072 } else { $fs.Position = 0 }
                  $ms = New-Object IO.MemoryStream; $b = New-Object byte[] 16384
                  while (($n = $fs.Read($b, 0, $b.Length)) -gt 0) { $ms.Write($b, 0, $n) }
                  $tail = [System.Text.Encoding]::UTF8.GetString($ms.ToArray()) } finally { $fs.Close() }
        } catch { }
        if ($tail -match 'model loaded') { break }
        Start-Sleep -Seconds 5
    }
    Write-Host ("  model loaded in {0} min" -f [math]::Round($sw.Elapsed.TotalMinutes, 1))

    # one 128-token generation: the pre-S2 run aborted on this exact step (layer 3, first decode)
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $text = [System.IO.File]::ReadAllText($PROMPT, [System.Text.Encoding]::UTF8)
    $body = @{ model = $MODELNAME; messages = @(@{ role = 'user'; content = $text }); stream = $false
               max_tokens = 128; temperature = 0; seed = 42; repeat_penalty = 1.0 } |
        ConvertTo-Json -Depth 4 -Compress
    $http = [System.Net.Http.HttpClient]::new()
    $http.Timeout = [TimeSpan]::FromHours(3)
    $req = [System.Net.Http.HttpRequestMessage]::new([System.Net.Http.HttpMethod]::Post, "http://127.0.0.1:$PORT/v1/chat/completions")
    $req.Content = [System.Net.Http.StringContent]::new($body, $utf8, 'application/json')
    $reqOk = $false
    try {
        $resp = $http.SendAsync($req, [System.Net.Http.HttpCompletionOption]::ResponseContentRead).GetAwaiter().GetResult()
        if ($resp.IsSuccessStatusCode) {
            $j = $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult()
            [System.IO.File]::WriteAllText((Join-Path $rowDir 'req1.json'), $j, $utf8)
            $reqOk = $true
            Write-Host "  request completed (HTTP 200)"
        } else {
            Write-Host ("  HTTP {0}: {1}" -f [int]$resp.StatusCode, $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult())
        }
    } catch { Write-Host ("  request failed: {0}" -f $_.Exception.Message) }
    $http.Dispose()
    Stop-Server
    Write-Host "  server killed"

    $log = [System.IO.File]::ReadAllText($srvErr, [System.Text.Encoding]::UTF8)
    $assertGone  = ($log -notmatch 'selected in the same split')
    $kvexFall    = ($log -match 'kv_host_attn enabled but the streaming path is not active')
    $moeFillSeen = ($log -match 'MoE cache size')
    $checks = [ordered]@{ request_ok = $reqOk; moe_split_assert_gone = $assertGone; kvex_fallthrough_log = $kvexFall; moe_cache_allocated = $moeFillSeen }
    $checks | ConvertTo-Json | Out-File -Encoding utf8 (Join-Path $rowDir 'checks.json')
    Write-Host ("  checks: " + (($checks.Keys | ForEach-Object { "{0}={1}" -f $_, $checks[$_] }) -join ' '))
    if (-not $reqOk -or -not $assertGone) { Fail "R64_H on: request failed or the split assert is still present (see $rowDir)" }
    Mark-Done 'step4'
}

# ---------------------------------------------------------------- step 5 (cli stats)
function Invoke-CliStats([string]$Tag, [string]$Extra) {
    $logFile = Join-Path $S2 ("cli_$Tag.log")
    if (Test-Path $logFile) { return (Select-String -Path $logFile -Pattern 'llama_moe_cache:').Line }
    $args = @('-m', $MODEL, '-ngl', '99', '-ncmoe', '48',
        '--moe-cache-mib', '512', '-lzm', 'on', '-c', '8192',
        '-ctk', 'q8_0', '-ctv', 'q8_0', '-b', '512', '-ub', '512',
        '--temp', '0', '--seed', '42', '--no-warmup', '-lv', '4',
        '-p', $PROMPT, '-n', '64', '-e')
    if ($Extra -ne '') { $args += @($Extra -split ' ') }
    Write-Host ("  llama-cli [{0}]" -f $Tag)
    & $CLI @args 2>&1 | Out-File -Encoding utf8 $logFile
    if ($LASTEXITCODE -ne 0) { Fail "llama-cli exited with code $LASTEXITCODE (see $logFile)" }
    return (Select-String -Path $logFile -Pattern 'llama_moe_cache:').Line
}
if (Done-Marker 'step5') { Write-Host "[5/6] cli stats: done (skipped, -Force to redo)" }
else {
    Write-Host ""
    Write-Host "[5/6] MoE hit/miss/bytes via llama-cli (graceful exit prints the stats)"
    $statOff = @(Invoke-CliStats 'off' '')
    $statOn  = @(Invoke-CliStats 'on'  '--moe-fill-op')
    $statOff | Out-File -Encoding utf8 (Join-Path $S2 'stats_off.txt')
    $statOn  | Out-File -Encoding utf8 (Join-Path $S2 'stats_on.txt')
    Write-Host ("  off: " + ($statOff -join ' | '))
    Write-Host ("  on : " + ($statOn -join ' | '))
    Mark-Done 'step5'
}

# ---------------------------------------------------------------- step 6 (summary)
Write-Host ""
Write-Host "[6/6] summary"
$summary = New-Object System.Text.StringBuilder
[void]$summary.AppendLine("S2 validation summary - $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
[void]$summary.AppendLine("build: build-matrix\bin\Release (MOE_FILL op, flag --moe-fill-op)")
[void]$summary.AppendLine("")

function Read-RowMetrics([string]$Tag) {
    $f = Join-Path $RES ("{0}_{1}" -f 'R64_G', $Tag) 'metrics.json'
    if (-not (Test-Path $f)) { return $null }
    return (Get-Content $f -Raw | ConvertFrom-Json)
}
foreach ($Tag in @('s2off', 's2on')) {
    $m = Read-RowMetrics $Tag
    if ($null -eq $m) { continue }
    [void]$summary.AppendLine("R64_G $Tag : status=$($m.status)")
    [void]$summary.AppendLine("  checks: anchor=$($m.checks.anchor) determinism=$($m.checks.determinism) cold=$($m.checks.cold) canary=$($m.checks.canary_mbps)MB/s")
    if ($m.requests.req1) { [void]$summary.AppendLine("  req1: ttft=$($m.requests.req1.ttft_s)s total=$($m.requests.req1.total_s)s") }
    if ($m.requests.req2) { [void]$summary.AppendLine("  req2 decode_tps=$($m.log_chunks[1].decode_tps)") }
    if ($m.requests.req3) { [void]$summary.AppendLine("  req3 decode_tps=$($m.log_chunks[2].decode_tps)") }
    [void]$summary.AppendLine("  moe_cache: " + (($m.moe_cache_lines | ForEach-Object { $_.Trim() }) -join ' | '))
    [void]$summary.AppendLine("  graph: " + (($m.graph_lines | ForEach-Object { $_.Trim() }) -join ' | '))
}
$offTxt = Join-Path $RES 'R64_G_s2off' 'req1.txt'
$onTxt  = Join-Path $RES 'R64_G_s2on'  'req1.txt'
if ((Test-Path $offTxt) -and (Test-Path $onTxt)) {
    $same = ([System.IO.File]::ReadAllText($offTxt) -eq [System.IO.File]::ReadAllText($onTxt))
    [void]$summary.AppendLine("")
    [void]$summary.AppendLine("req1.txt off vs on: " + $(if ($same) { 'IDENTICAL' } else { 'DIFFERENT' }))
}
$h = Join-Path $RES 'R64_H_s2on' 'checks.json'
if (Test-Path $h) {
    $hc = Get-Content $h -Raw | ConvertFrom-Json
    [void]$summary.AppendLine("R64_H on : request_ok=$($hc.request_ok) moe_split_assert_gone=$($hc.moe_split_assert_gone) kvex_fallthrough_log=$($hc.kvex_fallthrough_log)")
}
[void]$summary.AppendLine("")
[void]$summary.AppendLine("cli stats (llama-cli, 250-token prompt, 64 gen, 512 MiB cache):")
[void]$summary.AppendLine("  off: " + @((Get-Content (Join-Path $S2 'stats_off.txt') -ErrorAction SilentlyContinue)) -join ' | ')
[void]$summary.AppendLine("  on : " + @((Get-Content (Join-Path $S2 'stats_on.txt') -ErrorAction SilentlyContinue)) -join ' | ')
[void]$summary.AppendLine("")
[void]$summary.AppendLine("PASS criteria: s2off anchor+determinism ok; off/on req1.txt identical;")
[void]$summary.AppendLine("  R64_H on request_ok and assert_gone; cli stats off/on identical hit/miss/bytes.")

$sumFile = Join-Path $S2 'SUMMARY.txt'
[System.IO.File]::WriteAllText($sumFile, $summary.ToString(), (New-Object System.Text.UTF8Encoding($false)))
Write-Host $summary.ToString()
Write-Host ">>> campaign done: $sumFile"
Write-Host ">>> you can now restart the 27B server (port 8082)."
exit 0
