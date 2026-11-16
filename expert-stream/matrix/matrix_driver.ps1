# ============================================================================
#  Step 0 benchmark matrix driver
#
#  One row = one fresh llama-server (port 8100):
#    req1  COLD  256-token generation (after 70 GB file-cache eviction)
#    req2  WARM  256-token generation (determinism check vs req1)
#    req3  WARM  512-token generation, sized-512 prompt (64K/128K/256K rows)
#
#  COLD is defined by the integrated physical-disk read bytes of the req1
#  window from sample.csv (1 Hz), never by app cache counters.
#
#  Resumable: rows with a valid metrics.json are skipped (-ForceRow to re-run).
#  Any validity failure (anchor mismatch, determinism, fit, coldness, server
#  crash, HTTP error) writes results\ABORT.txt and stops the campaign.
#
#  The server is hard-killed (TerminateProcess): this fork has no HTTP
#  shutdown endpoint, so the exit memory breakdown is not available. Per-row
#  memory data comes from the MoE cache log lines, the KV buffer log lines,
#  the nvidia-smi samples and the OS free-RAM samples in sample.csv.
# ============================================================================
param(
    [string]$Wave = 'all',
    [string]$ForceRow = '',
    [int]$LoadTimeoutMin = 45,
    [double]$ColdDiskGB = 20.0,
    [int]$RequestMaxSec = 10800
)

$ErrorActionPreference = 'Stop'

$ROOT  = 'D:\AI\llama.cpp'
$BIN   = Join-Path $ROOT 'build-matrix\bin\Release'
$SRV   = Join-Path $BIN 'llama-server.exe'
$MODEL = 'D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf'
$MAT   = Join-Path $ROOT 'expert-stream\matrix'
$PROM  = Join-Path $MAT 'prompts'
$GOLDEN= Join-Path $MAT 'golden\p1_golden.txt'
$EVICT = Join-Path $ROOT 'expert-stream\bench\evict_cache.py'
$SCRATCH = Join-Path $ROOT 'expert-stream\bench\scratch\evict70.bin'
$SAMPLE = Join-Path $MAT 'matrix_sample.ps1'
$PY    = 'C:\Python39\python.exe'
$PORT  = 8100
$MODELNAME = 'Qwen3.8-Flash-Next'
$RES   = Join-Path $MAT 'results'

Add-Type -AssemblyName System.Net.Http
$script:SrvProc = $null
$script:CurRow = ''
$script:Http = [System.Net.Http.HttpClient]::new()
$script:Http.Timeout = [TimeSpan]::FromDays(1)
$script:HttpHealth = [System.Net.Http.HttpClient]::new()

trap {
    $msg = "UNHANDLED ERROR on row '$script:CurRow': $($_.Exception.Message)"
    Write-Host ">>> $msg"
    Stop-Server
    "$msg at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -Append -Encoding utf8 (Join-Path $RES 'ABORT.txt')
    exit 1
}

# ---------------------------------------------------------------- utilities

function Stop-Server {
    if ($script:SrvProc -and -not $script:SrvProc.HasExited) {
        $script:SrvProc.Kill()
        $script:SrvProc.WaitForExit(15000) | Out-Null
    }
    $script:SrvProc = $null
}

function Invoke-Abort([string]$Msg) {
    Write-Host ">>> CAMPAIGN ABORTED: $Msg"
    Stop-Server
    "ABORTED at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'): $Msg" | Out-File -Encoding utf8 (Join-Path $RES 'ABORT.txt')
    exit 2
}

function Get-LogTail([string]$Path, [int]$Bytes = 131072) {
    try {
        $fs = [System.IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
        try {
            if ($fs.Length -le $Bytes) { $fs.Position = 0 } else { $fs.Position = $fs.Length - $Bytes }
            $ms = New-Object System.IO.MemoryStream
            $buf = New-Object byte[] 16384
            while (($n = $fs.Read($buf, 0, $buf.Length)) -gt 0) { $ms.Write($buf, 0, $n) }
            return [System.Text.Encoding]::UTF8.GetString($ms.ToArray())
        } finally { $fs.Close() }
    } catch { return '' }
}

function Read-Request {
    # One streaming chat completion. Writes <tag>.sse (raw), <tag>.txt (assembled
    # reasoning_content + content in arrival order), <tag>.json (metrics + per-token
    # curve). Returns the metrics object (without the full text).
    param([string]$PromptFile, [int]$N, [string]$Tag, [string]$RowDir)

    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $text = [System.IO.File]::ReadAllText((Join-Path $PROM $PromptFile), [System.Text.Encoding]::UTF8)
    $body = [ordered]@{
        model            = $MODELNAME
        messages         = @([ordered]@{ role = 'user'; content = $text })
        stream           = $true
        max_tokens       = $N
        temperature      = 0
        top_k            = 40
        top_p            = 0.95
        min_p            = 0.05
        seed             = 42
        repeat_penalty   = 1.0
        include_usage    = $true
    }
    $json = $body | ConvertTo-Json -Depth 8 -Compress

    $req = [System.Net.Http.HttpRequestMessage]::new(
        [System.Net.Http.HttpMethod]::Post, "http://127.0.0.1:$PORT/v1/chat/completions")
    $req.Content = [System.Net.Http.StringContent]::new($json, [System.Text.Encoding]::UTF8, 'application/json')
    $sw = [System.Diagnostics.Stopwatch]::new()
    $sw.Start()
    $start = [DateTime]::Now
    $resp = $script:Http.SendAsync($req, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
    if (-not $resp.IsSuccessStatusCode) {
        $err = $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        $sw.Stop()
        throw "HTTP $([int]$resp.StatusCode) on ${Tag}: $err"
    }

    $ssePath = Join-Path $RowDir "$Tag.sse"
    $txtPath = Join-Path $RowDir "$Tag.txt"
    $fsSse = [System.IO.File]::Open($ssePath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write)
    $wSse = New-Object System.IO.StreamWriter($fsSse, $utf8)
    # no synchronous ReadAsStream() on .NET Framework 4.x (PS 5.1)
    $respStream = $resp.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
    $reader = [System.IO.StreamReader]::new($respStream, $utf8)
    $sb = [System.Text.StringBuilder]::new()
    $deltas = New-Object System.Collections.Generic.List[object]
    $usage = $null
    $stopReason = $null
    $tFirstByte = -1.0
    $ttft = -1.0
    $timedOut = $false
    try {
        while (-not $reader.EndOfStream) {
            if ($sw.Elapsed.TotalSeconds -gt $RequestMaxSec) { $timedOut = $true; break }
            $line = $reader.ReadLine()
            if ($null -eq $line) { continue }
            if ($tFirstByte -lt 0) { $tFirstByte = $sw.Elapsed.TotalSeconds }
            $wSse.WriteLine($line)
            $wSse.Flush()
            if ($line -notlike 'data:*') { continue }   # pings (":") and blank lines
            $payload = $line.Substring(5).Trim()
            if ($payload -eq '[DONE]') { break }
            $obj = $payload | ConvertFrom-Json
            if ($obj.PSObject.Properties.Name -contains 'usage' -and $obj.usage) { $usage = $obj.usage }
            if ($obj.PSObject.Properties.Name -notcontains 'choices' -or -not $obj.choices) { continue }
            $choice = $obj.choices[0]
            if ($choice.PSObject.Properties.Name -contains 'finish_reason' -and $choice.finish_reason) { $stopReason = $choice.finish_reason }
            $delta = $choice.delta
            $rc = ''
            $c = ''
            if ($delta -and $delta.PSObject.Properties.Name -contains 'reasoning_content') { $rc = [string]$delta.reasoning_content }
            if ($delta -and $delta.PSObject.Properties.Name -contains 'content') { $c = [string]$delta.content }
            if ($rc -ne '' -or $c -ne '') {
                $tok = $rc + $c
                [void]$sb.Append($tok)
                if ($ttft -lt 0) { $ttft = $sw.Elapsed.TotalSeconds }
                $deltas.Add([PSCustomObject]@{ t = [math]::Round($sw.Elapsed.TotalSeconds, 4); tok = $tok })
            }
        }
    } finally {
        $wSse.Close()
        $fsSse.Close()
        $reader.Close()
        $sw.Stop()
    }
    if ($timedOut) { throw "request $Tag exceeded RequestMaxSec=$RequestMaxSec" }

    $full = $sw.Elapsed.TotalSeconds
    [System.IO.File]::WriteAllText($txtPath, $sb.ToString(), $utf8)
    $curve = New-Object System.Collections.Generic.List[object]
    for ($i = 0; $i -lt $deltas.Count; $i++) {
        $t = [double]$deltas[$i].t
        $cts = if ($i -eq 0) { [string]::Empty } else { [math]::Round($i / $t, 3) }
        $curve.Add([PSCustomObject]@{ token = $i + 1; t_s = [math]::Round($t, 4); cumulative_tps = $cts })
    }
    $res = [ordered]@{
        tag = $Tag
        prompt_file = $PromptFile
        max_tokens = $N
        t_first_byte_s = [math]::Round($tFirstByte, 4)
        ttft_s = [math]::Round($ttft, 4)
        total_s = [math]::Round($full, 3)
        n_deltas = $deltas.Count
        stop_reason = $stopReason
        usage = $usage
        start = $start.ToString('yyyy-MM-dd HH:mm:ss.fff')
        end = [DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss.fff')
        curve = $curve
    }
    [System.IO.File]::WriteAllText((Join-Path $RowDir "$Tag.json"),
        ($res | ConvertTo-Json -Depth 8), $utf8)
    return $res
}

function Parse-LogChunks([string]$LogText) {
    # Split the log at the per-request "new prompt" trace line; each chunk holds
    # that request's prompt-processing / decode progress lines and final block.
    $re = [regex]'new prompt, n_ctx_slot = (\d+), n_keep = \d+, task\.n_tokens = (\d+)'
    $ms = $re.Matches($LogText)
    $out = New-Object System.Collections.Generic.List[object]
    for ($i = 0; $i -lt $ms.Count; $i++) {
        $start = $ms[$i].Index
        $end = if ($i + 1 -lt $ms.Count) { $ms[$i + 1].Index } else { $LogText.Length }
        $chunk = $LogText.Substring($start, $end - $start)
        $c = [ordered]@{
            ctx_slot = [int]$ms[$i].Groups[1].Value
            task_n_tokens = [int]$ms[$i].Groups[2].Value
        }
        # the C printf padding (%6d, %8.2f) leaves extra spaces after '='
        $m = [regex]::Match($chunk, 'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens \(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second\)')
        if ($m.Success) {
            $c.prompt_ms = [double]$m.Groups[1].Value
            $c.prompt_tokens = [int]$m.Groups[2].Value
            $c.prompt_tps = [double]$m.Groups[3].Value
        }
        # lookbehind keeps the match off the "prompt eval time" line
        $m = [regex]::Match($chunk, '(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) tokens \(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second\)')
        if ($m.Success) {
            $c.eval_ms = [double]$m.Groups[1].Value
            $c.n_gen = [int]$m.Groups[2].Value
            $c.decode_tps = [double]$m.Groups[3].Value
        }
        $m = [regex]::Match($chunk, 'total time =\s*([\d.]+) ms /\s*(\d+) tokens')
        if ($m.Success) { $c.total_ms = [double]$m.Groups[1].Value }
        $c.prompt_curve = @([regex]::Matches($chunk, 'prompt processing, n_tokens =\s*(\d+), progress = ([\d.]+), t =\s*([\d.]+) s / ([\d.]+) tokens per second') |
            ForEach-Object { [ordered]@{ n = [int]$_.Groups[1].Value; progress = [double]$_.Groups[2].Value; t_s = [double]$_.Groups[3].Value; tps = [double]$_.Groups[4].Value } })
        $c.decode_curve = @([regex]::Matches($chunk, 'n_gen =\s*(\d+), tg =\s*([\d.]+) t/s, tg_3s =\s*([\d.]+) t/s') |
            ForEach-Object { [ordered]@{ n_gen = [int]$_.Groups[1].Value; tg = [double]$_.Groups[2].Value; tg_3s = [double]$_.Groups[3].Value } })
        $out.Add($c)
    }
    return $out
}

function Read-SampleCsv([string]$Csv) {
    # Returns the parsed sample rows (time, wsGB, osFreeGB, diskMBs, diskIntGB,
    # vram0, vram1) or $null when the file is missing/unusable.
    if (-not (Test-Path $Csv)) { return $null }
    $raw = [System.IO.File]::ReadAllText($Csv)
    if ($raw -notmatch '^(?s)time,pid,') { return $null }
    $list = New-Object System.Collections.Generic.List[object]
    $sr = New-Object System.IO.StringReader($raw)
    [void]$sr.ReadLine()
    while (($l = $sr.ReadLine()) -ne $null) {
        $f = $l -split ','
        if ($f.Count -lt 8) { continue }
        $t = [DateTime]::ParseExact($f[0], 'yyyy-MM-dd HH:mm:ss.fff', [Globalization.CultureInfo]::InvariantCulture)
        $list.Add([PSCustomObject]@{
            time = $t; wsGB = [double]$f[2]; osFreeGB = [double]$f[3]
            diskMBs = [double]$f[4]; diskIntGB = [double]$f[5]
            vram0GB = $f[6]; vram1GB = $f[7]
        })
    }
    $sr.Close()
    if ($list.Count -eq 0) { return $null }
    return $list
}

function Get-DiskWindow {
    # Integrated physical-disk read bytes between $From and $To (GB), from the
    # running diskIntGB column. $null when the sampler produced nothing.
    param([array]$Samples, [DateTime]$From, [DateTime]$To)
    if ($null -eq $Samples) { return $null }
    # base = integral at the window start: a sample exactly at $From is the base,
    # otherwise the last sample before it
    $before = @($Samples | Where-Object { $_.time -le $From } | Select-Object -Last 1)
    $after = @($Samples | Where-Object { $_.time -le $To } | Select-Object -Last 1)
    if ($after.Count -eq 0) { return $null }
    $base = 0.0
    if ($before.Count -gt 0) { $base = $before[0].diskIntGB }
    return [math]::Round($after[0].diskIntGB - $base, 3)
}

function Get-MemSummary([array]$Samples) {
    $wsPeak = 0.0
    $freeMin = 0.0
    $v0Peak = 0.0
    $v1Peak = 0.0
    $n = 0
    foreach ($s in $Samples) {
        if ($s.wsGB -gt $wsPeak) { $wsPeak = $s.wsGB }
        if ($freeMin -eq 0.0 -or $s.osFreeGB -lt $freeMin) { $freeMin = $s.osFreeGB }
        if ($s.vram0GB -ne '' -and $s.vram0GB -ne $null) {
            $v0 = [double]$s.vram0GB
            if ($v0 -gt $v0Peak) { $v0Peak = $v0 }
        }
        if ($s.vram1GB -ne '' -and $s.vram1GB -ne $null) {
            $v1 = [double]$s.vram1GB
            if ($v1 -gt $v1Peak) { $v1Peak = $v1 }
        }
        $n++
    }
    return [ordered]@{
        samples = $n
        ws_gb_peak = $wsPeak
        os_free_gb_min = $freeMin
        vram0_gb_peak = $v0Peak
        vram1_gb_peak = $v1Peak
    }
}

# ---------------------------------------------------------------- campaign

New-Item -ItemType Directory -Force -Path $RES | Out-Null
$script:Utf8 = New-Object System.Text.UTF8Encoding($false)

# preflight: port free, binaries, prompt files
$portUsers = @(Get-NetTCPConnection -LocalPort $PORT -State Listen -ErrorAction SilentlyContinue)
if ($portUsers.Count -gt 0) {
    Invoke-Abort "port $PORT already in use (pid $($portUsers[0].OwningProcess))"
}
if (-not (Test-Path $SRV)) { Invoke-Abort "llama-server not found: $SRV" }
if (-not (Test-Path $MODEL)) { Invoke-Abort "model not found: $MODEL" }
if (-not (Test-Path $GOLDEN)) { Invoke-Abort "golden not found: $GOLDEN" }

$golden = ([System.IO.File]::ReadAllText($GOLDEN, [System.Text.Encoding]::UTF8)).TrimEnd([char]10, [char]13)

$rows = New-Object System.Collections.Generic.List[object]
$lines = Get-Content (Join-Path $MAT 'rows.tsv')
$hdr = $lines[0] -split "`t"
for ($i = 1; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match '^\s*$') { continue }
    $f = $lines[$i] -split "`t"
    $r = @{}
    for ($j = 0; $j -lt $hdr.Count; $j++) { $r[$hdr[$j]] = $f[$j] }
    $p256 = Join-Path $PROM ($r['prompt256'] + '.txt')
    if (-not (Test-Path $p256)) { Invoke-Abort "prompt file missing: $p256 (row $($r['row_id']))" }
    if ($r['has_req3'] -eq 'yes') {
        $p512 = Join-Path $PROM ($r['prompt512'] + '.txt')
        if (-not (Test-Path $p512)) { Invoke-Abort "prompt file missing: $p512 (row $($r['row_id']))" }
    }
    $rows.Add([PSCustomObject]$r)
}
if ($Wave -ne 'all') { $rows = @($rows | Where-Object { $_.wave -eq $Wave }) }
if ($rows.Count -eq 0) { Invoke-Abort "wave '$Wave' selects no rows" }

$camFile = Join-Path $RES ('campaign_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.txt')
$os0 = Get-CimInstance Win32_OperatingSystem
@{
    start = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
    wave = $Wave
    force_row = $ForceRow
    load_timeout_min = $LoadTimeoutMin
    cold_disk_gate_gb = $ColdDiskGB
    request_max_sec = $RequestMaxSec
    physical_ram_gb = [math]::Round($os0.TotalVisibleMemorySize / 1MB, 1)
    os_free_gb_now = [math]::Round($os0.FreePhysicalMemory / 1MB, 1)
    rows = (($rows | ForEach-Object { $_.row_id }) -join ' ')
    gpu = ((& nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader) -join ' | ')
} | Format-List | Out-File -Encoding utf8 $camFile

$summaryFile = Join-Path $RES 'summary.tsv'
if (-not (Test-Path $summaryFile)) {
    "row_id,status,req1_ttft_s,req1_total_s,req1_prompt_tps,req1_decode_tps,req2_decode_tps,req3_decode_tps,cold_disk_gb,done_at" |
        Set-Content -Encoding utf8 $summaryFile
}

foreach ($r in $rows) {
    $script:CurRow = $r.row_id
    $rowDir = Join-Path $RES $r.row_id
    $metricsFile = Join-Path $rowDir 'metrics.json'
    if ((Test-Path $metricsFile) -and $ForceRow -ne $r.row_id) {
        try {
            $old = Get-Content $metricsFile -Raw | ConvertFrom-Json
            if ($old.status -eq 'ok') {
                Write-Host "[$($r.row_id)] already ok - skipping (use -ForceRow $($r.row_id) to re-run)"
                continue
            }
        } catch { }
    }
    if (Test-Path $rowDir) { Remove-Item -Recurse -Force $rowDir }
    New-Item -ItemType Directory -Force -Path $rowDir | Out-Null
    Write-Host ""
    Write-Host "=== $($r.row_id) : $($r.corpus) ctx=$($r.ctx) kv=$($r.kv_variant) moe_cache=$($r.moe_cache_mib)MiB ==="

    $srvArgs = @('-m', $MODEL, '-ngl', '99', '-ncmoe', '48',
        '--moe-cache-mib', $r.moe_cache_mib, '-lzm', 'on', '-c', $r.ctx,
        '-b', '512', '-ub', '512', '--temp', '0', '--repeat-penalty', '1.0',
        '--seed', '42', '-lv', '4', '--no-warmup',
        '--port', "$PORT", '--host', '127.0.0.1', '--alias', $MODELNAME)
    if ($r.kv_variant -eq 'H')  { $srvArgs += '--kv-host-attn' }
    if ($r.kv_variant -eq 'HO') { $srvArgs += '--kv-host-attn', '--kvex-comp-kv', '--kvex-mat-streams', '1' }
    $srvArgsStr = $srvArgs -join ' '
    Write-Host "  args: $srvArgsStr"

    $srvErr = Join-Path $rowDir 'server.err.log'
    $srvOut = Join-Path $rowDir 'server.out.log'
    $sampleCsv = Join-Path $rowDir 'sample.csv'
    $evictLog = Join-Path $rowDir 'evict.log'
    $tStart = [DateTime]::Now
    $script:SrvProc = Start-Process -FilePath $SRV -ArgumentList $srvArgs -WorkingDirectory $BIN `
        -NoNewWindow -RedirectStandardOutput $srvOut -RedirectStandardError $srvErr -PassThru
    $srvPid = $script:SrvProc.Id
    Write-Host ("  server pid {0} (started {1})" -f $srvPid, $tStart.ToString('HH:mm:ss'))
    $null = Start-Process -FilePath 'powershell' `
        -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $SAMPLE, '-Pid', "$($script:SrvProc.Id)", '-OutCsv', $sampleCsv) `
        -WindowStyle Hidden

    # wait for the model to be loaded ("model loaded" is logged at server.cpp:682)
    $tReady = $null
    $swLoad = [System.Diagnostics.Stopwatch]::new()
    $swLoad.Start()
    while ($true) {
        if ($swLoad.Elapsed.TotalMinutes -gt $LoadTimeoutMin) {
            Invoke-Abort "row $($r.row_id): server not ready after $LoadTimeoutMin min (see $srvErr)"
        }
        if ($script:SrvProc.HasExited) {
            $tail = Get-LogTail $srvErr
            Invoke-Abort "row $($r.row_id): server exited during load (code $($script:SrvProc.ExitCode)); last log lines: $tail"
        }
        $tail = Get-LogTail $srvErr
        if ($tail -match 'model loaded') { $tReady = [DateTime]::Now; break }
        Start-Sleep -Seconds 5
    }
    $swLoad.Stop()
    Write-Host ("  model loaded in {0} min" -f [math]::Round($swLoad.Elapsed.TotalMinutes, 1))

    # cold state: evict the file cache (70 GB scratch, created once, reused)
    & $PY $EVICT $SCRATCH 70 *>&1 | Out-File -Encoding utf8 $evictLog
    $evictText = Get-Content $evictLog -Raw
    Write-Host ("  evict: {0}" -f (($evictText -split "`n") | Where-Object { $_ -match 'evicted' } | Select-Object -First 1))

    $plan = New-Object System.Collections.Generic.List[object]
    $plan.Add([PSCustomObject]@{ tag = 'req1'; file = $r.prompt256; n = 256 })
    $plan.Add([PSCustomObject]@{ tag = 'req2'; file = $r.prompt256; n = 256 })
    if ($r.has_req3 -eq 'yes') { $plan.Add([PSCustomObject]@{ tag = 'req3'; file = $r.prompt512; n = 512 }) }

    $reqs = New-Object System.Collections.Generic.List[object]
    foreach ($q in $plan) {
        Write-Host ("  {0}: {1}.txt n={2}" -f $q.tag, $q.file, $q.n)
        $res = Read-Request -PromptFile $q.file -N $q.n -Tag $q.tag -RowDir $rowDir
        $reqs.Add($res)
        Write-Host ("    done in {0}s (ttft {1}s, {2} deltas, stop={3})" -f `
            $res.total_s, $res.ttft_s, $res.n_deltas, $res.stop_reason)
    }

    Stop-Server
    Write-Host "  server killed"

    # ---------------- parse + checks
    $logText = [System.IO.File]::ReadAllText($srvErr, [System.Text.Encoding]::UTF8)
    $chunks = Parse-LogChunks $logText
    $allLines = $logText -split "`n"
    $moeLines = @($allLines | Where-Object { $_ -match 'llama_moe_cache' })
    $kvLines = @($allLines | Where-Object { $_ -match 'KV buffer size' })
    $kvexLines = @($allLines | Where-Object { $_ -match 'KVEX' })
    $graphLines = @($allLines | Where-Object { $_ -match 'graphs reused|graph reallocs' })

    $fail = $null
    if ($chunks.Count -ne $plan.Count) {
        $fail = "log has $($chunks.Count) 'new prompt' lines, expected $($plan.Count)"
    } else {
        for ($i = 0; $i -lt $plan.Count -and $null -eq $fail; $i++) {
            if ($chunks[$i].task_n_tokens + $plan[$i].n -gt [int]$r.ctx) {
                $fail = "fit check failed on $($plan[$i].tag): task.n_tokens=$($chunks[$i].task_n_tokens) + n_gen=$($plan[$i].n) > ctx=$($r.ctx)"
            }
        }
    }

    $anchorOk = $null
    if ($r.anchor -eq 'yes' -and $null -eq $fail) {
        $txt1 = [System.IO.File]::ReadAllText((Join-Path $rowDir 'req1.txt'), [System.Text.Encoding]::UTF8)
        $anchorOk = ($chunks[0].task_n_tokens -eq 301) -and $txt1.StartsWith($golden)
        if (-not $anchorOk) {
            $fail = "ANCHOR MISMATCH: task_n_tokens=$($chunks[0].task_n_tokens) (want 301), startswith_golden=$($txt1.StartsWith($golden))"
        }
    }

    $detOk = $null
    if ($null -eq $fail) {
        $txt1 = [System.IO.File]::ReadAllText((Join-Path $rowDir 'req1.txt'), [System.Text.Encoding]::UTF8)
        $txt2 = [System.IO.File]::ReadAllText((Join-Path $rowDir 'req2.txt'), [System.Text.Encoding]::UTF8)
        $detOk = ($txt1 -eq $txt2)
        if (-not $detOk) { $fail = "DETERMINISM FAILURE: req1 text != req2 text" }
    }

    $samples = Read-SampleCsv $sampleCsv
    $coldGB = Get-DiskWindow $samples ([DateTime]::Parse($reqs[0].start)) ([DateTime]::Parse($reqs[0].end))
    $coldOk = $null
    if ($null -eq $fail) {
        if ($null -eq $coldGB) {
            $fail = "COLDNESS UNVERIFIED: no sampler samples for the req1 window (see $sampleCsv)"
        } else {
            $coldOk = ($coldGB -ge $ColdDiskGB)
            if (-not $coldOk) {
                $fail = "COLDNESS GATE: integrated disk reads over req1 window = $coldGB GB < $ColdDiskGB GB"
            }
        }
    }

    $mem = Get-MemSummary $samples
    if ($null -eq $samples) { $mem = [ordered]@{ samples = 0 } }
    $loadDiskGB = Get-DiskWindow $samples $tStart ([DateTime]::Parse($reqs[0].start))

    $checks = [ordered]@{
        fit = ($null -ne $fail) -and ($chunks.Count -eq $plan.Count)
        anchor = $anchorOk
        determinism = $detOk
        cold = $coldOk
        cold_disk_gb = $coldGB
        load_disk_gb = $loadDiskGB
    }

    $status = 'ok'
    if ($null -ne $fail) { $status = 'aborted' }
    $m = [ordered]@{
        status = $status
        abort_reason = $fail
        row_id = $r.row_id
        corpus = $r.corpus
        ctx = [int]$r.ctx
        kv_variant = $r.kv_variant
        moe_cache_mib = [int]$r.moe_cache_mib
        server_pid = $srvPid
        server_args = $srvArgsStr
        server_started = $tStart.ToString('yyyy-MM-dd HH:mm:ss.fff')
        server_ready = $tReady.ToString('yyyy-MM-dd HH:mm:ss.fff')
        evict = $evictText
        requests = [ordered]@{}
        checks = $checks
        memory = $mem
        log_chunks = $chunks
        moe_cache_lines = $moeLines
        kv_buffer_lines = $kvLines
        kvex_lines = $kvexLines
        graph_lines = $graphLines
    }
    $i = 0
    foreach ($q in $plan) {
        $m.requests["req$($i + 1)"] = $reqs[$i]
        $i++
    }
    [System.IO.File]::WriteAllText($metricsFile, ($m | ConvertTo-Json -Depth 12), $script:Utf8)

    # summary line
    $s = @($r.row_id, $status)
    if ($reqs.Count -ge 1) { $s += $reqs[0].ttft_s, $reqs[0].total_s } else { $s += '', '' }
    $p1 = if ($chunks.Count -ge 1 -and $chunks[0].Contains('prompt_tps')) { $chunks[0].prompt_tps } else { '' }
    $d1 = if ($chunks.Count -ge 1 -and $chunks[0].Contains('decode_tps')) { $chunks[0].decode_tps } else { '' }
    $d2 = if ($chunks.Count -ge 2 -and $chunks[1].Contains('decode_tps')) { $chunks[1].decode_tps } else { '' }
    $d3 = if ($chunks.Count -ge 3 -and $chunks[2].Contains('decode_tps')) { $chunks[2].decode_tps } else { '' }
    $s += $p1, $d1, $d2, $d3, $coldGB
    $s += (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
    ($s -join ',') | Out-File -Append -Encoding utf8 $summaryFile
    Write-Host ("  row done: status={0} cold={1}GB" -f $status, $coldGB)

    if ($status -ne 'ok') {
        Invoke-Abort "row $($r.row_id): $fail"
    }
}

"campaign $(Get-Date -Format 'yyyyMMdd_HHmmss') wave=$Wave done" | Out-File -Encoding utf8 (Join-Path $RES 'DONE.txt')
Write-Host ""
Write-Host "=== campaign done: results in $RES ==="
exit 0
