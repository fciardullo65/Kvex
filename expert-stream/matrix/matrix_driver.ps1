# ============================================================================
#  Step 0 benchmark matrix driver
#
#  One row = one fresh llama-server (port 8100):
#    req1  COLD  256-token generation (after 70 GB file-cache eviction)
#    req2  WARM  256-token generation (determinism check vs req1)
#    req3  WARM  512-token generation, sized-512 prompt (64K/128K/256K rows)
#
#  COLD is defined by a post-eviction canary: $CanarySizeMB is read from every
#  model shard larger than that (the model is a sharded gguf set, loaded via
#  the first shard), gated on disk speed (< $CanaryMaxMBps = cold), then
#  re-evicted so req1 starts fully cold. This host's disk perf counters are
#  dead (perflib wiped), so the sample.csv disk columns are informational only.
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
    [string]$ExtraArgs = '',
    [int]$LoadTimeoutMin = 45,
    [int]$CanarySizeMB = 1024,
    [double]$CanaryMaxMBps = 1000.0,
    [int]$RequestMaxSec = 10800
)

$ErrorActionPreference = 'Stop'
# numeric formatting must not depend on the OS locale (it_IT prints decimal commas)
[Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture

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
    try {
        "$msg at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -Append -Encoding utf8 (Join-Path $RES 'ABORT.txt')
    } catch { }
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

function Fmt-Num($v) {
    # invariant-culture decimal point, so CSV fields never contain a comma
    if ($null -eq $v -or $v -eq '') { return '' }
    ([double]$v).ToString([Globalization.CultureInfo]::InvariantCulture)
}

function Measure-CanaryRead([string]$Path, [long]$Bytes) {
    # Read $Bytes from $Path and return the throughput in MB/s: disk speed
    # proves the page cache is cold. $null when nothing could be read.
    $fs = [System.IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
    try {
        $buf = New-Object byte[] (64 * 1024 * 1024)
        $read = 0L
        $sw = [System.Diagnostics.Stopwatch]::new()
        $sw.Start()
        while ($read -lt $Bytes) {
            $chunk = if (($Bytes - $read) -lt [int64]$buf.Length) { [int]($Bytes - $read) } else { $buf.Length }
            $n = $fs.Read($buf, 0, $chunk)
            if ($n -le 0) { break }
            $read += $n
        }
        $sw.Stop()
        if ($read -eq 0) { return $null }
        return [math]::Round(($read / 1e6) / $sw.Elapsed.TotalSeconds, 1)
    } finally { $fs.Close() }
}

function Get-ModelShards([string]$Path) {
    # The full model: a sharded gguf set (-NNNNN-of-NNNNN siblings in the same
    # directory; the server loads all of them via any one shard) or a single
    # file. Returns the sorted shard objects (num, path, size).
    $dir = Split-Path $Path -Parent
    $name = Split-Path $Path -Leaf
    if ($name -notmatch '^(.*)-(\d+)-of-(\d+)\.gguf$') {
        $item = Get-Item $Path
        return @([PSCustomObject]@{ num = 0; path = $item.FullName; size = $item.Length })
    }
    $patt = '^' + [regex]::Escape($matches[1]) + '-(\d+)-of-(\d+)\.gguf$'
    $shards = New-Object System.Collections.Generic.List[object]
    foreach ($f in (Get-ChildItem -Path $dir -Filter '*.gguf')) {
        if ($f.Name -match $patt) {
            $shards.Add([PSCustomObject]@{ num = [int]$matches[1]; path = $f.FullName; size = $f.Length })
        }
    }
    if ($shards.Count -eq 0) {
        $item = Get-Item $Path
        return @([PSCustomObject]@{ num = 0; path = $item.FullName; size = $item.Length })
    }
    return @($shards | Sort-Object num)
}

function Invoke-Abort([string]$Msg) {
    Write-Host ">>> CAMPAIGN ABORTED: $Msg"
    Stop-Server
    try {
        "ABORTED at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'): $Msg" | Out-File -Append -Encoding utf8 (Join-Path $RES 'ABORT.txt')
    } catch { }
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

function Escape-JsonString([string]$s) {
    # PS 5.1 ConvertTo-Json hangs on CRLF in strings, so the prompt text is
    # escaped by hand and spliced into the serialized body
    $e = $s.Replace('\', '\\').Replace('"', '\"').Replace("`r", '\r').Replace("`n", '\n').Replace("`t", '\t').Replace("`b", '\b').Replace("`f", '\f')
    if ($e -match '[\x00-\x1f]') {
        $sb = [System.Text.StringBuilder]::new($e.Length)
        foreach ($ch in $e.ToCharArray()) {
            $c = [int]$ch
            if ($c -lt 32) { [void]$sb.Append(('\u{0:x4}' -f $c)) } else { [void]$sb.Append($ch) }
        }
        $e = $sb.ToString()
    }
    return '"' + $e + '"'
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
        messages         = @([ordered]@{ role = 'user'; content = '__PROMPT_BODY__' })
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
    $json = $json.Replace('"__PROMPT_BODY__"', (Escape-JsonString $text))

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
$shardsAll = Get-ModelShards $MODEL
$totSize = 0L
foreach ($sh in $shardsAll) { $totSize += $sh.size }
if ($totSize -lt ([long]$CanarySizeMB * 1MB)) { Invoke-Abort "model smaller than canary size ($CanarySizeMB MB)" }
if (-not (Test-Path $GOLDEN)) { Invoke-Abort "golden not found: $GOLDEN" }

$goldenText = ([System.IO.File]::ReadAllText($GOLDEN, [System.Text.Encoding]::UTF8)).TrimEnd([char]10, [char]13)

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
    extra_args = $ExtraArgs
    load_timeout_min = $LoadTimeoutMin
    canary_size_mb = $CanarySizeMB
    canary_max_mbps = $CanaryMaxMBps
    model_shards = (($shardsAll | ForEach-Object { "{0} ({1} GB)" -f (Split-Path $_.path -Leaf), [math]::Round($_.size/1GB, 2) }) -join ' | ')
    request_max_sec = $RequestMaxSec
    physical_ram_gb = [math]::Round($os0.TotalVisibleMemorySize / 1MB, 1)
    os_free_gb_now = [math]::Round($os0.FreePhysicalMemory / 1MB, 1)
    rows = (($rows | ForEach-Object { $_.row_id }) -join ' ')
    gpu = ((& nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader) -join ' | ')
} | Format-List | Out-File -Encoding utf8 $camFile

$summaryFile = Join-Path $RES 'summary.tsv'
if (-not (Test-Path $summaryFile)) {
    "row_id,status,req1_ttft_s,req1_total_s,req1_prompt_tps,req1_decode_tps,req2_decode_tps,req3_decode_tps,canary_mbps,done_at" |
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
        '-ctk', 'q8_0', '-ctv', 'q8_0', '--parallel', '1',
        '-b', '512', '-ub', '512', '--temp', '0', '--repeat-penalty', '1.0',
        '--seed', '42', '-lv', '4', '--no-warmup',
        '--port', "$PORT", '--host', '127.0.0.1', '--alias', $MODELNAME)
    if ($r.kv_variant -eq 'H')  { $srvArgs += '--kv-host-attn' }
    if ($r.kv_variant -eq 'HO') { $srvArgs += '--kv-host-attn', '--kvex-comp-kv', '--kvex-mat-streams', '1' }
    if ($ExtraArgs -ne '') { $srvArgs += @($ExtraArgs -split ' ') }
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
        -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $SAMPLE, '-TargetPid', "$($script:SrvProc.Id)", '-OutCsv', $sampleCsv) `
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
    $evictText = (Get-Content $evictLog -Raw).Trim()
    Write-Host ("  evict: {0}" -f (($evictText -split "`n") | Where-Object { $_ -match 'evicted' } | Select-Object -First 1))

    # coldness canary: read $CanarySizeMB from each model shard larger than
    # that; disk speed proves the page cache is cold (host disk perf counters
    # are dead, see header)
    $canaryMBps = 0.0
    $canaryShards = New-Object System.Collections.Generic.List[object]
    foreach ($sh in (@($shardsAll | Where-Object { $_.size -ge ([long]$CanarySizeMB * 1MB) }))) {
        $mb = Measure-CanaryRead $sh.path ([long]$CanarySizeMB * 1MB)
        if ($null -eq $mb) {
            Invoke-Abort "row $($r.row_id): canary read failed ($($sh.path) unreadable)"
        }
        if ($mb -gt $canaryMBps) { $canaryMBps = $mb }
        $canaryShards.Add([PSCustomObject]@{ shard = $sh.num; size_mb = [math]::Round($sh.size/1MB); mbps = $mb })
        Write-Host ("  canary: shard {0} ({1} MB): {2} MB/s" -f $sh.num, [math]::Round($sh.size/1MB), $mb)
    }
    if ($canaryShards.Count -eq 0) {
        Invoke-Abort "row $($r.row_id): no model shard large enough for the canary ($CanarySizeMB MB)"
    }
    $coldOk = ($canaryMBps -lt $CanaryMaxMBps)
    Write-Host ("  canary: max {0} MB/s over {1} shards (cold if < {2})" -f $canaryMBps, $canaryShards.Count, $CanaryMaxMBps)
    if (-not $coldOk) {
        Invoke-Abort ("row $($r.row_id): COLDNESS GATE: canary read at {0} MB/s >= {1} (page cache warm, eviction ineffective)" -f $canaryMBps, $CanaryMaxMBps)
    }
    # the canary cached $CanarySizeMB of the model: re-evict so req1 starts fully cold
    & $PY $EVICT $SCRATCH 70 *>&1 | Out-File -Append -Encoding utf8 $evictLog
    $evictText = (Get-Content $evictLog -Raw).Trim()
    Write-Host ("  re-evict: {0}" -f (($evictText -split "`n") | Where-Object { $_ -match 'evicted' } | Select-Object -Last 1))

    $plan = New-Object System.Collections.Generic.List[object]
    $plan.Add([PSCustomObject]@{ tag = 'req1'; file = ($r.prompt256 + '.txt'); n = 256 })
    $plan.Add([PSCustomObject]@{ tag = 'req2'; file = ($r.prompt256 + '.txt'); n = 256 })
    if ($r.has_req3 -eq 'yes') { $plan.Add([PSCustomObject]@{ tag = 'req3'; file = ($r.prompt512 + '.txt'); n = 512 }) }

    $reqs = New-Object System.Collections.Generic.List[object]
    foreach ($q in $plan) {
        Write-Host ("  {0}: {1} n={2}" -f $q.tag, $q.file, $q.n)
        $qres = Read-Request -PromptFile $q.file -N $q.n -Tag $q.tag -RowDir $rowDir
        $reqs.Add($qres)
        Write-Host ("    done in {0}s (ttft {1}s, {2} deltas, stop={3})" -f `
            $qres.total_s, $qres.ttft_s, $qres.n_deltas, $qres.stop_reason)
    }

    Stop-Server
    Write-Host "  server killed"

    # ---------------- parse + checks
    $logText = [System.IO.File]::ReadAllText($srvErr, [System.Text.Encoding]::UTF8)
    $chunks = Parse-LogChunks $logText
    $allLines = $logText -split "\r?\n"
    $moeLines = @($allLines | Where-Object { $_ -match 'MoE cache size' })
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
        $anchorOk = ($chunks[0].task_n_tokens -eq 301) -and $txt1.StartsWith($goldenText)
        if (-not $anchorOk) {
            $fail = "ANCHOR MISMATCH: task_n_tokens=$($chunks[0].task_n_tokens) (want 301), startswith_golden=$($txt1.StartsWith($goldenText))"
        }
    }

    $detOk = $null
    if ($null -eq $fail) {
        $txt1 = [System.IO.File]::ReadAllText((Join-Path $rowDir 'req1.txt'), [System.Text.Encoding]::UTF8)
        $txt2 = [System.IO.File]::ReadAllText((Join-Path $rowDir 'req2.txt'), [System.Text.Encoding]::UTF8)
        $detOk = ($txt1 -eq $txt2)
        if (-not $detOk) { $fail = "DETERMINISM FAILURE: req1 text != req2 text" }
    }

    # coldness was decided pre-request by the canary ($coldOk/$canaryMBps); a
    # warm canary aborts before req1, so it is already true here
    $samples = Read-SampleCsv $sampleCsv
    $mem = Get-MemSummary $samples
    if ($null -eq $samples) { $mem = [ordered]@{ samples = 0 } }

    $checks = [ordered]@{
        fit = ($null -eq $fail) -and ($chunks.Count -eq $plan.Count)
        anchor = $anchorOk
        determinism = $detOk
        cold = $coldOk
        canary_mbps = $canaryMBps
        canary_shards = $canaryShards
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

    # summary line: all numbers invariant-formatted so the CSV stays dot-decimal
    $s = @($r.row_id, $status)
    if ($reqs.Count -ge 1) { $s += (Fmt-Num $reqs[0].ttft_s), (Fmt-Num $reqs[0].total_s) } else { $s += '', '' }
    # .Contains(key) is IDictionary.Contains: checks key presence on [ordered] dicts
    $p1 = if ($chunks.Count -ge 1 -and $chunks[0].Contains('prompt_tps')) { $chunks[0].prompt_tps } else { '' }
    $d1 = if ($chunks.Count -ge 1 -and $chunks[0].Contains('decode_tps')) { $chunks[0].decode_tps } else { '' }
    $d2 = if ($chunks.Count -ge 2 -and $chunks[1].Contains('decode_tps')) { $chunks[1].decode_tps } else { '' }
    $d3 = if ($chunks.Count -ge 3 -and $chunks[2].Contains('decode_tps')) { $chunks[2].decode_tps } else { '' }
    $s += (Fmt-Num $p1), (Fmt-Num $d1), (Fmt-Num $d2), (Fmt-Num $d3), (Fmt-Num $canaryMBps)
    $s += (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
    ($s -join ',') | Out-File -Append -Encoding utf8 $summaryFile
    Write-Host ("  row done: status={0} canary={1}MB/s" -f $status, $canaryMBps)

    if ($status -ne 'ok') {
        Invoke-Abort "row $($r.row_id): $fail"
    }
}

"campaign $(Get-Date -Format 'yyyyMMdd_HHmmss') wave=$Wave done" | Out-File -Encoding utf8 (Join-Path $RES 'DONE.txt')
Write-Host ""
Write-Host "=== campaign done: results in $RES ==="
exit 0
