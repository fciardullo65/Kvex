# ============================================================================
# Step 2 capture run (section 19, step 2)
#
# Runs the capture_dump harness (expert-stream/step2/harness) twice with
# the step 0 S2 baseline configuration - the 93.7 GB model does not fit in
# RAM, so the S2 expert streaming is required:
#
#   run "off": --moe-predict off, -n-gen 64
#              node-count + timing baseline (the flag-off path is the
#              original execution path: no capture nodes, no capture
#              buffers)
#   run "on":  --moe-predict on,  full -n-gen
#              the capture (taps, router statistics, token ids) plus the
#              node counts and the timing
#
# then the validation:
#   check_capture.py    format, SHA256, token chain, tap L2 self-check,
#                       distribution comparison against batch-002b, the
#                       node-count delta vs the flag-off run
#   gen_replay_ref.py   PyTorch head 184 on 256 capture rows (the replay
#                       reference for head184_replay)
#   head184_replay.exe  GGUF head replay vs the PyTorch reference (CPU)
#
# Prerequisites (checked, the run aborts with a clear message otherwise):
#   - >= 27 GB free VRAM across both GPUs (stop the other GPU processes,
#     e.g. the agent inference server, then re-run; the script is
#     idempotent, finished runs are not repeated)
#   - >= 35 GB free RAM (the dense layers that do not fit in VRAM sit in
#     RAM)
#   - "py -3" available
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_capture.ps1
#   options: -Ngen 1024 -Prompt p1_tech -Only all|off|on -Force
#
# Outputs (expert-stream/step2/references/):
#   off/            manifest.json, console.log
#   on/             taps.bin, stats.bin, token_ids.bin, manifest.json,
#                   console.log, checks.json
#   replay_ref/     in_taps.bin, in_stats.bin, in_ids.bin, ref_*.bin
#   replay.log      the head184_replay output
#   summary.txt     human readable summary
#   DONE.txt / FAILED.txt  terminal state
#
# Expected duration: ~15-30 min (2 model loads, 64 + 1024 decodes,
# checks, replay).
# ============================================================================
param(
    [int]    $Ngen = 1024,
    [string] $Prompt = "p1_tech",
    [ValidateSet("all", "off", "on")] [string] $Only = "all",
    [int]    $MinFreeVramMib = 27000,
    [int]    $MinFreeRamGb = 35,
    [switch] $Force
)

$ErrorActionPreference = "Stop"

$Root      = "D:\AI\llama.cpp"
$Harn      = "$Root\expert-stream\step2\harness\build\Release\capture_dump.exe"
$Replay    = "$Root\expert-stream\step1\build\Release\head184_replay.exe"
$HeadGguf  = "$Root\expert-stream\step1\head184.gguf"
$Mdl       = "D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
$PromptF   = "$Root\expert-stream\bench\prompts\$Prompt.txt"
$RefBatch  = "$Root\expert-stream\research\data\traces\compact\batch-002b"
$Step2     = "$Root\expert-stream\step2"
$Ref       = "$Step2\references"

$Common = @("-m", $Mdl,
    "-ngl", "99", "-ncmoe", "48", "-lzm", "on",
    "-ctk", "q8_0", "-ctv", "q8_0",
    "-c", "8192", "-b", "512", "-ub", "512",
    "--temp", "0", "--repeat-penalty", "1.0", "-s", "42")
$S2Extra = @("--moe-cache-mib", "20480", "--moe-fill-op")

function Log($msg) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg) }

function Get-FreeVramMib {
    $lines = nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null
    $sum = 0
    foreach ($l in $lines) { $sum += [int]$l.Trim() }
    return $sum
}

function Get-FreeRamGb {
    $os = Get-CimInstance -ClassName Win32_OperatingSystem
    return [math]::Floor($os.FreePhysicalMemory / 1MB)
}

function Test-Resources {
    $free = Get-FreeVramMib
    Log "free VRAM: $free MiB (min $MinFreeVramMib)"
    if ($free -lt $MinFreeVramMib) {
        $apps = nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>$null
        if ($apps) { Log "GPU processes: $apps" }
        throw "not enough free VRAM ($free < $MinFreeVramMib MiB): stop the other GPU processes and re-run (the script is idempotent)"
    }
    $ram = Get-FreeRamGb
    Log "free RAM: $ram GB (min $MinFreeRamGb)"
    if ($ram -lt $MinFreeRamGb) {
        throw "not enough free RAM ($ram < $MinFreeRamGb GB): free RAM and re-run (the script is idempotent)"
    }
}

function Invoke-Run {
    param([string]$Run, [string]$Out, [switch]$MoePredict, [int]$NgenThis)
    $mf = Join-Path $Out "manifest.json"
    if (Test-Path $mf -and -not $Force) {
        Log "skip $Run: manifest.json already present (use -Force to re-run)"
        return
    }
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    $log = Join-Path $Out "console.log"
    if (Test-Path $log) { Remove-Item $log }

    $a = @()
    $a += $Common
    $a += $S2Extra
    if ($MoePredict) { $a += "--moe-predict" }
    $a += @("--capture-out", $Out, "--prompt-file", $PromptF, "--n-gen", "$NgenThis", "--run-tag", "step2/$Run")

    Log "start $Run (moe-predict=$($MoePredict), n-gen=$NgenThis)"
    Test-Resources
    & $Harn @a 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        throw "run $Run failed (exit $LASTEXITCODE), see $log"
    }
    $m = Get-Content $mf -Raw | ConvertFrom-Json
    Log ("done $Run: rows={0} ttft={1:N1} ms decode={2:N2} t/s nodes={3}" -f
        $m.n_rows, $m.ttft_ms, $m.decode_tps, $m.node_counts.decode_min)
}

try {
    New-Item -ItemType Directory -Force -Path $Ref | Out-Null
    foreach ($p in @($Harn, $Replay, $HeadGguf, $Mdl, $PromptF, $RefBatch)) {
        if (-not (Test-Path $p)) { throw "missing: $p" }
    }

    Log "=== step 2 capture (start) ==="
    $apps = nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>$null
    if ($apps) { Log "GPU compute apps: $apps" }

    if ($Only -in @("all", "off")) {
        Invoke-Run -Run off -Out (Join-Path $Ref "off") -MoePredict:$false -NgenThis 64
    }
    if ($Only -in @("all", "on")) {
        Invoke-Run -Run on -Out (Join-Path $Ref "on") -MoePredict:$true -NgenThis $Ngen
    }

    if ($Only -eq "on" -and -not (Test-Path (Join-Path $Ref "off\manifest.json"))) {
        throw "the 'on' run needs the 'off' baseline manifest (re-run with -Only all or -Force)"
    }

    # validation
    $offMf = Join-Path $Ref "off\manifest.json"
    Log "validating the capture ..."
    $checkArgs = @((Join-Path $Step2 "check_capture.py"), (Join-Path $Ref "on"),
                   "--expect", "on", "--ref-batch", $RefBatch,
                   "--out", (Join-Path $Ref "on\checks.json"))
    if (Test-Path $offMf) { $checkArgs += @("--off-manifest", $offMf) }
    & py -3 @checkArgs 2>&1 | Tee-Object -FilePath (Join-Path $Ref "checks.log") -Append
    if ($LASTEXITCODE -ne 0) {
        throw "check_capture.py failed (exit $LASTEXITCODE), see $Ref\checks.log"
    }

    Log "generating the replay reference (256 rows) ..."
    $refDir = Join-Path $Ref "replay_ref"
    & py -3 (Join-Path $Step2 "gen_replay_ref.py") (Join-Path $Ref "on") $refDir 2>&1 | Tee-Object -FilePath (Join-Path $Ref "gen_replay_ref.log") -Append
    if ($LASTEXITCODE -ne 0) {
        throw "gen_replay_ref.py failed (exit $LASTEXITCODE)"
    }

    Log "running the GGUF head replay (CPU) ..."
    & $Replay --model $HeadGguf --ref $refDir --n 256 2>&1 | Tee-Object -FilePath (Join-Path $Ref "replay.log") -Append
    if ($LASTEXITCODE -ne 0) {
        throw "head184_replay failed (exit $LASTEXITCODE), see $Ref\replay.log"
    }

    # summary
    $lines = @()
    $lines += "step 2 capture - completed - $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    $lines += "harness: $Harn"
    $lines += "model:   $Mdl"
    $lines += "prompt:  $Prompt (n_gen=$Ngen)"
    foreach ($r in @("off", "on")) {
        $mf = Join-Path $Ref "$r\manifest.json"
        if (-not (Test-Path $mf)) { continue }
        $m = Get-Content $mf -Raw | ConvertFrom-Json
        $lines += ("[{0}] rows={1} ttft={2:N1} ms decode={3:N2} t/s nodes(prefill/decode)={4}/{5} moe_predict={6}" -f
            $r, $m.n_rows, $m.ttft_ms, $m.decode_tps, $m.node_counts.prefill, $m.node_counts.decode_min, $m.moe_predict)
    }
    $lines += ""
    $lines += "== checks =="
    $lines += (Get-Content (Join-Path $Ref "checks.log") -ErrorAction SilentlyContinue)
    $lines += ""
    $lines += "== replay (GGUF vs PyTorch) =="
    $lines += (Get-Content (Join-Path $Ref "replay.log") -ErrorAction SilentlyContinue)
    $lines | Set-Content (Join-Path $Ref "summary.txt")
    $lines | ForEach-Object { Write-Host $_ }

    Get-Date | Out-File (Join-Path $Ref "DONE.txt")
    Log "=== done: $Ref ==="
    exit 0
}
catch {
    Log "FAILED: $($_.Exception.Message)"
    Log "see references/ for the runs completed so far; fix the issue and re-run (the script is idempotent)"
    (Get-Date) + " " + $_.Exception.Message | Out-File (Join-Path $Ref "FAILED.txt")
    exit 1
}
