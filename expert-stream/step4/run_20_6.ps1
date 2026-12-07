# ============================================================================
# Step 4 runtime verification (design section 20.6)
#
# Runs the step4_dump harness (expert-stream/step4/harness) three times with
# the step 0 S2 baseline configuration (the 93.7 GB model does not fit in
# RAM, the MoE experts are streamed from the GGUF file in all three runs):
#
#   run "off":      no --moe-stream (the original execution path, the S2
#                   SLRU expert cache: the baseline of the comparison, and
#                   the section 20.12 flag-off regression at the same time)
#   run "on-all":   --moe-stream, --moe-vram-mib auto (0, from the free
#                   VRAM): the all-resident GPU-only path. Acceptance
#                   (20.6): the longest BIT-IDENTICAL logits suffix >=
#                   n_gen (the expert window fills over the prefix) and the
#                   token chain identical.
#   run "on-mixed": --moe-stream with a small --moe-vram-mib (the CPU/GPU
#                   mixed path, the CPU group runs the non-resident units).
#                   Acceptance (20.6): within the tolerance policy (max
#                   abs logit diff, per-row cosine, the token agreement is
#                   reported, divergence allowed).
#
# then the validation:
#   check_20_6.py     config identity, per-row bit-identity, the longest
#                     bit-identical suffix, the metrics on the non-
#                     identical rows, the token chain (see the script)
#
# Prerequisites (checked, the run aborts with a clear message otherwise):
#   - >= $MinFreeVramMib free VRAM across both GPUs (STOP the other GPU
#     processes, e.g. the agent inference server that runs this session,
#     then re-run; the script is idempotent, finished runs are not
#     repeated)
#   - >= $MinFreeRamGb free RAM
#   - "py -3" available
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_20_6.ps1
#   options: -Ngen 256 -Prompt p1_tech -Only all|off|on-all|on-mixed
#            -VramMibAll 0 -VramMibMixed 1536
#            -ExpectBitSuffix -1 (auto = Ngen) -MaxAbsMixed 0.5
#            -MinCosineMixed 0.999 -Force
#
# Outputs (expert-stream/step4/results/):
#   off/         logits.bin, token_ids.bin, manifest.json, console.log
#   on-all/      the same
#   on-mixed/    the same
#   check_all.log / check_all.json
#   check_mixed.log / check_mixed.json
#   summary.txt  human readable summary
#   DONE.txt / FAILED.txt  terminal state
#
# Expected duration: ~30-60 min (3 model loads, 3 x (prefill + Ngen
# decodes), checks).
# ============================================================================
param(
    [int]    $Ngen = 256,
    [string] $Prompt = "p1_tech",
    [ValidateSet("all", "off", "on-all", "on-mixed")] [string] $Only = "all",
    [int]    $VramMibAll = 0,
    [int]    $VramMibMixed = 1536,
    [int]    $ExpectBitSuffix = -1,
    [double] $MaxAbsMixed = 0.5,
    [double] $MinCosineMixed = 0.999,
    [int]    $MinFreeVramMib = 27000,
    [int]    $MinFreeRamGb = 35,
    [switch] $Force
)

$ErrorActionPreference = "Stop"

$Root   = "D:\AI\llama.cpp"
$Harn   = "$Root\expert-stream\step4\harness\build\Release\step4_dump.exe"
$Mdl    = "D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
$PromptF = "$Root\expert-stream\bench\prompts\$Prompt.txt"
$Step4  = "$Root\expert-stream\step4"
$Check  = "$Step4\check_20_6.py"
$Ref    = "$Step4\results"

# the step 0 baseline configuration (the dense layers in VRAM, -c 8192)
$Common = @("-m", $Mdl,
    "-ngl", "99", "-lzm", "on",
    "-ctk", "q8_0", "-ctv", "q8_0",
    "-c", "8192", "-b", "512", "-ub", "512",
    "--temp", "0", "--repeat-penalty", "1.0", "-s", "42")
# the off baseline keeps the MoE expert layers in the CPU (the S2 SLRU
# cache path); the engine runs stream the experts from the file and drop
# -ncmoe and the moe-cache flags (the documented reference, STEP4_WORK_STATE 11)
$OffExtra = @("-ncmoe", "48", "--moe-cache-mib", "20480", "--moe-fill-op")

if ($ExpectBitSuffix -lt 0) { $ExpectBitSuffix = $Ngen }

function Log($msg) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg) }

function Get-FreeVramMib {
    $lines = nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null
    $sum = 0
    if ($LASTEXITCODE -ne 0 -or -not $lines) {
        throw "nvidia-smi could not read free VRAM"
    }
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
        $apps = @(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>$null)
        if ($apps.Count -gt 0) {
            Log "GPU processes (first 6 entries): $(($apps | Select-Object -First 6) -join '; ')"
        }
        throw "not enough free VRAM ($free < $MinFreeVramMib MiB): free VRAM or explicitly adjust -MinFreeVramMib after verifying the memory budget"
    }
    $ram = Get-FreeRamGb
    Log "free RAM: $ram GB (min $MinFreeRamGb)"
    if ($ram -lt $MinFreeRamGb) {
        throw "not enough free RAM ($ram < $MinFreeRamGb GB): free RAM and re-run (the script is idempotent)"
    }
}

function Invoke-Run {
    param([string]$Run, [string]$Out, [string[]]$Extra, [int]$NgenThis)
    $mf = Join-Path $Out "manifest.json"
    # Skip only complete runs.  A manifest alone may belong to a failed run.
    if ((Test-Path $mf) -and (-not $Force)) {
        $logitsFile = Join-Path $Out "logits.bin"
        $tokensFile = Join-Path $Out "token_ids.bin"
        if ((Test-Path $logitsFile) -and (Test-Path $tokensFile) -and
            ((Get-Item $logitsFile).Length -gt 0) -and
            ((Get-Item $tokensFile).Length -gt 0)) {
            Log "skip ${Run}: complete output already present (use -Force to re-run)"
            return
        }
        Log "incomplete prior output for ${Run}; repeating the run"
    }
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    # Invalidate the old completion marker before starting a new run.
    if (Test-Path $mf) { Remove-Item $mf -Force }
    $log = Join-Path $Out "console.log"
    if (Test-Path $log) { Remove-Item $log }

    $a = @()
    $a += $Common
    $a += $Extra
    $a += @("--dump-out", $Out, "--prompt-file", $PromptF, "--n-gen", "$NgenThis", "--run-tag", "step4/$Run")

    Log "start $Run ($($Extra -join ' '))"
    Test-Resources
    # Windows PowerShell 5.1 may promote a native program's stderr to a
    # terminating error under Stop, even if the program exits successfully.
    $savedEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $Harn @a 2>&1 | Tee-Object -FilePath $log -Append
        $runExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $savedEap
    }
    if ($runExitCode -ne 0) {
        throw "run $Run failed (exit $runExitCode), see $log"
    }
    $m = Get-Content $mf -Raw | ConvertFrom-Json
    Log ("done ${Run}: rows={0} ttft={1:N1} ms decode={2:N2} t/s moe_stream={3} vram_mib={4}" -f
        $m.n_rows, $m.ttft_ms, $m.decode_tps, $m.moe_stream, $m.moe_vram_mib)
}

try {
    New-Item -ItemType Directory -Force -Path $Ref | Out-Null
    foreach ($p in @($Harn, $Mdl, $PromptF, $Check)) {
        if (-not (Test-Path $p)) { throw "missing: $p" }
    }

    Log "=== step 4 20.6 verification (start) ==="
    # A previous PASS cannot be considered current once a new test starts,
    # even if the harness crashes before reaching the comparison stage.
    $doneFile = Join-Path $Ref "DONE.txt"
    $failedFile = Join-Path $Ref "FAILED.txt"
    if (Test-Path $doneFile) { Remove-Item $doneFile -Force }
    if (Test-Path $failedFile) { Remove-Item $failedFile -Force }
    if (-not (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue)) {
        throw "nvidia-smi not found: check NVIDIA driver / PATH"
    }
    if (-not (Get-Command "py" -ErrorAction SilentlyContinue)) {
        throw "Python launcher 'py' not found: install Python or add py.exe to PATH"
    }
    # On Windows nvidia-smi may report many desktop graphics apps, not
    # necessarily processes using substantial GPU compute or VRAM.

    # the engine runs (the off run has no --moe-stream, the S2 cache does)
    $OnAllExtra   = @("--moe-stream")
    if ($VramMibAll -gt 0) { $OnAllExtra += @("--moe-vram-mib", "$VramMibAll") }
    $OnMixedExtra = @("--moe-stream", "--moe-vram-mib", "$VramMibMixed")

    if ($Only -in @("all", "off")) {
        Invoke-Run -Run off      -Out (Join-Path $Ref "off")      -Extra $OffExtra -NgenThis $Ngen
    }
    if ($Only -in @("all", "on-all")) {
        Invoke-Run -Run "on-all" -Out (Join-Path $Ref "on-all")   -Extra $OnAllExtra   -NgenThis $Ngen
    }
    if ($Only -in @("all", "on-mixed")) {
        Invoke-Run -Run "on-mixed" -Out (Join-Path $Ref "on-mixed") -Extra $OnMixedExtra -NgenThis $Ngen
    }

    $offMf = Join-Path $Ref "off\manifest.json"
    if (-not (Test-Path $offMf)) {
        throw "the 'off' baseline is missing (re-run with -Only all or -Only off -Force)"
    }

    $overall = $true
    $checkResults = @{}

    # pair 1: the all-resident path (the bit-identity acceptance)
    if ($Only -in @("all", "on-all")) {
        Log "checking off vs on-all (the all-resident acceptance) ..."
        $args1 = @($Check, "--base", (Join-Path $Ref "off"), "--test", (Join-Path $Ref "on-all"),
                   "--expect-bit-suffix", "$ExpectBitSuffix",
                   "--out", (Join-Path $Ref "check_all.json"))
        $savedEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            & py -3 @args1 2>&1 | Tee-Object -FilePath (Join-Path $Ref "check_all.log")
            $checkExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $savedEap
        }
        if ($checkExitCode -ne 0) {
            $overall = $false
            $checkResults["all-resident"] = "FAIL"
        } else {
            $checkResults["all-resident"] = "PASS"
        }
    }

    # pair 2: the mixed CPU/GPU path (the tolerance acceptance)
    if ($Only -in @("all", "on-mixed")) {
        Log "checking off vs on-mixed (the mixed-path tolerance) ..."
        $args2 = @($Check, "--base", (Join-Path $Ref "off"), "--test", (Join-Path $Ref "on-mixed"),
                   "--max-abs", "$MaxAbsMixed", "--min-cosine", "$MinCosineMixed",
                   "--allow-token-divergence",
                   "--out", (Join-Path $Ref "check_mixed.json"))
        $savedEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            & py -3 @args2 2>&1 | Tee-Object -FilePath (Join-Path $Ref "check_mixed.log")
            $checkExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $savedEap
        }
        if ($checkExitCode -ne 0) {
            $overall = $false
            $checkResults["mixed"] = "FAIL"
        } else {
            $checkResults["mixed"] = "PASS"
        }
    }

    # summary
    $lines = @()
    $lines += "step 4 section 20.6 verification - $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    $lines += "harness: $Harn"
    $lines += "model:   $Mdl"
    $lines += "prompt:  $Prompt (n_gen=$Ngen)"
    $lines += "vram_mib: on-all=$VramMibAll (0=auto) on-mixed=$VramMibMixed"
    foreach ($r in @("off", "on-all", "on-mixed")) {
        $mf = Join-Path $Ref "$r\manifest.json"
        if (-not (Test-Path $mf)) { continue }
        $m = Get-Content $mf -Raw | ConvertFrom-Json
        $lines += ("[{0}] rows={1} ttft={2:N1} ms decode={3:N2} t/s moe_stream={4} vram_mib={5}" -f
            $r, $m.n_rows, $m.ttft_ms, $m.decode_tps, $m.moe_stream, $m.moe_vram_mib)
    }
    $lines += ""
    $lines += "== checks =="
    foreach ($k in $checkResults.Keys) {
        $lines += ("[{0}] {1}" -f $k.ToUpper(), $checkResults[$k])
        $logFile = Join-Path $Ref ("check_{0}.log" -f ($(if ($k -eq "all-resident") { "all" } else { "mixed" })))
        $lines += (Get-Content $logFile -ErrorAction SilentlyContinue)
        $lines += ""
    }
    # A partial invocation cannot prove the full 20.6 acceptance criteria.
    $status = if (-not $overall) { "FAIL" } elseif ($Only -ne "all") { "PARTIAL" } else { "PASS" }
    $lines += "OVERALL: $status"
    $lines | Set-Content (Join-Path $Ref "summary.txt")
    $lines | ForEach-Object { Write-Host $_ }

    if ($status -eq "PASS") {
        Get-Date | Out-File $doneFile
        Log "=== done: $Ref (all checks passed) ==="
        exit 0
    } elseif ($status -eq "PARTIAL") {
        Log "=== partial run complete: $Ref (not a full 20.6 PASS) ==="
        exit 0
    } else {
        "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') some check failed" | Out-File $failedFile
        Log "=== done: $Ref (a check failed, see summary.txt) ==="
        exit 1
    }
}
catch {
    Log "FAILED: $($_.Exception.Message)"
    Log "see results/ for the runs completed so far; fix the issue and re-run (the script is idempotent)"
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $($_.Exception.Message)" | Out-File (Join-Path $Ref "FAILED.txt")
    exit 1
}
