# ============================================================================
# Step 0 baselines - expert-stream (section 19 step 0, section 20.2)
#
# Runs both S2_SNAPSHOT.md baselines with the logits_dump harness
# (expert-stream/step0/harness): full logits dump per position, TTFT +
# decode throughput, cold and warm, plus determinism re-runs.
#
#   baseline 1 (upstream): build/ run without the KVEX MoE options
#   baseline 2 (S2):       build/ run with --moe-cache-mib 20480 --moe-fill-op
#
# Prerequisites:
#   - ~27 GB of FREE VRAM across both GPUs; checked before every run, the
#     run is skipped with a clear message if less is available (stop the
#     other GPU processes, e.g. the agent inference server, then re-run;
#     the script is idempotent, finished runs are not repeated)
#   - "py -3" available (cache eviction + final comparison)
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_baselines.ps1
#   options: -Ngen 256 -MinFreeVramMib 27000 -Prompt p1_tech
#            -Only all|s2|upstream -SkipEvict -SkipGreedy -Force
#   -Force re-runs runs that already have a manifest.json
#
# Outputs (expert-stream/step0/references/):
#   environment.json       tree rev, S2 snapshot id, driver/OS, model hashes
#   canonical_tokens.bin   teacher-forced sequence (from the S2 greedy run)
#   s2/<run>/              pos_*.bin, tokens.bin, manifest.json, console.log
#   upstream/<run>/
#   comparison.json/.txt   determinism + cross-baseline logit comparison
#   summary.txt            human readable summary
#   DONE.txt / FAILED.txt  terminal state
#
# Expected duration: ~40-90 min (8 model loads, 2 page-cache evictions,
# 256 decodes per run).
# ============================================================================
param(
    [int]    $Ngen = 256,
    [int]    $MinFreeVramMib = 27000,
    [string] $Prompt = "p1_tech",
    [ValidateSet("all", "s2", "upstream")] [string] $Only = "all",
    [switch] $SkipEvict,
    [switch] $SkipGreedy,
    [switch] $Force
)

$ErrorActionPreference = "Stop"

$Root    = "D:\AI\llama.cpp"
$Harn    = "$Root\expert-stream\step0\harness\build\Release\logits_dump.exe"
$Mdl     = "D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
$MdlDir  = "D:\models\unsloth-UD-IQ4_XS"
$PromptF = "$Root\expert-stream\bench\prompts\$Prompt.txt"
$Step0   = "$Root\expert-stream\step0"
$Ref     = "$Step0\references"
$Scratch = "$Root\expert-stream\bench\scratch\evict70.bin"
$EvictPy = "$Root\expert-stream\bench\evict_cache.py"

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

function Test-Vram {
    $free = Get-FreeVramMib
    Log "free VRAM: $free MiB (min $MinFreeVramMib)"
    if ($free -lt $MinFreeVramMib) {
        $apps = nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>$null
        if ($apps) { Log "GPU processes: $apps" }
        throw "not enough free VRAM ($free < $MinFreeVramMib MiB): stop the other GPU processes and re-run (the script is idempotent)"
    }
}

function Invoke-Run {
    param([string]$Baseline, [string]$Run, [bool]$Teacher, [bool]$Warmup, [bool]$Evict)

    $out = Join-Path $Ref "$Baseline\$Run"
    $mf = Join-Path $out "manifest.json"
    if (Test-Path $mf -and -not $Force) {
        Log ("skip {0}/{1}: manifest.json already present (use -Force to re-run)" -f $Baseline, $Run)
        return
    }
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $log = Join-Path $out "console.log"
    if (Test-Path $log) { Remove-Item $log }

    $a = @()
    $a += $Common
    if ($Baseline -eq "s2") { $a += $S2Extra }
    $a += @("--logits-out", $out, "--prompt-file", $PromptF, "--n-gen", "$Ngen", "--run-tag", "$Baseline/$Run")
    if ($Teacher) { $a += @("--tokens-file", (Join-Path $Ref "canonical_tokens.bin")) }
    if (-not $Warmup) { $a += "--no-warmup" }

    Log ("start {0}/{1} teacher={2} warmup={3} evict={4}" -f $Baseline, $Run, $Teacher, $Warmup, $Evict)
    Test-Vram
    if ($Evict -and -not $SkipEvict) {
        Log "evicting the OS file cache (70 GB scratch read) ..."
        & py -3 $EvictPy $Scratch 70 *>&1 | Tee-Object -FilePath $log -Append
    }
    & $Harn @a 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        throw "run $Baseline/$Run failed (exit $LASTEXITCODE), see $log"
    }
    $mf = Join-Path $out "manifest.json"
    if (-not (Test-Path $mf)) { throw "no manifest for $Baseline/$Run" }
    $m = Get-Content $mf -Raw | ConvertFrom-Json
    Log ("done {0}/{1}: ttft={2:N1} ms decode={3:N2} t/s sha={4}" -f
        $Baseline, $Run, $m.ttft_ms, $m.decode_tps, $m.sha256_all.Substring(0, 12))
}

function Write-Environment {
    $gitRev  = (git -C $Root rev-parse HEAD 2>$null).Trim()
    $gitHead = (git -C $Root log -1 --format=%H 2>$null).Trim()
    $nDirty  = (git -C $Root status --porcelain 2>$null | Measure-Object).Count
    $drv = (nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>$null | Select-Object -First 1).Trim()
    $cuda = (nvidia-smi 2>$null | Select-String "CUDA Version" | Select-Object -First 1) -replace ".*CUDA Version:\s*", ""
    $osv = [System.Environment]::OSVersion
    $os = "{0} {1}" -f $env:OS, $osv.Version

    # model hashes (cached by size + mtime)
    $hf = Join-Path $Ref "model_hashes.json"
    $hashes = $null
    if (Test-Path $hf) { $hashes = Get-Content $hf -Raw | ConvertFrom-Json }
    $files = @()
    foreach ($sh in (Get-ChildItem $MdlDir -Filter "*.gguf" -File | Sort-Object Name)) {
        $h = $null
        if ($hashes -and $hashes.files) {
            foreach ($e in $hashes.files) {
                if ($e.name -eq $sh.Name -and [int64]$e.size -eq $sh.Length -and $e.mtime -eq $sh.LastWriteTimeUtc.ToString("o")) {
                    $h = $e.sha256
                }
            }
        }
        if (-not $h) {
            Log "hashing $($sh.Name) ($([math]::Round($sh.Length/1GB, 2)) GB) ..."
            $h = (Get-FileHash $sh.FullName -Algorithm SHA256).Hash.ToLower()
        }
        $files += [pscustomobject]@{ name = $sh.Name; size = $sh.Length; mtime = $sh.LastWriteTimeUtc.ToString("o"); sha256 = $h }
    }
    [pscustomobject]@{ files = $files } | ConvertTo-Json -Depth 3 | Set-Content $hf

    $env = [pscustomobject]@{
        recorded     = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
        tree         = "feature/expert-stream"
        git_head     = $gitHead
        git_dirty_files = $nDirty
        s2_snapshot  = "expert-stream/step0/S2_SNAPSHOT.md + s2_uncommitted.patch (HEAD 90efe9052ee7179bc5f993b63dfac57a0dac445c)"
        cuda_driver  = $drv
        cuda_version = $cuda
        os           = $os
        harness      = (Get-Item $Harn).LastWriteTime.ToString("o")
        n_gen        = $Ngen
        prompt       = $Prompt
        min_free_vram_mib = $MinFreeVramMib
        model        = $Mdl
    }
    $env | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $Ref "environment.json")
    return $env
}

function Write-Summary([string]$State) {
    $lines = @()
    $lines += "step 0 baselines - $State - $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    $lines += "harness: $Harn"
    $lines += "model:   $Mdl"
    $lines += "prompt:  $Prompt (n_gen=$Ngen)"
    $lines += ""
    foreach ($b in @("s2", "upstream")) {
        $bdir = Join-Path $Ref $b
        if (-not (Test-Path $bdir)) { continue }
        $lines += "[$b]"
        foreach ($d in (Get-ChildItem $bdir -Directory | Sort-Object Name)) {
            $mf = Join-Path $d.FullName "manifest.json"
            if (-not (Test-Path $mf)) { $lines += "  $($d.Name): (no manifest)"; continue }
            $m = Get-Content $mf -Raw | ConvertFrom-Json
            $lines += ("  {0,-12} ttft={1,8:N1} ms  decode={2,7:N2} t/s  sha256_all={3}" -f
                $d.Name, $m.ttft_ms, $m.decode_tps, $m.sha256_all)
            $lines += ("  {0,-12} mode={1} tokens_sha256={2}" -f "  ", $m.mode, $m.token_seq_sha256)
        }
        $lines += ""
    }
    $cmp = Join-Path $Ref "comparison.txt"
    if (Test-Path $cmp) {
        $lines += "== comparison =="
        $lines += (Get-Content $cmp)
    }
    $lines | Set-Content (Join-Path $Ref "summary.txt")
    $lines | ForEach-Object { Write-Host $_ }
}
# ================= main =================
$canon = Join-Path $Ref "canonical_tokens.bin"
if ($SkipGreedy -and -not (Test-Path $canon)) {
    throw "-SkipGreedy requires $canon (run once without -SkipGreedy first)"
}

try {
    New-Item -ItemType Directory -Force -Path $Ref | Out-Null

    foreach ($p in @($Harn, $Mdl, $PromptF, $EvictPy)) {
        if (-not (Test-Path $p)) { throw "missing: $p" }
    }

    Log "=== step 0 baselines (start) ==="
    Write-Environment | Out-Null

    # other GPU processes, informational
    $apps = nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>$null
    if ($apps) { Log "GPU compute apps: $apps" }

    $doS2 = ($Only -in @("all", "s2"))
    $doUp = ($Only -in @("all", "upstream"))

    if ($doS2) {
        if (-not $SkipGreedy) {
            if (Test-Path $canon) {
                Invoke-Run -Baseline s2 -Run greedy -Teacher:$false -Warmup:$true -Evict:$false
                $new = Get-FileHash $canon -Algorithm SHA256
                $cur = Get-FileHash (Join-Path $Ref "s2\greedy\tokens.bin") -Algorithm SHA256
                if ($new.Hash -ne $cur.Hash) {
                    Log "WARNING: the new S2 greedy sequence differs from the canonical one; keeping the canonical (determinism issue to investigate)"
                } else {
                    Log "canonical sequence reproduced by the S2 greedy run (determinism OK)"
                }
            } else {
                Invoke-Run -Baseline s2 -Run greedy -Teacher:$false -Warmup:$true -Evict:$false
                Copy-Item (Join-Path $Ref "s2\greedy\tokens.bin") $canon
                Log "canonical sequence recorded from the S2 greedy run"
            }
        }
        Invoke-Run -Baseline s2 -Run cold -Teacher:$true -Warmup:$false -Evict:$true
        Invoke-Run -Baseline s2 -Run warm -Teacher:$true -Warmup:$true -Evict:$false
        Invoke-Run -Baseline s2 -Run warm_rerun -Teacher:$true -Warmup:$true -Evict:$false
    }

    if ($doUp) {
        if (-not $SkipGreedy) {
            Invoke-Run -Baseline upstream -Run greedy -Teacher:$false -Warmup:$true -Evict:$false
        }
        Test-Vram
        Invoke-Run -Baseline upstream -Run cold -Teacher:$true -Warmup:$false -Evict:$true
        Test-Vram
        Invoke-Run -Baseline upstream -Run warm -Teacher:$true -Warmup:$true -Evict:$false
        Test-Vram
        Invoke-Run -Baseline upstream -Run warm_rerun -Teacher:$true -Warmup:$true -Evict:$false
    }

    # numerical comparison
    Log "comparing the recorded references ..."
    & py -3 "$Step0\compare_references.py" $Ref $Ngen
    if ($LASTEXITCODE -ne 0) {
        Log "WARNING: comparison failed (see above); the runs themselves succeeded"
    }

    Write-Summary "completed"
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
