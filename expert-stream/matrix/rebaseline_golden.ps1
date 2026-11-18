# One-time re-baseline of matrix\golden\p1_golden.txt for the current row
# config (q8_0 KV). Runs llama-cli on p1_tech with the exact R08_G row args
# and extracts the 128-token generation from the console-UI stdout.
#
# Why: the committed golden was captured with f16 KV. q8_0 KV changes the
# logits slightly, so the old golden would fail the anchor check.
$ErrorActionPreference = 'Stop'

$ROOT  = 'D:\AI\llama.cpp'
$BIN   = Join-Path $ROOT 'build-matrix\bin\Release'
$CLI   = Join-Path $BIN 'llama-cli.exe'
$MODEL = 'D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf'
$MAT   = Join-Path $ROOT 'expert-stream\matrix'
$PROM  = Join-Path $MAT 'prompts\p1_tech.txt'
$GOLDEN= Join-Path $MAT 'golden\p1_golden.txt'

# preflight: the GPUs must be clean (this run loads the full model)
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $MAT 'matrix_preflight.ps1')
if ($LASTEXITCODE -ne 0) {
    Write-Host "preflight failed"
    exit 1
}

$outDir = Join-Path $MAT 'results\golden_rebake'
if (Test-Path $outDir) { Remove-Item -Recurse -Force $outDir }
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# exact R08_G row config (rows.tsv: ctx 8192, variant G, moe_cache 20476) + q8_0 KV
$args = @('-m', $MODEL, '-ngl', '99', '-ncmoe', '48', '--moe-cache-mib', '20476',
    '-lzm', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0',
    '-b', '512', '-ub', '512', '--temp', '0', '--repeat-penalty', '1.0',
    '-s', '42', '-st', '-lv', '4', '-c', '8192', '-f', $PROM, '-n', '128')
$stdout = Join-Path $outDir 'cli_stdout.txt'
$stderr = Join-Path $outDir 'cli_stderr.log'
Write-Host "running cli: $($args -join ' ')"
$p = Start-Process -FilePath $CLI -ArgumentList $args -WorkingDirectory $BIN -NoNewWindow `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
Write-Host ("cli pid {0} - waiting for it to finish (model load takes a few minutes)" -f $p.Id)

# poll HasExited: on .NET Framework a single WaitForExit() right after
# Start-Process with redirected output can return early with a null exit code
$sw = [System.Diagnostics.Stopwatch]::new()
$sw.Start()
while (-not $p.HasExited) {
    if ($sw.Elapsed -gt [TimeSpan]::FromMinutes(20)) {
        Write-Host 'ERROR: cli still running after 20 min - killing it'
        $p.Kill()
        exit 1
    }
    Start-Sleep -Milliseconds 500
}
$exitCode = $null
try { $exitCode = $p.ExitCode } catch { }
Write-Host ("cli finished, exit code: {0}" -f $exitCode)

# extract the generated text: after "[Start thinking]" (or after the "> "
# prompt echo when there is no thinking section), up to the "[ Prompt: ... ]"
# timing line
$txt = [System.IO.File]::ReadAllText($stdout, [System.Text.Encoding]::UTF8)
$lines = $txt -split "`r?`n"
$end = -1
for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match '^\[\s*Prompt:') { $end = $i; break }
}
if ($end -lt 0) {
    Write-Host "ERROR: no '[ Prompt:' timing line in $stdout - run did not complete"
    exit 1
}
$start = -1
for ($i = 0; $i -lt $end; $i++) {
    if ($lines[$i] -match '^\[Start thinking\]\s*$') { $start = $i + 1; break }
}
if ($start -lt 0) {
    for ($i = $end - 1; $i -ge 0; $i--) {
        if ($lines[$i] -match '^> .+') { $start = $i + 1; break }
    }
}
if ($start -lt 0 -or $start -ge $end) {
    Write-Host "ERROR: cannot locate the generated text in $stdout"
    exit 1
}
$gen = ($lines[$start..($end - 1)] -join "`n").Trim()
if ($gen.Length -lt 50) {
    Write-Host "ERROR: extracted text too short ($($gen.Length) chars), aborting"
    exit 1
}

[System.IO.File]::WriteAllText($GOLDEN, $gen, (New-Object System.Text.UTF8Encoding $false))
Write-Host ("new golden written: {0} chars -> {1}" -f $gen.Length, $GOLDEN)
Write-Host "--- new golden ---"
Write-Host $gen
Write-Host "------------------"
Write-Host "Verify the text is sane, then run run_matrix.bat (wave 1)."
