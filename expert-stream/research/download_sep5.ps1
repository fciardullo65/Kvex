# Selective download of the compact OOS trace batch (sep5_s01) for E3.
# sep5_s01 is the author's holdout/dev batch: NOT one of the 184 head's 10
# training sources (see heads/184_5tap_head_2M.json "sources"), so head
# coverage measured here is genuinely out-of-sample.
# Only the files the simulator and the head need; skips labels/logits.
$ErrorActionPreference = "Stop"
$base = "https://huggingface.co/datasets/aswinkumar99/qwen3.8-flash-next-expert-traces/resolve/main/compact/sep5_s01"
$dst = "D:\AI\llama.cpp\expert-stream\research\data\traces\compact\sep5_s01"
New-Item -ItemType Directory -Force -Path $dst | Out-Null
$files = @(
    "experts.npy",
    "gates.npy",
    "taps.npy",
    "stats.npy",
    "token_id.npy",
    "req_index.npy",
    "req_pos.npy",
    "req_id_raw.npy",
    "session_index.npy",
    "sessions.json",
    "manifest.json",
    "holdout_rows.npy"
)
foreach ($f in $files) {
    $out = Join-Path $dst $f
    if ((Test-Path $out) -and ((Get-Item $out).Length -gt 0)) {
        Write-Output "skip $f (exists)"
        continue
    }
    Write-Output "downloading $f ..."
    curl.exe -L --fail -s -o $out "$base/$f"
    if ($LASTEXITCODE -ne 0) { throw "curl failed for $f" }
    Write-Output ("done {0} {1} bytes" -f $f, (Get-Item $out).Length)
}
Write-Output "all files downloaded to $dst"
