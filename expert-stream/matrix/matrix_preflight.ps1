# Preflight for the matrix campaign. Exits non-zero if the machine is not ready.
$SRV = 'D:\AI\llama.cpp\build-matrix\bin\Release\llama-server.exe'

if (-not (Test-Path $SRV)) {
    Write-Host "ERROR: $SRV not found - build the matrix first"
    exit 1
}

# leftover matrix processes (this build)
$left = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith('D:\AI\llama.cpp\build-matrix') })
if ($left.Count -gt 0) {
    Write-Host "ERROR: leftover matrix llama process(es):"
    $left | ForEach-Object { Write-Host ("  pid {0} {1}" -f $_.Id, $_.ProcessName) }
    Write-Host "Kill them first."
    exit 1
}

# other llama processes (e.g. the agent's own inference server) - warn only
$other = @(Get-Process -Name llama-server, llama-cli, llama-tokenize, llama-perplexity -ErrorAction SilentlyContinue)
if ($other.Count -gt 0) {
    Write-Host "WARNING: other llama process(es) running (they may hold VRAM):"
    $other | ForEach-Object { Write-Host ("  pid {0} {1} {2}" -f $_.Id, $_.ProcessName, $_.Path) }
    Write-Host "The campaign needs ~15.7 GB free on GPU0 and ~11.8 GB on GPU1 (worst case row R08_G)."
}

# GPU free VRAM (thresholds = worst case row R08_G with q8_0 KV and parallel 1:
# ~15440 MiB on GPU0, ~11400 MiB on GPU1 for the H/HO rows)
$g = & nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits
$f = @($g | ForEach-Object { [int]($_.Trim() -split '\s*,\s*')[1] })
Write-Host ("GPU0 free: {0} MiB, GPU1 free: {1} MiB" -f $f[0], $f[1])
if ($f.Count -lt 2 -or $f[0] -lt 15750 -or $f[1] -lt 11800) {
    Write-Host "ERROR: not enough free VRAM (need >= ~15750 MiB on GPU0 and >= ~11800 MiB on GPU1)."
    Write-Host "Stop the other llama process(es), close GPU-using desktop apps, and re-run."
    exit 1
}
Write-Host "preflight OK"
exit 0
