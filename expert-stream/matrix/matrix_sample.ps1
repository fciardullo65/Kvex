# Samples the working set of one exact PID (the row's llama-server), the OS
# physical memory, the integrated physical-disk read bytes (1 Hz), and both
# GPUs' used VRAM (nvidia-smi, refreshed every ~10 s).
#
# Coldness of a request comes from the diskIntGB column of THIS file (integrated
# physical-disk read bytes over the request window), never from the app's cache
# counters. Locking on the exact PID (not the name) makes this safe even while
# another llama-server (e.g. the agent's inference server) is running.
#
# CSV columns: time, pid, wsGB, osFreeGB, diskMBs, diskIntGB, vram0GB, vram1GB
#   diskMBs    - physical disk read rate at the sample (MB/s, all disks)
#   diskIntGB  - running integral of physical disk read bytes since start
#   vram*GB    - nvidia-smi memory.used, refreshed every ~10 s (carried between)
param(
    [int]$TargetPid = 0,
    [string]$OutCsv = '',
    [double]$IntervalSec = 1.0,
    [double]$MaxMinutes = 720,
    [double]$VramIntervalSec = 10.0
)

$errLog = Join-Path $PSScriptRoot 'sampler_error.log'
# CSV fields must use dot decimals regardless of the OS locale
[Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture
trap {
    "sampler error: $($_.Exception.Message)`n$($_.ScriptStackTrace)" | Out-File -Append -Encoding utf8 $errLog
    exit 1
}
if ($TargetPid -le 0 -or $OutCsv -eq '') {
    "ERROR matrix_sample: missing required params (TargetPid=$TargetPid OutCsv='$OutCsv') - sampler not started" |
        Out-File -Append -Encoding utf8 $errLog
    return
}

$utf8 = [System.Text.UTF8Encoding]::new($false)
$sw = [System.Diagnostics.Stopwatch]::new()
$started = [DateTime]::Now
$found = $false
$diskBytes = 0.0
$lastElapsed = 0.0
$vram0 = ''
$vram1 = ''
$lastVram = [DateTime]::MinValue
$line0 = "time,pid,wsGB,osFreeGB,diskMBs,diskIntGB,vram0GB,vram1GB"

function Get-DiskRate {
    try {
        $d = Get-CimInstance Win32_PerfFormattedData_PerfDisk_PhysicalDisk -Filter "Name='_Total'"
        if ($null -ne $d) { return [double]$d.DiskReadBytesPersec }
    } catch { }
    return -1.0
}

function Get-Vram {
    try {
        $lines = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        if ($lines -and $lines.Count -ge 2) {
            $script:vram0 = [math]::Round([double]$lines[0].Trim() / 1024, 2)
            $script:vram1 = [math]::Round([double]$lines[1].Trim() / 1024, 2)
        }
    } catch { }
}

while ($true) {
    if (([DateTime]::Now - $started).TotalMinutes -gt $MaxMinutes) { break }
    $p = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if ($null -eq $p) {
        if ($found) { break }   # target server exited
        Start-Sleep -Milliseconds 250
        continue
    }
    if (-not $found) {
        $found = $true
        [System.IO.File]::WriteAllText($OutCsv, $line0 + "`r`n", $utf8)
        $sw.Start()
    }
    $elapsed = $sw.Elapsed.TotalSeconds
    $dt = $elapsed - $lastElapsed   # interval since the last sample
    $lastElapsed = $elapsed
    $rate = Get-DiskRate
    if ($rate -ge 0) {
        $diskBytes += $rate * $dt
    }
    if ((([DateTime]::Now - $lastVram).TotalSeconds -ge $VramIntervalSec) -or ($vram0 -eq '')) {
        Get-Vram
        $lastVram = [DateTime]::Now
    }
    $o = Get-CimInstance Win32_OperatingSystem
    $row = '{0},{1},{2},{3},{4},{5},{6},{7}' -f `
        [DateTime]::Now.ToString("yyyy-MM-dd HH:mm:ss.fff"), `
        $p.Id, `
        [math]::Round($p.WorkingSet64 / 1GB, 3), `
        [math]::Round($o.FreePhysicalMemory / 1MB, 2), `
        ([math]::Round($rate / 1e6, 1)), `
        [math]::Round($diskBytes / 1e9, 3), `
        $vram0, `
        $vram1
    [System.IO.File]::AppendAllText($OutCsv, $row + "`r`n", $utf8)
    # no inline [int](expr) as a cmdlet argument: PS 5.1 misparses it
    if ($dt -lt $IntervalSec) {
        $sleepMs = [int](($IntervalSec - $dt) * 1000)
        Start-Sleep -Milliseconds $sleepMs
    }
}
if (-not $found) {
    "process pid $TargetPid was never found" | Out-File -Append -Encoding utf8 $OutCsv
}
