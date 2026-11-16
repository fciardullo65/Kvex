# Sample the working set of one process (matched by name + path prefix) and the
# OS physical memory. Waits for the process to appear, locks onto the FIRST
# matching PID it sees, and stops when that PID exits (or after MaxMinutes).
# Writes CSV only. If a required param is missing it logs an error and exits:
# it NEVER blocks waiting for interactive input (so it can't hang the batch).
param(
    [string]$Name = '',
    [string]$PathPrefix = '',
    [string]$OutCsv = '',
    [double]$IntervalSec = 1.0,
    [double]$MaxMinutes = 30
)

$errLog = Join-Path $PSScriptRoot 'sampler_error.log'
if ($Name -eq '' -or $OutCsv -eq '') {
    "ERROR ram_sample: missing required params (Name='$Name' OutCsv='$OutCsv') - sampler not started" |
        Out-File -Append -Encoding utf8 $errLog
    return
}

$ms = [int]($IntervalSec * 1000)
$started = [DateTime]::Now
$found = $false
$lockPid = 0

# Return the process object to sample, or $null.
# Once a PID is locked, only that PID is considered (avoids catching a later run).
function Get-Target {
    $procs = @(Get-Process -Name $Name -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and ($script:PathPrefix -eq '' -or $_.Path.StartsWith($script:PathPrefix)) })
    if ($procs.Count -eq 0) { return $null }
    if ($script:lockPid -eq 0) {
        $script:lockPid = $procs[0].Id
    }
    $locked = $procs | Where-Object { $_.Id -eq $script:lockPid } | Select-Object -First 1
    if ($null -eq $locked) { return $null }
    return $locked
}

while ($true) {
    if (([DateTime]::Now - $started).TotalMinutes -gt $MaxMinutes) { break }
    $p = Get-Target
    if ($null -eq $p) {
        if ($found) { break }   # locked process exited
        Start-Sleep -Milliseconds $ms
        continue
    }
    $found = $true
    $o = Get-CimInstance Win32_OperatingSystem
    [PSCustomObject]@{
        time     = [DateTime]::Now.ToString("HH:mm:ss.fff")
        pid      = $p.Id
        wsGB     = [math]::Round($p.WorkingSet64 / 1GB, 3)
        osFreeGB = [math]::Round($o.FreePhysicalMemory / 1MB, 2)
    } | Export-Csv -Append -Path $OutCsv -NoTypeInformation
    Start-Sleep -Milliseconds $ms
}
if (-not $found) {
    "process '$Name' (prefix '$PathPrefix') was never found" | Out-File -Append -Encoding utf8 $OutCsv
}
