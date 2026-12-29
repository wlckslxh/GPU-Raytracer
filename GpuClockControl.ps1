function Invoke-CheckedNvidiaSmi {
    param([string[]]$Arguments)
    $output = & nvidia-smi @Arguments 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "nvidia-smi failed ($LASTEXITCODE): $($output -join [Environment]::NewLine)"
    }
    return $output
}

function Assert-GpuClockControlAvailable {
    if (-not (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
        throw 'nvidia-smi.exe was not found.'
    }
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'GPU clock locking requires an elevated PowerShell or VS Code session.'
    }
}

function Get-GpuClockState {
    param([int]$GpuIndex)
    return (Invoke-CheckedNvidiaSmi @(
        '-i', "$GpuIndex",
        '--query-gpu=index,name,pstate,clocks.current.graphics,clocks.current.memory,power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active',
        '--format=csv,noheader'
    ))
}

function Lock-GpuClocks {
    param(
        [int]$GpuIndex,
        [int]$GraphicsClockMHz,
        [int]$MemoryClockMHz
    )
    Assert-GpuClockControlAvailable
    $supported = Invoke-CheckedNvidiaSmi @(
        '-i', "$GpuIndex", '--query-supported-clocks=memory,graphics', '--format=csv,noheader,nounits'
    )
    $requestedPair = "$MemoryClockMHz, $GraphicsClockMHz"
    if (-not ($supported | Where-Object { $_.Trim() -eq $requestedPair })) {
        throw "GPU $GpuIndex does not report the requested clock pair: memory $MemoryClockMHz MHz, graphics $GraphicsClockMHz MHz."
    }

    Invoke-CheckedNvidiaSmi @('-i', "$GpuIndex", '-lmc', "$MemoryClockMHz,$MemoryClockMHz") | Out-Null
    try {
        Invoke-CheckedNvidiaSmi @('-i', "$GpuIndex", '-lgc', "$GraphicsClockMHz,$GraphicsClockMHz") | Out-Null
    } catch {
        try { Invoke-CheckedNvidiaSmi @('-i', "$GpuIndex", '-rmc') | Out-Null } catch { }
        throw
    }
}

function Unlock-GpuClocks {
    param([int]$GpuIndex)
    $errors = @()
    try { Invoke-CheckedNvidiaSmi @('-i', "$GpuIndex", '-rgc') | Out-Null } catch { $errors += $_.Exception.Message }
    try { Invoke-CheckedNvidiaSmi @('-i', "$GpuIndex", '-rmc') | Out-Null } catch { $errors += $_.Exception.Message }
    if ($errors.Count -gt 0) {
        Write-Warning "GPU clock reset errors: $($errors -join ' | ')"
    }
}
