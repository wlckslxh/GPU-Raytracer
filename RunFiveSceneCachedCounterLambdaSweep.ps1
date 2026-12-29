[CmdletBinding()]
param(
    [ValidateSet('Debug','Release')]
    [string]$Configuration = 'Release',
    [string]$MSBuildPath = '',
    [ValidateSet('crytek-sponza','bistro-exterior','bistro-interior','intel-sponza','san-miguel')]
    [string[]]$SceneNames = @('crytek-sponza','bistro-exterior','bistro-interior','intel-sponza','san-miguel'),
    [ValidateSet('DP','Wald')]
    [string[]]$CollapseModes = @('DP','Wald'),
    [double[]]$CounterLambdas = @(0.25,0.5,1.0,2.0,4.0),
    [int[]]$CameraViewCounts = @(4,8,16,20,24),
    [int[]]$SingleRayCounts = @(64,256,1024,2048,4096,8192),
    [ValidateRange(1,64)] [int]$FpsViewCount = 16,
    [ValidateRange(1,2147483647)] [int]$CounterPositions = 200,
    [ValidateRange(1,127)] [int]$CounterBounces = 10,
    [ValidateRange(1,127)] [int]$MeasurementBounces = 10,
    [ValidateRange(0,2147483647)] [int]$WarmupFrames = 1,
    [ValidateRange(1,2147483647)] [int]$FpsFrames = 200,
    [ValidateRange(0.1,180.0)] [double]$CameraYaw = 30,
    [ValidateRange(0.1,90.0)] [double]$CameraPitch = 20,
    [ValidateRange(0.1,180.0)] [double]$SingleRayYaw = 75,
    [ValidateRange(0.1,90.0)] [double]$SingleRayPitch = 50,
    [ValidateRange(0,31)] [int]$GpuIndex = 0,
    [ValidateRange(1,10000)] [int]$GpuGraphicsClockMHz = 1905,
    [ValidateRange(1,20000)] [int]$GpuMemoryClockMHz = 9251,
    [switch]$Resume,
    [switch]$DryRun,
    [switch]$ContinueOnError
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$solution = Join-Path $root 'Pathtracer.sln'
$exe = Join-Path $root "x64\$Configuration\Pathtracer.exe"
$resultsRoot = Join-Path $root 'Results\five-scene-cached-counter-lambda-sweep-fixedclock'
$cacheRoot = Join-Path $resultsRoot 'counter-cache'
. (Join-Path $root 'GpuClockControl.ps1')

$sceneCatalog = @{
    'crytek-sponza'   = 'Data/models_0930/sponza_mod_etc1s/sponza_mod.json'
    'bistro-exterior' = 'Data/models_0930/bistroexterior_mod_etc1s/bistroexterior_mod.json'
    'bistro-interior' = 'Data/models_0930/bistrointerior_etc1s/Bistrointerior.json'
    'intel-sponza'    = 'Data/models_0930/intelSponza_mod_etc1s/intelSponza_mod.json'
    'san-miguel'      = 'Data/models_0930/sanMiguel_etc1s/sanMiguel.json'
}

function Resolve-MSBuild([string]$Requested) {
    if ($Requested) { return (Resolve-Path -LiteralPath $Requested).Path }
    $command = Get-Command msbuild.exe -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $found = & $vswhere -latest -products * -requires Microsoft.Component.MSBuild -find 'MSBuild\**\Bin\MSBuild.exe' | Select-Object -First 1
        if ($found) { return $found }
    }
    throw 'MSBuild could not be found. Pass -MSBuildPath.'
}

function Invariant([double]$Value) {
    return $Value.ToString('0.########', [Globalization.CultureInfo]::InvariantCulture)
}

$samplingCases = @()
foreach ($q in $CameraViewCounts) {
    $samplingCases += [pscustomobject]@{ Kind='camera'; Q=$q; SingleRay=$false; Yaw=$CameraYaw; Pitch=$CameraPitch }
}
foreach ($q in $SingleRayCounts) {
    $samplingCases += [pscustomobject]@{ Kind='single-ray'; Q=$q; SingleRay=$true; Yaw=$SingleRayYaw; Pitch=$SingleRayPitch }
}

foreach ($lambda in $CounterLambdas) {
    if ([double]::IsNaN($lambda) -or [double]::IsInfinity($lambda) -or $lambda -lt 0) {
        throw "Counter lambda must be finite and nonnegative: $lambda"
    }
}

$cacheRuns = $SceneNames.Count * $samplingCases.Count
$fpsRuns = $cacheRuns * $CollapseModes.Count * $CounterLambdas.Count
Write-Host "Cached counter lambda sweep: $cacheRuns collection caches + $fpsRuns cache-backed FPS runs."
Write-Host "Each scene/Q counter is collected once, then shared by $($CollapseModes.Count * $CounterLambdas.Count) DP/Wald-lambda cases."
Write-Host "Camera Q: $($CameraViewCounts -join ', '); single-ray Q: $($SingleRayCounts -join ', '); lambda: $($CounterLambdas -join ', ')."
Write-Host "SBVH -> BVH8, path-window/world-up, SPP1, RR on, bounce $CounterBounces/$MeasurementBounces, FPS rotations $FpsViewCount."
if ($DryRun) { return }

foreach ($sceneName in $SceneNames) {
    $scenePath = Join-Path $root $sceneCatalog[$sceneName]
    if (-not (Test-Path -LiteralPath $scenePath -PathType Leaf)) { throw "Scene not found: $scenePath" }
}
if (Get-Process -Name Pathtracer -ErrorAction SilentlyContinue) { throw 'Pathtracer is already running.' }

$msbuild = Resolve-MSBuild $MSBuildPath
& $msbuild $solution '/t:Build' "/p:Configuration=$Configuration" '/p:Platform=x64' '/m'
if ($LASTEXITCODE -ne 0) { throw 'Release build failed.' }

New-Item -ItemType Directory -Path $resultsRoot,$cacheRoot -Force | Out-Null
$clockLog = Join-Path $resultsRoot 'gpu-clock-state.log'
$failures = [System.Collections.Generic.List[string]]::new()
$summary = [System.Collections.Generic.List[object]]::new()
$runIndex = 0
$totalRuns = $cacheRuns + $fpsRuns

function New-CommonArguments($sceneName, $sample, [bool]$measureFps) {
    return @(
        '--scene', $sceneCatalog[$sceneName], '--bvh', 'sbvh',
        '--bvh2-to-bvh8-experiment', 'true', '--counter-collapse', 'true', '--gu-rdtc', 'false',
        '--counter-use-dedicated-views', 'false', '--fps-use-dedicated-views', 'false',
        '--counter-cost-mode', 'additive', '--legacy-counter-primitive-cost', 'false',
        '--counter-collapse-max-depth', '-1', '--closest-hit-path-counter', 'false',
        '--counter-vertex-rays', 'false', '--separate-primary-shadow-counters', 'false',
        '--counter-bounces', "$CounterBounces", '--counter-disable-russian-roulette', 'false',
        '--measurement-bounces', "$MeasurementBounces", '--rays-per-pixel', '1',
        '--counter-frames', "$CounterPositions",
        '--counter-quaternions-per-position', "$($sample.Q)",
        '--counter-quaternion-distribution', 'path-window',
        '--counter-quaternion-roll-mode', 'world-up',
        '--counter-camera-valid-yaw', (Invariant $CameraYaw), '--counter-camera-valid-pitch', (Invariant $CameraPitch),
        '--counter-single-ray-valid-yaw', (Invariant $SingleRayYaw), '--counter-single-ray-valid-pitch', (Invariant $SingleRayPitch),
        '--counter-quaternion-single-ray', $(if ($sample.SingleRay) { 'true' } else { 'false' }),
        '--fps-uniform-quaternions', "$FpsViewCount", '--fps-quaternion-distribution', 'path-window',
        '--fps-quaternion-roll-mode', 'world-up', '--fps-camera-valid-yaw', (Invariant $CameraYaw),
        '--fps-camera-valid-pitch', (Invariant $CameraPitch),
        '--fps-warmup-frames', "$WarmupFrames", '--fps-frames', "$FpsFrames",
        '--experiment-fps', $(if ($measureFps) { 'true' } else { 'false' }), '--exit-after-experiment', 'true'
    )
}

function Invoke-Pathtracer($arguments, [string]$stdout, [string]$stderr, [string]$label) {
    $script:runIndex++
    Write-Host "[$script:runIndex/$totalRuns] $label"
    $process = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $root `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -WindowStyle Hidden -Wait -PassThru
    if ($process.ExitCode -ne 0) {
        $message = "$label failed with exit code $($process.ExitCode). See $stderr"
        $script:failures.Add($message)
        if (-not $ContinueOnError) { throw $message }
        Write-Warning $message
        return $false
    }
    return $true
}

$locked = $false
try {
    "Before lock: $(Get-GpuClockState -GpuIndex $GpuIndex)" | Add-Content -LiteralPath $clockLog
    Lock-GpuClocks -GpuIndex $GpuIndex -GraphicsClockMHz $GpuGraphicsClockMHz -MemoryClockMHz $GpuMemoryClockMHz
    $locked = $true
    "After lock: $(Get-GpuClockState -GpuIndex $GpuIndex)" | Add-Content -LiteralPath $clockLog

    foreach ($sceneName in $SceneNames) {
        $sceneCacheDir = Join-Path $cacheRoot $sceneName
        New-Item -ItemType Directory -Path $sceneCacheDir -Force | Out-Null
        foreach ($sample in $samplingCases) {
            $sampleTag = "$($sample.Kind)-q$($sample.Q)"
            $cacheFile = Join-Path $sceneCacheDir "$sampleTag.bvhcounter"
            $cacheLog = Join-Path $sceneCacheDir "$sampleTag.stdout.log"
            $cacheErr = Join-Path $sceneCacheDir "$sampleTag.stderr.log"
            if (-not ($Resume -and (Test-Path -LiteralPath $cacheFile -PathType Leaf))) {
                $args = New-CommonArguments $sceneName $sample $false
                $args += @('--counter-collection','true','--counter-cache-save',$cacheFile,
                    '--wald-collapse','false','--counter-cost-lambda','1','--experiment-tag',"cache_$sampleTag")
                if (-not (Invoke-Pathtracer $args $cacheLog $cacheErr "[cache][$sceneName][$sampleTag]")) { continue }
                if (-not (Test-Path -LiteralPath $cacheFile -PathType Leaf)) { throw "Cache was not created: $cacheFile" }
            } else {
                $runIndex++
                Write-Host "[$runIndex/$totalRuns] [cache][$sceneName][$sampleTag] already complete; skipping"
            }

            foreach ($mode in $CollapseModes) {
                foreach ($lambda in $CounterLambdas) {
                    $lambdaArg = Invariant $lambda
                    $lambdaTag = $lambdaArg.Replace('.','p')
                    $modeTag = if ($mode -eq 'Wald') { 'wald' } else { 'ylitie' }
                    $caseTag = "$sampleTag`_$modeTag`_lambda-$lambdaTag"
                    $caseDir = Join-Path $resultsRoot $caseTag
                    New-Item -ItemType Directory -Path $caseDir -Force | Out-Null
                    $stdout = Join-Path $caseDir "$sceneName.stdout.log"
                    $stderr = Join-Path $caseDir "$sceneName.stderr.log"
                    if ($Resume -and (Test-Path -LiteralPath $stdout) -and (Select-String -LiteralPath $stdout -SimpleMatch 'Experiment FPS:' -Quiet)) {
                        $runIndex++
                        Write-Host "[$runIndex/$totalRuns] [fps][$sceneName][$caseTag] already complete; skipping"
                    } else {
                        $args = New-CommonArguments $sceneName $sample $true
                        $args += @('--counter-collection','false','--counter-cache-load',$cacheFile,
                            '--wald-collapse',$(if ($mode -eq 'Wald') { 'true' } else { 'false' }),
                            '--counter-cost-lambda',$lambdaArg,'--experiment-tag',"cached_lambda_$caseTag")
                        if (-not (Invoke-Pathtracer $args $stdout $stderr "[fps][$sceneName][$caseTag]")) { continue }
                    }
                    $text = Get-Content -Raw -LiteralPath $stdout
                    $match = [regex]::Match($text, 'Experiment FPS:\s*([0-9]+(?:\.[0-9]+)?)')
                    if ($match.Success) {
                        $summary.Add([pscustomobject]@{
                            Scene=$sceneName; CounterMode=$sample.Kind; Q=$sample.Q; Collapse=$mode
                            Lambda=$lambdaArg; FPS=[double]::Parse($match.Groups[1].Value,[Globalization.CultureInfo]::InvariantCulture)
                            Cache=$cacheFile
                        })
                    }
                }
            }
        }
    }
} finally {
    if ($locked) {
        Unlock-GpuClocks -GpuIndex $GpuIndex
        "After reset: $(Get-GpuClockState -GpuIndex $GpuIndex)" | Add-Content -LiteralPath $clockLog
    }
    if ($summary.Count -gt 0) { $summary | Export-Csv -NoTypeInformation -Encoding utf8 -LiteralPath (Join-Path $resultsRoot 'summary.csv') }
}

if ($failures.Count -gt 0) { throw "Sweep completed with $($failures.Count) failure(s)." }
Write-Host "Complete. Summary: $(Join-Path $resultsRoot 'summary.csv')"
