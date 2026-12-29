[CmdletBinding()]
param(
    [ValidateSet('Debug','Release')]
    [string]$Configuration = 'Release',
    [string]$MSBuildPath = '',
    [ValidateSet('crytek-sponza','bistro-exterior','bistro-interior','intel-sponza','san-miguel')]
    [string[]]$SceneNames = @('crytek-sponza','bistro-exterior','bistro-interior','intel-sponza','san-miguel'),
    [ValidateSet('DP','Wald')]
    [string[]]$CollapseModes = @('DP','Wald'),
    [double[]]$CounterLambdas = @(0.25,0.5,2.0,4.0),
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
    [string]$SampleCacheRoot = 'Results\five-scene-cached-counter-lambda-sweep-fixedclock\counter-cache',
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
$resultsRoot = Join-Path $root 'Results\five-scene-path-window-noncounter-lambda-fixedclock'
$lambdaOneCsv = Join-Path $root 'Results\five-scene-path-window-noncounter-position-fixedclock\noncounter_position_fps.csv'
$sampleCacheRootAbsolute = if ([IO.Path]::IsPathRooted($SampleCacheRoot)) { $SampleCacheRoot } else { Join-Path $root $SampleCacheRoot }
$summaryCsv = Join-Path $resultsRoot 'noncounter_lambda_fps.csv'
. (Join-Path $root 'GpuClockControl.ps1')

$sceneCatalog = @{
    'crytek-sponza'   = @{ Path='Data/models_0930/sponza_mod_etc1s/sponza_mod.json'; FpsStem='sponza_mod' }
    'bistro-exterior' = @{ Path='Data/models_0930/bistroexterior_mod_etc1s/bistroexterior_mod.json'; FpsStem='bistroexterior_mod' }
    'bistro-interior' = @{ Path='Data/models_0930/bistrointerior_etc1s/Bistrointerior.json'; FpsStem='Bistrointerior' }
    'intel-sponza'    = @{ Path='Data/models_0930/intelSponza_mod_etc1s/intelSponza_mod.json'; FpsStem='intelSponza_mod' }
    'san-miguel'      = @{ Path='Data/models_0930/sanMiguel_etc1s/sanMiguel.json'; FpsStem='sanMiguel' }
}

function Resolve-MSBuild([string]$Requested) {
    if ($Requested) {
        if (-not (Test-Path -LiteralPath $Requested -PathType Leaf)) { throw "MSBuild not found: $Requested" }
        return (Resolve-Path -LiteralPath $Requested).Path
    }
    $command = Get-Command msbuild.exe -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $found = & $vswhere -latest -products * -requires Microsoft.Component.MSBuild -find 'MSBuild\**\Bin\MSBuild.exe' | Select-Object -First 1
        if ($found) { return $found }
    }
    throw 'MSBuild could not be found. Pass -MSBuildPath.'
}

function Bool([bool]$Value) { if ($Value) { 'true' } else { 'false' } }
function Invariant([double]$Value) { $Value.ToString('0.########', [Globalization.CultureInfo]::InvariantCulture) }

$cases = [Collections.Generic.List[object]]::new()
foreach ($q in ($CameraViewCounts | Sort-Object -Unique)) {
    $cases.Add([pscustomobject]@{ Id="path-window-frame-q$q"; Source='camera'; Q=$q; SingleRay=$false; Cache="camera-q$q.bvhcounter" })
}
foreach ($q in ($SingleRayCounts | Sort-Object -Unique)) {
    $cases.Add([pscustomobject]@{ Id="path-window-ray-q$q"; Source='single-ray'; Q=$q; SingleRay=$true; Cache="single-ray-q$q.bvhcounter" })
}

$fpsRuns = $SceneNames.Count * $CollapseModes.Count * $cases.Count * $CounterLambdas.Count
$totalRuns = $fpsRuns
if ($CounterLambdas.Count -eq 0 -or @($CounterLambdas | Where-Object { $_ -le 0 -or $_ -eq 1 }).Count -gt 0) {
    throw 'Pass positive lambda values other than 1; lambda 1 is reused from the existing non-counter-position CSV.'
}
if (-not (Test-Path -LiteralPath $lambdaOneCsv -PathType Leaf)) { throw "Lambda 1 result CSV not found: $lambdaOneCsv" }
$lambdaOneRows = @(Import-Csv -LiteralPath $lambdaOneCsv | Where-Object { $_.counter_source -in @('camera','single-ray') })
foreach ($case in $cases) {
    foreach ($mode in $CollapseModes) {
        $methodTag = if ($mode -eq 'Wald') { 'wald' } else { 'ylitie' }
        foreach ($sceneName in $SceneNames) {
            if (@($lambdaOneRows | Where-Object { $_.scene -eq $sceneName -and $_.method -eq $methodTag -and $_.case_id -eq $case.Id }).Count -ne 1) {
                throw "Missing or duplicate lambda 1 reference: $sceneName/$methodTag/$($case.Id)"
            }
        }
    }
}
Write-Host "Non-counter lambda sweep: $fpsRuns new FPS runs; lambda 1 is reused from $lambdaOneCsv."
Write-Host "Counter source remains camera_keyframes. FPS source is counter_camera_views with $FpsViewCount independent path-window rotations."
Write-Host "Cases per method/scene: camera Q $($CameraViewCounts -join '/'), single-ray Q $($SingleRayCounts -join '/'); new lambda $($CounterLambdas -join '/')."
Write-Host "Existing quaternion counter caches are reused; no counters are collected."
Write-Host "Common: SBVH -> BVH8, additive cost, RR on, bounce $CounterBounces/$MeasurementBounces, spp 1, warmup/frames $WarmupFrames/$FpsFrames, fixed GPU clocks."

foreach ($sceneName in $SceneNames) {
    $scenePath = Join-Path $root $sceneCatalog[$sceneName].Path
    if (-not (Test-Path -LiteralPath $scenePath -PathType Leaf)) { throw "Scene not found: $scenePath" }
    $manifest = Get-Content -Raw -LiteralPath $scenePath | ConvertFrom-Json
    if (@($manifest.camera_keyframes).Count -lt 2) { throw "$sceneName requires at least two camera_keyframes." }
    if (@($manifest.counter_camera_views).Count -lt 2) { throw "$sceneName requires at least two counter_camera_views." }
    foreach ($case in $cases) {
        $cache = Join-Path (Join-Path $sampleCacheRootAbsolute $sceneName) $case.Cache
        if (-not (Test-Path -LiteralPath $cache -PathType Leaf)) { throw "Counter cache not found: $cache" }
    }
}
if ($DryRun) { return }

if (Get-Process -Name 'Pathtracer','nsys' -ErrorAction SilentlyContinue) { throw 'Pathtracer or Nsight is already running.' }
$msbuild = Resolve-MSBuild $MSBuildPath
& $msbuild $solution '/t:Build' "/p:Configuration=$Configuration" '/p:Platform=x64' '/m'
if ($LASTEXITCODE -ne 0) { throw 'Build failed; sweep was not started.' }

New-Item -ItemType Directory -Path $resultsRoot -Force | Out-Null
$clockLog = Join-Path $resultsRoot 'gpu-clock-state.log'
$failures = [Collections.Generic.List[string]]::new()
$runIndex = 0
$clockLocked = $false

function Common-Arguments([string]$SceneName) {
    return @(
        '--scene',$sceneCatalog[$SceneName].Path,'--bvh','sbvh','--bvh2-to-bvh8-experiment','true',
        '--gu-rdtc','false','--counter-use-dedicated-views','false','--fps-use-dedicated-views','true',
        '--counter-cost-mode','additive','--legacy-counter-primitive-cost','false',
        '--counter-collapse-max-depth','-1','--separate-primary-shadow-counters','false',
        '--counter-vertex-rays','false','--vertex-counter-shadow-nee','true','--closest-hit-path-counter','false',
        '--counter-bounces',"$CounterBounces",'--counter-disable-russian-roulette','false',
        '--measurement-bounces',"$MeasurementBounces",'--rays-per-pixel','1','--counter-frames',"$CounterPositions",
        '--counter-quaternion-distribution','path-window','--counter-quaternion-roll-mode','world-up',
        '--counter-camera-valid-yaw',(Invariant $CameraYaw),'--counter-camera-valid-pitch',(Invariant $CameraPitch),
        '--counter-single-ray-valid-yaw',(Invariant $SingleRayYaw),'--counter-single-ray-valid-pitch',(Invariant $SingleRayPitch),
        '--fps-uniform-quaternions',"$FpsViewCount",'--fps-quaternion-distribution','path-window',
        '--fps-quaternion-roll-mode','world-up','--fps-camera-valid-yaw',(Invariant $CameraYaw),
        '--fps-camera-valid-pitch',(Invariant $CameraPitch),'--fps-warmup-frames',"$WarmupFrames",'--fps-frames',"$FpsFrames",
        '--exit-after-experiment','true'
    )
}

function Invoke-Run([string[]]$Arguments, [string]$Stdout, [string]$Stderr, [string]$Label) {
    $script:runIndex++
    Write-Host "[$script:runIndex/$totalRuns] $Label"
    $started = Get-Date
    $process = Start-Process -FilePath $exe -ArgumentList $Arguments -WorkingDirectory $root `
        -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -WindowStyle Hidden -Wait -PassThru
    $elapsed = ((Get-Date) - $started).TotalSeconds
    if ($process.ExitCode -ne 0) {
        $message = "$Label failed with exit code $($process.ExitCode). See $Stderr"
        $script:failures.Add($message)
        if (-not $ContinueOnError) { throw $message }
        Write-Warning $message
        return $null
    }
    return $elapsed
}

try {
    "Before lock: $(Get-GpuClockState -GpuIndex $GpuIndex)" | Add-Content -LiteralPath $clockLog
    Lock-GpuClocks -GpuIndex $GpuIndex -GraphicsClockMHz $GpuGraphicsClockMHz -MemoryClockMHz $GpuMemoryClockMHz
    $clockLocked = $true
    "After lock: $(Get-GpuClockState -GpuIndex $GpuIndex)" | Add-Content -LiteralPath $clockLog

    foreach ($case in $cases) {
        foreach ($mode in $CollapseModes) {
            $methodTag = if ($mode -eq 'Wald') { 'wald' } else { 'ylitie' }
            foreach ($lambda in $CounterLambdas) {
                $lambdaTag = Invariant $lambda
                foreach ($sceneName in $SceneNames) {
                $caseTag = "$($case.Id)_$methodTag`_lambda-$lambdaTag"
                $caseDir = Join-Path $resultsRoot (Join-Path $caseTag $sceneName)
                $resultCsv = Join-Path $caseDir 'run.result.csv'
                $stdout = Join-Path $caseDir 'run.stdout.log'
                $stderr = Join-Path $caseDir 'run.stderr.log'
                New-Item -ItemType Directory -Path $caseDir -Force | Out-Null
                if ($Resume -and (Test-Path -LiteralPath $resultCsv -PathType Leaf) -and (Import-Csv -LiteralPath $resultCsv | Select-Object -First 1).fps) {
                    $runIndex++
                    Write-Host "[$runIndex/$totalRuns] [fps][$sceneName][$caseTag] already complete; skipping"
                    continue
                }

                $args = Common-Arguments $sceneName
                $args += @('--wald-collapse',(Bool ($mode -eq 'Wald')),'--experiment-fps','true',
                    '--experiment-tag',"ncpos_$caseTag",'--counter-quaternions-per-position',"$($case.Q)",
                    '--counter-quaternion-single-ray',(Bool $case.SingleRay),'--counter-cost-lambda',$lambdaTag)
                $cachePath = Join-Path (Join-Path $sampleCacheRootAbsolute $sceneName) $case.Cache
                if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) { throw "Counter cache missing: $cachePath" }
                $args += @('--counter-collection','false','--counter-collapse','true','--counter-cache-load',$cachePath)

                $elapsed = Invoke-Run $args $stdout $stderr "[fps][$sceneName][$caseTag]"
                if ($null -eq $elapsed) { continue }
                $text = Get-Content -Raw -LiteralPath $stdout
                if ($text -notmatch 'Experiment FPS:\s*([0-9]+(?:\.[0-9]+)?)') { throw "FPS missing: $stdout" }
                $fps = [double]$Matches[1]
                $expectedPreparedRotations = $FpsViewCount * $FpsFrames
                if ($text -notmatch "Prepared\s+$expectedPreparedRotations\s+independent path-conditioned FPS rotations") {
                    throw "Dedicated-view quaternion FPS preparation was not confirmed: $stdout"
                }
                $rotations = @([regex]::Matches($text,'Experiment FPS rotation B(\d+):\s*([0-9]+(?:\.[0-9]+)?)') |
                    ForEach-Object { [double]$_.Groups[2].Value })
                if ($rotations.Count -ne $FpsViewCount) { throw "Expected $FpsViewCount FPS rotations in $stdout, got $($rotations.Count)." }
                $row = [ordered]@{
                    scene=$sceneName; method=$methodTag; case_id=$case.Id; counter_source=$case.Source; q=$case.Q; lambda=$lambdaTag
                    counter_position_source='camera_keyframes'
                    fps_position_source='counter_camera_views'; counter_cache=$cachePath
                    counter_positions=$CounterPositions
                    fps_test_quaternions=$FpsViewCount; measured_frames=($FpsViewCount * $FpsFrames)
                    fps=$fps; elapsed_seconds=$elapsed
                }
                for ($i = 0; $i -lt $FpsViewCount; $i++) { $row["fps_rotation_$i"] = $rotations[$i] }
                [pscustomobject]$row | Export-Csv -LiteralPath $resultCsv -NoTypeInformation -Encoding utf8
                }
            }
        }
    }
} finally {
    if ($clockLocked) {
        Unlock-GpuClocks -GpuIndex $GpuIndex
        "After reset: $(Get-GpuClockState -GpuIndex $GpuIndex)" | Add-Content -LiteralPath $clockLog
    }
}

$completed = @(Get-ChildItem -LiteralPath $resultsRoot -Recurse -File -Filter 'run.result.csv' | ForEach-Object {
    Import-Csv -LiteralPath $_.FullName
})
$reference = @($lambdaOneRows | Where-Object {
    $_.scene -in $SceneNames -and (($_.method -eq 'wald' -and 'Wald' -in $CollapseModes) -or ($_.method -eq 'ylitie' -and 'DP' -in $CollapseModes)) -and $_.case_id -in @($cases | ForEach-Object { $_.Id })
} | ForEach-Object {
    $_ | Add-Member -NotePropertyName lambda -NotePropertyValue '1' -Force -PassThru
})
$allRows = @($reference) + @($completed)
if ($allRows.Count -gt 0) {
    $allRows | Sort-Object scene,method,case_id,{[double]$_.lambda} | Export-Csv -LiteralPath $summaryCsv -NoTypeInformation -Encoding utf8
}
if ($failures.Count -gt 0) { throw "Sweep completed with $($failures.Count) failure(s). Partial summary: $summaryCsv" }
if ($completed.Count -ne $fpsRuns) { throw "Coverage mismatch: expected $fpsRuns result rows, found $($completed.Count)." }
if ($allRows.Count -ne ($fpsRuns + $reference.Count)) { throw "Combined coverage mismatch: $($allRows.Count) rows." }
Write-Host "Complete. Summary: $summaryCsv"
