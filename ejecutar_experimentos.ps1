param([switch]$Simular, [switch]$SoloTemporalAWS)
$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
$scripts = Join-Path $root 'Scripts Python'
if (-not (Test-Path -LiteralPath $scripts -PathType Container)) { throw 'Coloca este fichero en la raiz del TFM.' }
$python = Get-Command py -ErrorAction SilentlyContinue
if (-not $python) { $python = Get-Command python -ErrorAction Stop }
$seeds = 42,43,44,45,46
$plan = [System.Collections.Generic.List[object]]::new()
function Add-Run([string]$Module, [string[]]$Arguments) {
    $plan.Add([pscustomobject]@{ Module=$Module; Arguments=$Arguments })
}
if (-not $SoloTemporalAWS) {
    foreach ($s in $seeds) { foreach ($aws in @($false,$true)) {
        $a = @('--semilla',"$s"); if ($aws) { $a += '--aws' }
        Add-Run '05_modelo_plano.py' $a
        foreach ($level in 0,1,2) { Add-Run '06_modelo_jerarquico.py' ($a + @('--nivel',"$level")) }
    }}
    foreach ($s in $seeds) { foreach ($p in 10,30,50,70,90) { foreach ($r in 100,300,500,1000) { foreach ($aws in @($false,$true)) {
        $a = @('--semilla',"$s",'--porcentaje-inicial',"$p",'--radio-km',"$r"); if ($aws) { $a += '--aws' }
        Add-Run '07_experimentos_landmarks.py' $a
    }}}}
}
foreach ($module in @('08_experimento_temporal.py','08_experimento_temporal_AWS.py')) {
    if ($SoloTemporalAWS -and $module -eq '08_experimento_temporal.py') { continue }
    $coverages = if ($module -like '*AWS*') {25,50,75,100} else {0,25,50,75}
    foreach ($s in $seeds) { foreach ($c in $coverages) { foreach ($matched in @($false,$true)) {
        $a = @('--familia','ambas','--seed',"$s",'--train-ratio','0.8','--min-rtt','1','--min-cobertura',"$c",'--bootstrap','2000')
        if ($matched) { $a += '--cobertura-emparejada' }
        Add-Run $module $a
    }}}
}
if (-not $SoloTemporalAWS) {
    foreach ($s in $seeds) { foreach ($m in 5,10,20,30) { Add-Run '09_ensembles.py' @('--semilla',"$s",'--modelos',"$m",'--arboles','500','--rechazos-aleatorios','1000') }}
    foreach ($s in $seeds) { Add-Run '10_experimentos_ood.py' @('--semilla',"$s",'--proporcion-entrenamiento','0.8') }
}
Write-Host "Comandos programados: $($plan.Count)"
if ($Simular) { foreach ($job in $plan) { Write-Host "$($job.Module) $($job.Arguments -join ' ')" }; return }
$logDir = Join-Path $root ('Resultados\logs_experimentos\' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $logDir -Force -ErrorAction Stop | Out-Null
$summary = Join-Path $logDir 'resumen.csv'
$i=0; $failed=0
$env:PYTHONUNBUFFERED='1'
Push-Location -LiteralPath $root
try {
    foreach ($job in $plan) {
        $i++; $start=Get-Date; $code=-1
        $file=Join-Path $scripts $job.Module
        $log=Join-Path $logDir ('{0:D3}_{1}.log' -f $i, [IO.Path]::GetFileNameWithoutExtension($job.Module))
        $command="$($job.Module) $($job.Arguments -join ' ')"
        Write-Host "[$i/$($plan.Count)] $command"
        try {
            if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "No existe $file" }
            $arguments=$job.Arguments
            & $python.Source -u $file @arguments 2>&1 | Tee-Object -FilePath $log
            $code=$LASTEXITCODE
        } catch { $_ | Out-String | Add-Content -LiteralPath $log; Write-Warning $_.Exception.Message }
        if ($code -ne 0) { $failed++; Write-Warning "Codigo de salida: $code. Continuando." }
        [pscustomobject]@{numero=$i; modulo=$job.Module; argumentos=($job.Arguments -join ' '); inicio=$start.ToString('o'); fin=(Get-Date).ToString('o'); codigo_salida=$code; log=$log} | Export-Csv -LiteralPath $summary -Append -NoTypeInformation -Encoding UTF8
    }
} finally { Pop-Location }
Write-Host "Finalizado: $i comandos; $failed con codigo de salida distinto de cero. Registro: $summary"
if ($failed -gt 0) { exit 1 }
