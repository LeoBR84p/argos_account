param(
    [string]$LogPath = "c:\projetos\contabil\log\pipeline_log.jsonl",
    [int]$PollSeconds = 300,
    [double]$MinEpochHours = 5.0,
    [double]$MaxEpochHours = 9.0
)

function Parse-JsonLine {
    param([string]$Line)
    try {
        return $Line | ConvertFrom-Json
    }
    catch {
        return $null
    }
}

function Get-LatestTcnRun {
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        return $null
    }

    $lines = Get-Content $Path -ErrorAction SilentlyContinue
    $events = @()
    foreach ($line in $lines) {
        if ($line -notmatch '"arquivo"\s*:\s*"_tcnautoencoder.py"') {
            continue
        }
        $obj = Parse-JsonLine -Line $line
        if ($null -eq $obj) {
            continue
        }
        $events += $obj
    }

    if ($events.Count -eq 0) {
        return $null
    }

    # Identifica o ultimo run pelo evento mais recente de 1/13
    $step1 = $events | Where-Object { $_.etapa -like '1/13 -*' } | Select-Object -Last 1
    if ($null -eq $step1) {
        return $null
    }

    $runStart = [datetime]$step1.inicio
    $runEvents = $events | Where-Object {
        try {
            ([datetime]$_.timestamp) -ge $runStart
        }
        catch {
            $false
        }
    }

    return [pscustomobject]@{
        RunStart = $runStart
        Events = $runEvents
    }
}

function Get-TrainStart {
    param($RunEvents)

    $step7 = $RunEvents | Where-Object { $_.etapa -like '7/13 -*' } | Select-Object -Last 1
    if ($null -eq $step7) {
        return $null
    }

    try {
        return [datetime]$step7.fim
    }
    catch {
        return $null
    }
}

function Get-FirstEpochEvent {
    param($RunEvents)

    return $RunEvents | Where-Object { $_.etapa -like '8/13 -*epoch 1/*' } | Select-Object -First 1
}

function Get-WindowCounts {
    param($RunEvents)

    $step6 = $RunEvents | Where-Object { $_.etapa -like '6/13 -*' } | Select-Object -Last 1
    if ($null -eq $step6) {
        return $null
    }

    $res = [string]$step6.resultado
    $m = [regex]::Match($res, 'train_windows=(\d+);\s*test_windows=(\d+);\s*score_windows=(\d+)')
    if (-not $m.Success) {
        return $null
    }

    return [pscustomobject]@{
        TrainWindows = [int64]$m.Groups[1].Value
        TestWindows = [int64]$m.Groups[2].Value
        ScoreWindows = [int64]$m.Groups[3].Value
    }
}

function Format-Duration {
    param([timespan]$Span)
    if ($Span.TotalSeconds -lt 0) {
        return "0s"
    }
    return "{0:00}h {1:00}m {2:00}s" -f [int]$Span.TotalHours, $Span.Minutes, $Span.Seconds
}

Write-Host "Monitorando tcnautoencoder sem interromper execucao..."
Write-Host "Log: $LogPath"
Write-Host "Intervalo: ${PollSeconds}s"
Write-Host "Faixa de estimativa da 1a epoch: ${MinEpochHours}h a ${MaxEpochHours}h"
Write-Host ""

while ($true) {
    $run = Get-LatestTcnRun -Path $LogPath
    $now = Get-Date

    if ($null -eq $run) {
        Write-Host "[$($now.ToString('yyyy-MM-dd HH:mm:ss'))] Nenhum run de _tcnautoencoder.py encontrado no log."
        Start-Sleep -Seconds $PollSeconds
        continue
    }

    $trainStart = Get-TrainStart -RunEvents $run.Events
    $epoch1 = Get-FirstEpochEvent -RunEvents $run.Events
    $windows = Get-WindowCounts -RunEvents $run.Events

    if ($null -eq $trainStart) {
        Write-Host "[$($now.ToString('yyyy-MM-dd HH:mm:ss'))] Run iniciado, aguardando etapa 7/13 (inicio do treino)."
        Start-Sleep -Seconds $PollSeconds
        continue
    }

    $elapsed = $now - $trainStart

    if ($null -ne $epoch1) {
        $epochEnd = [datetime]$epoch1.fim
        $epochStart = [datetime]$epoch1.inicio
        $epochDuration = $epochEnd - $epochStart

        Write-Host "[$($now.ToString('yyyy-MM-dd HH:mm:ss'))] Epoch 1 concluida."
        Write-Host "Duracao real epoch 1: $(Format-Duration -Span $epochDuration)"
        if ($null -ne $windows) {
            $batchSize = 1024
            $trainBatches = [math]::Ceiling($windows.TrainWindows / $batchSize)
            $valBatches = [math]::Ceiling($windows.TestWindows / $batchSize)
            Write-Host "Batches por epoch (aprox.): treino=$trainBatches, validacao=$valBatches"
        }
        break
    }

    $minEpochSpan = [timespan]::FromHours($MinEpochHours)
    $maxEpochSpan = [timespan]::FromHours($MaxEpochHours)
    $remainMin = $minEpochSpan - $elapsed
    $remainMax = $maxEpochSpan - $elapsed

    if ($remainMin.TotalSeconds -lt 0) {
        $remainMin = [timespan]::Zero
    }
    if ($remainMax.TotalSeconds -lt 0) {
        $remainMax = [timespan]::Zero
    }

    Write-Host "[$($now.ToString('yyyy-MM-dd HH:mm:ss'))] Epoch 1 em andamento."
    Write-Host "Tempo decorrido na epoch 1: $(Format-Duration -Span $elapsed)"
    Write-Host "Tempo restante estimado (faixa): $(Format-Duration -Span $remainMin) ate $(Format-Duration -Span $remainMax)"

    if ($null -ne $windows) {
        $batchSize = 1024
        $trainBatches = [math]::Ceiling($windows.TrainWindows / $batchSize)
        $valBatches = [math]::Ceiling($windows.TestWindows / $batchSize)
        Write-Host "Batches por epoch (aprox.): treino=$trainBatches, validacao=$valBatches"
    }

    Write-Host ""
    Start-Sleep -Seconds $PollSeconds
}
