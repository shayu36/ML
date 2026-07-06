param(
    [string]$Root = "D:\ML_BIG_best3",
    [double]$PairwiseGate = 0.9916
)

Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class PowerState {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
'@
Add-Type -AssemblyName System.Windows.Forms

$continuousSystemRequired = [Convert]::ToUInt32("80000001", 16)
$continuous = [Convert]::ToUInt32("80000000", 16)
[PowerState]::SetThreadExecutionState($continuousSystemRequired) | Out-Null

function Test-RunComplete([string]$runName) {
    $log = Join-Path $Root "runs\$runName\train.log"
    return (Test-Path -LiteralPath $log) -and (Select-String -LiteralPath $log -SimpleMatch "DONE" -Quiet)
}

function Wait-ForRun([string]$runName) {
    while (-not (Test-RunComplete $runName)) {
        Start-Sleep -Seconds 120
    }
}

function Get-BestRedAcc([string]$runName) {
    $path = Join-Path $Root "runs\$runName\metrics.csv"
    if (-not (Test-Path -LiteralPath $path)) { return $null }
    $rows = @(Import-Csv -LiteralPath $path)
    if ($rows.Count -eq 0) { return $null }
    return [double](($rows | Measure-Object -Property best_red_acc -Maximum).Maximum)
}

function Invoke-WslBash([string]$command) {
    $process = Start-Process -FilePath "wsl.exe" -ArgumentList @("-e", "bash", "-lc", $command) -WindowStyle Hidden -Wait -PassThru
    return $process.ExitCode
}

function Invoke-Train([string]$scriptName) {
    $command = "source ~/miniconda3/etc/profile.d/conda.sh && conda activate mlbig && cd /mnt/d/ML_BIG_best3 && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash scripts/$scriptName"
    return Invoke-WslBash $command
}

function Invoke-Ensemble([string]$name, [string]$models) {
    $command = "source ~/miniconda3/etc/profile.d/conda.sh && conda activate mlbig && cd /mnt/d/ML_BIG_best3 && python infer_self.py --name $name --tta 3 --batch 64 --workers 8 --models '$models'"
    return Invoke-WslBash $command
}

function Get-EnsembleScore([string]$name) {
    $path = Join-Path $Root "runs\$name\val_red_acc.txt"
    if (-not (Test-Path -LiteralPath $path)) { return $null }
    $line = Get-Content -LiteralPath $path | Where-Object { $_ -like "val_red_acc=*" } | Select-Object -First 1
    if (-not $line) { return $null }
    return [double]($line.Split("=")[1])
}

try {
    # The clean high-resolution run has already been started by Codex.
    Wait-ForRun "v4_clean_144x512"
    $cleanScore = Get-BestRedAcc "v4_clean_144x512"
    $old3 = "runs/s3_v2/best_model.pt:128:448:v2,runs/s4_v3/best_model.pt:128:448:v3,runs/s6_v4/best_model.pt:128:448:v4"
    $candidates = @()

    Invoke-Ensemble "overnight_old3" $old3 | Out-Null
    $candidates += [pscustomobject]@{ Name = "overnight_old3"; Score = (Get-EnsembleScore "overnight_old3") }

    $cleanModels = "$old3,runs/v4_clean_144x512/best_model.pt:144:512:v4"
    Invoke-Ensemble "overnight_clean144" $cleanModels | Out-Null
    $candidates += [pscustomobject]@{ Name = "overnight_clean144"; Score = (Get-EnsembleScore "overnight_clean144") }

    if (($null -ne $cleanScore) -and ($cleanScore -ge $PairwiseGate)) {
        Invoke-Train "train_v4_144x512_pairwise.sh" | Out-Null
        if (Test-RunComplete "v4_pairwise_144x512") {
            $pairModels = "$old3,runs/v4_pairwise_144x512/best_model.pt:144:512:v4"
            Invoke-Ensemble "overnight_pair144" $pairModels | Out-Null
            $candidates += [pscustomobject]@{ Name = "overnight_pair144"; Score = (Get-EnsembleScore "overnight_pair144") }
        }
    }

    $valid = @($candidates | Where-Object { $null -ne $_.Score })
    $best = $valid | Sort-Object Score -Descending | Select-Object -First 1
    $summary = Join-Path $Root "runs\overnight_pipeline_summary.txt"
    $candidates | Format-Table -AutoSize | Out-String | Set-Content -LiteralPath $summary
    if ($best) {
        $source = Join-Path $Root "runs\$($best.Name)\submission.csv"
        $target = Join-Path $Root "results\overnight_best_submission.csv"
        Copy-Item -LiteralPath $source -Destination $target -Force
        Add-Content -LiteralPath $summary "Winner: $($best.Name) val_red_acc=$($best.Score.ToString('0.0000'))"
        $message = "Overnight pipeline complete. Winner: $($best.Name), validation Red Acc: $($best.Score.ToString('0.0000'))."
    } else {
        Add-Content -LiteralPath $summary "No completed ensemble score was found."
        $message = "Overnight pipeline ended without a valid ensemble score."
    }
    [System.Windows.Forms.MessageBox]::Show($message, "ML_BIG overnight pipeline", [System.Windows.Forms.MessageBoxButtons]::OK, [System.Windows.Forms.MessageBoxIcon]::Information) | Out-Null
}
finally {
    [PowerState]::SetThreadExecutionState($continuous) | Out-Null
}
