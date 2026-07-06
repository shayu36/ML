param(
    [Parameter(Mandatory = $true)]
    [string]$MetricsPath,
    [double]$Threshold = 0.9924,
    [int]$TargetEpoch = 50,
    [int]$PollSeconds = 120
)

Add-Type -AssemblyName System.Windows.Forms

while ($true) {
    if (Test-Path -LiteralPath $MetricsPath) {
        $rows = @(Import-Csv -LiteralPath $MetricsPath)
        if ($rows.Count -gt 0) {
            $best = $rows |
                Sort-Object { [double]$_.red_acc } -Descending |
                Select-Object -First 1
            $score = [double]$best.red_acc

            if ($score -gt $Threshold) {
                $message = "Validation Red Acc reached $($score.ToString('0.0000')) at epoch $($best.epoch), exceeding $($Threshold.ToString('0.0000'))."
                [System.Windows.Forms.MessageBox]::Show(
                    $message,
                    "ML_BIG training alert",
                    [System.Windows.Forms.MessageBoxButtons]::OK,
                    [System.Windows.Forms.MessageBoxIcon]::Information
                ) | Out-Null
                exit 0
            }

            $latest = $rows | Select-Object -Last 1
            if ([int]$latest.epoch -ge $TargetEpoch) {
                $message = "Training reached epoch $TargetEpoch. Best validation Red Acc: $($score.ToString('0.0000'))."
                [System.Windows.Forms.MessageBox]::Show(
                    $message,
                    "ML_BIG training alert",
                    [System.Windows.Forms.MessageBoxButtons]::OK,
                    [System.Windows.Forms.MessageBoxIcon]::Information
                ) | Out-Null
                exit 0
            }
        }
    }

    Start-Sleep -Seconds $PollSeconds
}
