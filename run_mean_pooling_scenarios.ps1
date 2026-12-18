$ErrorActionPreference = "Stop"

# Chạy từ thư mục CircleMatch:
#   powershell -ExecutionPolicy Bypass -File .\run_mean_pooling_scenarios.ps1
#
# Script cố ý không dùng >, tee, Out-File hoặc Tee-Object.
# Toàn bộ kết quả được in trực tiếp ra terminal.

Set-Location -LiteralPath $PSScriptRoot

$dataRoot = "D:\cshttt\DATA"
$weightsRoot = "D:\cshttt\CircleMatch\weights"
$meanCheckpoint = "D:\cshttt\CircleMatch\checkpoints\gsc_v2\D16_mean_linear_01_best.pt"

function Run-Scenario {
    param(
        [Parameter(Mandatory = $true)][string]$Title,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    Write-Host ""
    Write-Host ("=" * 100)
    Write-Host $Title
    Write-Host ("=" * 100)
    & python -u @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Scenario thất bại với mã thoát ${LASTEXITCODE}: $Title"
    }
}

# A.1: Table 1 trên đúng một dataset GSC v2, gồm bốn model Circle-D4/D8/D16/D32.
# Mean pooling không chạy ở A.1; nó chỉ được đưa vào Table 2 ở A.2.
Run-Scenario "SCENARIO A.1 — TABLE 1 (GSC v2, ALL CIRCLE MODELS)" @(
    ".\scenario_a1.py",
    "--data-root", $dataRoot,
    "--weights-root", $weightsRoot,
    "--datasets", "gsc_v2",
    "--device", "cpu",
    "--threads", "4",
    "--workers", "0",
    "--batch-size", "512",
    "--allow-missing"
)

# A.2: Table 2 + Figure 3. Dòng Mean pooling + linear được lấy từ 5 checkpoint.
Run-Scenario "SCENARIO A.2 — TABLE 2 + FIGURE 3" @(
    ".\scenario_a2.py",
    "--data-root", $dataRoot,
    "--weights-root", $weightsRoot,
    "--device", "cpu",
    "--threads", "4",
    "--workers", "0",
    "--batch-size", "512",
    "--allow-missing"
)

# B: shift/time-stretch trên checkpoint MeanPool. Bỏ hyperparameter ablation
# vì phần đó sẽ train thêm model mới.
Run-Scenario "SCENARIO B — SHIFT/TIME-SCALE (MeanPool)" @(
    ".\scenario_b.py",
    "--data-root", $dataRoot,
    "--weights-root", $weightsRoot,
    "--checkpoint", $meanCheckpoint,
    "--device", "cpu",
    "--threads", "4",
    "--workers", "0",
    "--batch-size", "512",
    "--skip-hyperparameters"
)

# C cần circular head/details nên không chạy được với MeanPool.
# Dùng checkpoint Circle-D32 chính thức cho scenario này.
Run-Scenario "SCENARIO C — CIRCULAR ROBUSTNESS (Circle-D32)" @(
    ".\scenario_c.py",
    "--data-root", $dataRoot,
    "--weights-root", $weightsRoot,
    "--checkpoint", "D32_01.pt",
    "--device", "cpu",
    "--threads", "4"
)

# D: white-noise robustness trên MeanPool.
Run-Scenario "SCENARIO D — WHITE NOISE (MeanPool)" @(
    ".\scenario_d.py",
    "--data-root", $dataRoot,
    "--weights-root", $weightsRoot,
    "--checkpoint", $meanCheckpoint,
    "--device", "cpu",
    "--threads", "4",
    "--workers", "0",
    "--batch-size", "512"
)

# E: benchmark CPU, gồm cả Mean-pool-D16 và các CircleMatch model.
Run-Scenario "SCENARIO E — CPU DEPLOYMENT COST" @(
    ".\scenario_e.py",
    "--weights-root", $weightsRoot,
    "--device", "cpu",
    "--threads", "4",
    "--repeats", "100",
    "--warmup", "20"
)

Write-Host ""
Write-Host ("=" * 100)
Write-Host "ĐÃ CHẠY XONG CÁC SCENARIO; KẾT QUẢ ĐÃ IN TRỰC TIẾP Ở TRÊN."
Write-Host ("=" * 100)
