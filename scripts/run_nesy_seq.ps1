# Supplementary Section S1: the two-stage concept-based model (sequential + its three ablation
# heads) on Siena, then TUSZ, with the interpretability tests and a merged evaluation against
# rule-neural fusion and the jointly trained first design (`full`, trained beforehand with
# --model nesy --tag nesy --set "nesy.variants=[full]"). Run from anywhere, in the Python environment of the project:
#
#     powershell -ExecutionPolicy Bypass -File scripts\run_nesy_seq.ps1
#
# Finished steps are not repeated if you start it again (run_experiment.py skips finished folds).

Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = "1"
$V = "nesy.variants=[sequential,seq_frozen_logic,seq_no_evolution,seq_dense_head]"

function Step($desc, [scriptblock]$cmd) {
    Write-Host "`n=== $desc ($(Get-Date -Format 'yyyy-MM-dd HH:mm')) ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $desc. See the messages above." -ForegroundColor Red
        exit 1
    }
}

foreach ($D in @(@{ cfg = "configs/siena.yaml"; name = "Siena" }, @{ cfg = "configs/tusz.yaml"; name = "TUSZ" })) {
    $N = $D.name
    Step "${N}: train the redesigned model" {
        python scripts/run_experiment.py --config $D.cfg --model nesy --tag nesy_seq --set $V
    }
    Step "${N}: interpretability tests" {
        python scripts/nesy_interpretability.py --run-dir "results/${N}_nesy_seq" --out "results/${N}_nesy_seq/interpretability"
    }
    if (Test-Path "results/$N/windows_all.csv.gz") {
        $extra = "p_nesy_sequential,p_nesy_seq_frozen_logic,p_nesy_seq_no_evolution,p_nesy_seq_dense_head"
        Step "${N}: merge with rule-neural fusion" {
            python scripts/merge_runs.py --base "results/$N/windows_all.csv.gz" --add "results/${N}_nesy_seq/windows_all.csv.gz" --out "results/${N}_final/windows_all.csv.gz"
        }
        if (Test-Path "results/${N}_nesy/windows_all.csv.gz") {
            Step "${N}: merge the first design" {
                python scripts/merge_runs.py --base "results/${N}_final/windows_all.csv.gz" --add "results/${N}_nesy/windows_all.csv.gz" --out "results/${N}_final/windows_all.csv.gz"
            }
            $extra = "$extra,p_nesy_full"
        }
        Step "${N}: evaluate every system on the same windows" {
            python scripts/evaluate.py run --csv "results/${N}_final/windows_all.csv.gz" --out "results/${N}_final/eval" --extra-systems $extra --temporal-windows 3
        }
    } else {
        Write-Host "No rule-neural fusion run in results/$N, so no merged evaluation for $N." -ForegroundColor Yellow
    }
}

Write-Host "`nAll done. Summaries:" -ForegroundColor Green
Write-Host "  results\Siena_nesy_seq\interpretability\ALL_INTERPRETABILITY.md"
Write-Host "  results\TUSZ_nesy_seq\interpretability\ALL_INTERPRETABILITY.md"
Write-Host "  results\Siena_final\eval\tables\ALL_TABLES.md"
Write-Host "  results\TUSZ_final\eval\tables\ALL_TABLES.md"
