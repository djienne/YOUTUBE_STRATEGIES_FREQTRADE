# Walk-forward grid sweep over training (T) and trading (S) period sizes, capped at ONE core.
#
# Usage (from the ARp project root):
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\run_wfo_sweep.ps1
# then pick and deploy the winner:  python apply_best_wfo.py [--dry-run]
#
# Hyperopts are cached per training window (walk_forward.py), so the S=1 grids run first and the
# S=2 and S=3 grids reuse their windows. A run directory refuses to resume under other arguments
# or another code/config fingerprint; after changing the strategy, loss or trading config,
# change $TAG so every grid gets a fresh directory.
#
# NOTE: keep this file pure ASCII. Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI, so
# non-ASCII characters (em dashes, arrows) corrupt string parsing and the script will not run.
#
# Two CPU caps are both required:
#  1. BLAS/OpenMP env vars - numpy's lstsq otherwise spawns a thread per core INSIDE each
#     worker, so `--jobs N` alone still saturates the machine (observed: 26 and 67 threads).
#  2. ProcessorAffinity on this launcher - inherited by every child process on Windows, so it
#     is a hard ceiling regardless of what any library attempts.
#
# Capped at ONE core by user preference (2026-08-17): keeping the machine responsive matters
# more than finishing quickly. Change $JOBS and the affinity bitmask together if that changes.
#
# report.md is the completion marker; the driver writes it only after the full OOS backtest.

param([string]$Python = 'python')

Set-Location $PSScriptRoot
$env:PYTHONNOUSERSITE = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:VECLIB_MAXIMUM_THREADS = '1'

# core 0 only (bitmask 0b1)
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]1

$py = $Python
$TAG = 'wf2'
# Fixed data end (never 'today': a moving end would change the run manifest on resume).
# The driver refuses it unless candles, funding and mark data cover it.
$END = '20260927'
$JOBS = 1
$EPOCHS = 300
$MAX_ATTEMPTS = 20          # per grid; each attempt resumes where the last one stopped
$TRAIN = @(1, 2, 4, 6, 8, 12)
$STEPS = @(1, 2, 3)         # S=1 first: it fills the hyperopt cache the others reuse

foreach ($s in $STEPS) {
    foreach ($t in $TRAIN) {
        $id = "${TAG}_T${t}_S${s}"
        $report = Join-Path $PSScriptRoot "user_data\walk_forward\$id\report.md"

        for ($a = 1; $a -le $MAX_ATTEMPTS; $a++) {
            if (Test-Path $report) { break }
            Write-Output "[sweep] ===== $id ($t m train / $s m trading) attempt $a of $MAX_ATTEMPTS ====="
            & $py walk_forward.py --run-id $id --train-months $t --step-months $s `
                --end $END --epochs $EPOCHS --jobs $JOBS 2>&1 | ForEach-Object { "$_" }
            if (-not (Test-Path $report)) {
                Write-Output "[sweep] $id did not complete (attempt $a); resuming after 120s"
                Start-Sleep -Seconds 120
            }
        }

        if (Test-Path $report) {
            Write-Output "[sweep] ===== $id COMPLETE ====="
        }
        else {
            Write-Output "[sweep] WARNING: $id gave up after $MAX_ATTEMPTS attempts - investigate before trusting the sweep"
        }
    }
}
Write-Output "[sweep] Sweep finished; rank and deploy with: python apply_best_wfo.py --dry-run"
