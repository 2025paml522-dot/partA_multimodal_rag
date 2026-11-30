param([switch]$Fast)
$ErrorActionPreference = "Continue"
$log = "results\run_log_$(Get-Date -Format yyyyMMdd_HHmm).txt"
function Step($name, $cmd) {
    Write-Host "`n==== $name : $cmd ====" -ForegroundColor Cyan
    "`n==== $name : $cmd  [$(Get-Date)] ====" | Out-File $log -Append
    $sw = [Diagnostics.Stopwatch]::StartNew()
    cmd /c "$cmd 2>&1" | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name (see $log)" -ForegroundColor Red; exit 1 }
    Write-Host ("done in {0:N1} min" -f $sw.Elapsed.TotalMinutes) -ForegroundColor Green
}
Step "E2 embed x chunking" "python run.py e2"
Step "E3 retrieval modes"  "python run.py e3"
Step "E4 memory"           "python run.py e4"
Step "E5 evaluation"       "python run.py e5 --syn 10"
Step "E7 ablation"         "python run.py e7"
Step "E8 self-improving"   "python run.py e8 --iters 3"
if ($Fast) { Step "E6 NFR" "python run.py e6 --n 10 --runs 5" } else { Step "E6 NFR" "python run.py e6 --runs 5" }
Step "E9 guardrails"       "python run.py e9"
Write-Host "`nALL EXPERIMENTS DONE - results in .\results  (log: $log)" -ForegroundColor Green
