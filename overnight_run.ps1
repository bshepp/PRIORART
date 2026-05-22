# PRIORART Overnight Exhaustive Run
# Started: Get-Date
# Input: Planck SMICA CMB data

$ErrorActionPreference = "Continue"
$input_file = "F:\science-projects\cmbvector\data\cmb_maps\planck_2d.npy"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "PRIORART Overnight Exhaustive Run" -ForegroundColor Cyan
Write-Host "Started: $(Get-Date)" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# 1. CMB Domain - Full Analysis (20 combinations)
Write-Host "`n[1/5] CMB Full Analysis (20 combinations)..." -ForegroundColor Yellow
python -m priorart run $input_file -d cmb -p full_analysis -o experiments\planck_cmb_full
if ($LASTEXITCODE -eq 0) {
    Write-Host "  CMB Full Analysis complete!" -ForegroundColor Green
} else {
    Write-Host "  CMB Full Analysis failed!" -ForegroundColor Red
}

# 2. CMB Domain - Generate fingerprints
Write-Host "`n[2/5] Generating CMB fingerprints..." -ForegroundColor Yellow
python -m priorart fingerprint experiments\planck_cmb_full
python -m priorart analyze experiments\planck_cmb_full
Write-Host "  CMB fingerprints and analysis complete!" -ForegroundColor Green

# 3. Scalar2D Domain - Decomposition (593 combinations)
Write-Host "`n[3/5] Scalar2D Decomposition (593 combinations)..." -ForegroundColor Yellow
python -m priorart run $input_file -d scalar2d -p decomposition -o experiments\planck_scalar2d_decomp
if ($LASTEXITCODE -eq 0) {
    Write-Host "  Scalar2D Decomposition complete!" -ForegroundColor Green
} else {
    Write-Host "  Scalar2D Decomposition failed!" -ForegroundColor Red
}

# 4. Scalar2D Domain - Generate fingerprints  
Write-Host "`n[4/5] Generating Scalar2D fingerprints..." -ForegroundColor Yellow
python -m priorart fingerprint experiments\planck_scalar2d_decomp
python -m priorart analyze experiments\planck_scalar2d_decomp
Write-Host "  Scalar2D fingerprints and analysis complete!" -ForegroundColor Green

# 5. Scalar2D Domain - Full pipeline (38,545 combinations) - THE BIG ONE
Write-Host "`n[5/5] Scalar2D Full Pipeline (38,545 combinations)..." -ForegroundColor Yellow
Write-Host "  This will take several hours..." -ForegroundColor Magenta
python -m priorart run $input_file -d scalar2d -p decomp_upsample -o experiments\planck_scalar2d_full --skip-existing
if ($LASTEXITCODE -eq 0) {
    Write-Host "  Scalar2D Full Pipeline complete!" -ForegroundColor Green
} else {
    Write-Host "  Scalar2D Full Pipeline failed or interrupted" -ForegroundColor Red
}

# Final analysis
Write-Host "`n[FINAL] Generating final fingerprints and redundancy analysis..." -ForegroundColor Yellow
python -m priorart fingerprint experiments\planck_scalar2d_full
python -m priorart analyze experiments\planck_scalar2d_full

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "PRIORART Overnight Run Complete!" -ForegroundColor Cyan
Write-Host "Finished: $(Get-Date)" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "`nResults in:" -ForegroundColor White
Write-Host "  experiments\planck_cmb_full\" -ForegroundColor Gray
Write-Host "  experiments\planck_scalar2d_decomp\" -ForegroundColor Gray
Write-Host "  experiments\planck_scalar2d_full\" -ForegroundColor Gray
