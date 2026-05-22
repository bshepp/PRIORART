# PRIORART Overnight Run - Using Pre-Tiled Data (memory-safe)
# Each tile is 64x64 = 4096 pixels (vs 2M for full map)

$ErrorActionPreference = "Continue"

# Use the pre-extracted tiles
$tiles_file = "F:\science-projects\cmbvector\data\cmb_maps\planck_tiles.npy"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "PRIORART Overnight Run (Tiled)" -ForegroundColor Cyan  
Write-Host "Started: $(Get-Date)" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# First, let's process just one tile to test
$test_tile = "experiments\test_tile.npy"

# Extract first tile for testing
Write-Host "`nExtracting single tile for testing..." -ForegroundColor Yellow
python -c "import numpy as np; tiles = np.load('$tiles_file'); np.save('experiments/test_tile.npy', tiles[0])"

# 1. Quick test - CMB on single tile
Write-Host "`n[1/4] Testing CMB on single tile..." -ForegroundColor Yellow
python -m priorart run experiments\test_tile.npy -d cmb -p full_analysis -o experiments\tile_test_cmb
Write-Host "  CMB test complete!" -ForegroundColor Green

# 2. Scalar2D decomposition on single tile (593 combos, but tiny data)
Write-Host "`n[2/4] Scalar2D Decomposition on tile (593 combos)..." -ForegroundColor Yellow
python -m priorart run experiments\test_tile.npy -d scalar2d -p decomposition -o experiments\tile_decomp
Write-Host "  Decomposition complete!" -ForegroundColor Green

# 3. Scalar2D upsampling on single tile (65 combos)
Write-Host "`n[3/4] Scalar2D Upsampling on tile (65 combos)..." -ForegroundColor Yellow
python -m priorart run experiments\test_tile.npy -d scalar2d -p upsampling -o experiments\tile_upsample
Write-Host "  Upsampling complete!" -ForegroundColor Green

# 4. Full decomp+upsample pipeline (38,545 combos) - THE BIG ONE
Write-Host "`n[4/4] FULL PIPELINE: Decomp + Upsample (38,545 combos)..." -ForegroundColor Yellow
Write-Host "  This is the exhaustive run - may take hours..." -ForegroundColor Magenta
python -m priorart run experiments\test_tile.npy -d scalar2d -p decomp_upsample -o experiments\tile_full --skip-existing
Write-Host "  Full pipeline complete!" -ForegroundColor Green

# Generate checksums and documentation
Write-Host "`n[FINAL] Generating checksums..." -ForegroundColor Yellow
python -m priorart checksums experiments\tile_full

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "OVERNIGHT RUN COMPLETE!" -ForegroundColor Cyan
Write-Host "Finished: $(Get-Date)" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "`nResults:" -ForegroundColor White
Write-Host "  experiments\tile_test_cmb\  - CMB analysis" -ForegroundColor Gray
Write-Host "  experiments\tile_decomp\    - 593 decompositions" -ForegroundColor Gray
Write-Host "  experiments\tile_upsample\  - 65 upsampling methods" -ForegroundColor Gray
Write-Host "  experiments\tile_full\      - 38,545 full combinations" -ForegroundColor Gray
